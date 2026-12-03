import json

from PIL import Image

from rationale_annotation.prompt import build_messages, describe_action
from run_experiment import ExperimentRunner


def _record(dataset_dir, step_id="t/000", action_type="click", element_id=7, text=None):
    step = dataset_dir / "steps" / step_id
    step.mkdir(parents=True)
    (step / "page.html").write_text(
        f'<html><body><a data-element-id="{element_id}" href="/x">Next</a></body></html>',
        encoding="utf-8",
    )
    Image.new("RGB", (100, 50), "white").save(step / "screenshot.png")
    return {
        "id": step_id,
        "dataset": "weblinx",
        "query": "Go to the next page",
        "url": "https://example.com",
        "ground_truth": {
            "action_type": action_type,
            "element": {"element_id": element_id, "bbox": [10, 10, 20, 10], "point": None},
            "text": text, "option": None, "key": None, "target_url": None, "direction": None,
        },
        "screenshot": {"path": f"steps/{step_id}/screenshot.png", "width": 100, "height": 50},
        "html_path": f"steps/{step_id}/page.html",
    }


def test_describe_action_lists_payload_fields():
    ground_truth = {"action_type": "type", "text": "cats", "option": None, "key": None,
                    "target_url": None, "direction": None}
    assert describe_action(ground_truth) == 'type text="cats"'


def test_build_messages_includes_target_element_and_screenshot(tmp_path):
    record = _record(tmp_path)
    messages = build_messages(record, tmp_path, include_screenshot=True, max_element_chars=2000)

    text, image = messages[1]["content"]
    assert "Task: Go to the next page" in text["text"]
    assert "Correct next action: click" in text["text"]
    assert '<a data-element-id="7" href="/x">Next</a>' in text["text"]
    assert image["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_build_messages_without_screenshot(tmp_path):
    record = _record(tmp_path)
    messages = build_messages(record, tmp_path, include_screenshot=False, max_element_chars=2000)
    assert len(messages[1]["content"]) == 1


class FakeAnnotator:
    def __init__(self):
        self.calls = 0

    def complete(self, messages):
        self.calls += 1
        return "because"


def test_experiment_annotates_and_resumes(tmp_path):
    records = [_record(tmp_path, f"t/{i:03d}") for i in range(3)]
    (tmp_path / "single_turn.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records), encoding="utf-8"
    )
    output = tmp_path / "out.jsonl"
    annotator = FakeAnnotator()

    def run(limit):
        config = {
            "build_order": ["run_args"],
            "args": {"dataset_dir": str(tmp_path), "input_file": "single_turn.jsonl",
                     "output_path": str(output), "limit": limit, "workers": 2,
                     "include_screenshot": True, "max_element_chars": 2000},
            "run_args": {"project_name": "test", "experiment_name": "test", "tracker": None,
                         "experiment_class": {"_target_": "hydra.utils.get_class",
                                              "path": "rationale_annotation.RationaleAnnotationExperiment"}},
        }
        runner = ExperimentRunner(config)
        runner.config_built.annotator = annotator
        runner()

    run(limit=2)
    run(limit=None)

    lines = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert sorted(line["id"] for line in lines) == ["t/000", "t/001", "t/002"]
    assert all(line["rationale"] == "because" for line in lines)
    assert annotator.calls == 3


def test_experiment_copies_records_that_already_have_a_rationale(tmp_path):
    records = [_record(tmp_path, f"t/{i:03d}") for i in range(2)]
    records[0]["rationale"] = "given"
    records[1]["rationale"] = None
    (tmp_path / "single_turn.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records), encoding="utf-8"
    )
    output = tmp_path / "out.jsonl"
    annotator = FakeAnnotator()
    config = {
        "build_order": ["run_args"],
        "args": {"dataset_dir": str(tmp_path), "input_file": "single_turn.jsonl",
                 "output_path": str(output), "limit": None, "workers": 1,
                 "include_screenshot": False, "max_element_chars": 2000},
        "run_args": {"project_name": "test", "experiment_name": "test", "tracker": None,
                     "experiment_class": {"_target_": "hydra.utils.get_class",
                                          "path": "rationale_annotation.RationaleAnnotationExperiment"}},
    }
    runner = ExperimentRunner(config)
    runner.config_built.annotator = annotator
    runner()

    lines = {line["id"]: line for line in map(json.loads, output.read_text(encoding="utf-8").splitlines())}
    assert lines["t/000"]["rationale"] == "given"
    assert lines["t/001"]["rationale"] == "because"
    assert annotator.calls == 1
