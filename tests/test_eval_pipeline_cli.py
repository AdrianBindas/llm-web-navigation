"""CLI smoke test for eval_pipeline_demo (Task 6).

Patches the extraction provider the CLI builds so no browser/network is used,
and runs main() over a tiny temp dataset with the offline RandomModel.
"""

import importlib
import json

from eval_pipeline import Extraction, ExtractionProvider
from eval_pipeline.results import RESULTS_FILENAME, SUMMARY_FILENAME

demo = importlib.import_module("eval_pipeline_demo")

PSEUDO_HTML = (
    '<body data-bounds="0,0,1280,900" data-interactible="true">\n'
    ' <a data-bounds="48,24,28,16" data-interactible="true" href="/home">Home</a>\n'
    ' <button data-bounds="800,12,40,40" data-interactible="true">Go</button>\n'
    '</body>\n'
)


class _StubProvider(ExtractionProvider):
    def extract(self, url):
        return Extraction(pseudo_html=PSEUDO_HTML, num_boxes=3)


def test_cli_runs_and_writes_results(tmp_path, monkeypatch):
    # Tiny dataset.
    source = tmp_path / "sites.json"
    source.write_text(
        json.dumps(
            [
                {
                    "url": "https://a.com/",
                    "lang": "english",
                    "type": "news",
                    "actions": ["Click home", "Press go"],
                }
            ]
        ),
        encoding="utf-8",
    )

    # Replace the CachedExtractor the CLI constructs with our browser-free stub.
    monkeypatch.setattr(demo, "CachedExtractor", lambda *a, **k: _StubProvider())

    out_root = tmp_path / "out"
    rc = demo.main(
        [
            "--source", str(source),
            "--model", "random",
            "--max-sites", "1",
            "--output-root", str(out_root),
        ]
    )
    assert rc == 0

    # A single timestamped run dir with results + summary should exist.
    run_dirs = list(out_root.iterdir())
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]
    results = json.loads((run_dir / RESULTS_FILENAME).read_text(encoding="utf-8"))
    assert len(results) == 2  # two instructions
    assert all(r["status"] == "ok" for r in results)
    assert (run_dir / SUMMARY_FILENAME).exists()


def test_build_model_names():
    model, desc = demo._build_model("random")
    assert "RandomModel" in desc
    # Returns a usable RandomModel instance.
    assert model.__class__.__name__ == "RandomModel"


def test_build_model_rejects_unknown():
    import pytest

    with pytest.raises(ValueError):
        demo._build_model("not-a-model")
