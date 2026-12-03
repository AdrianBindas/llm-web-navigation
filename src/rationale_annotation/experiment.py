"""Annotate dataset steps with a rationale for the ground-truth action.

Reads ``args.input_file`` from ``args.dataset_dir`` and appends each record,
extended with a ``rationale`` field, to ``args.output_path``. Records that
already have a rationale are copied without annotating them. Records already
in the output are skipped, so an interrupted run can be restarted.
"""

from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from run_experiment import TrackedExperiment

from .prompt import build_messages

logger = logging.getLogger(__name__)


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class RationaleAnnotationExperiment(TrackedExperiment):
    def __call__(self):
        args = self.config_built.args
        annotator = self.config_built.annotator
        dataset_dir = Path(args.dataset_dir)
        output_path = Path(args.output_path)

        records = read_jsonl(dataset_dir / args.input_file)[: args.limit]
        done = {r["id"] for r in read_jsonl(output_path)} if output_path.exists() else set()
        todo = [r for r in records if r["id"] not in done]
        provided = [r for r in todo if r.get("rationale")]
        todo = [r for r in todo if not r.get("rationale")]
        logger.info("%d records, %d already in output, %d with a rationale, %d to annotate",
                    len(records), len(done), len(provided), len(todo))

        def annotate(record: dict) -> str:
            messages = build_messages(record, dataset_dir, args.include_screenshot, args.max_element_chars)
            return annotator.complete(messages)

        annotated = failed = 0
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "a", encoding="utf-8") as out, ThreadPoolExecutor(args.workers) as pool:
            out.writelines(json.dumps(record, ensure_ascii=False) + "\n" for record in provided)
            futures = {pool.submit(annotate, record): record for record in todo}
            for future in as_completed(futures):
                record = futures[future]
                try:
                    rationale = future.result()
                except Exception:
                    failed += 1
                    logger.exception("Failed to annotate %s", record["id"])
                    continue
                out.write(json.dumps({**record, "rationale": rationale}, ensure_ascii=False) + "\n")
                out.flush()
                annotated += 1
                self.tracker.log_metrics({"annotated": annotated, "failed": failed})

        logger.info("Annotated %d, failed %d, output: %s", annotated, failed, output_path)
        self.tracker.log_summary({"annotated": annotated, "failed": failed,
                                  "total": len(done) + len(provided) + annotated})
        if output_path.exists():
            self.tracker.log_artifact(str(output_path))
