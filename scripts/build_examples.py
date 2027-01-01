"""Create the three saved example reports that the website shows when no backend is connected.

    python scripts/build_examples.py

Every report is the unedited output of the real engines (the script refuses the stub backend).
Input images and their licences are listed in eval/examples/README.md.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "frontend" / "public" / "examples"
SOURCES = ROOT / "eval" / "examples"
EVIDENCE_SETTINGS = {"m01": "DEEPSHIELD_M01_EVIDENCE_DIR", "m02": "DEEPSHIELD_EVIDENCE_DIR",
                     "m04": "DEEPSHIELD_M04_EVIDENCE_DIR"}


def make_edited_photo() -> Path:
    """Copy one patch of the coffee photo onto the table, so the correct answer is known."""
    photo = cv2.imread(str(SOURCES / "coffee.jpg"))
    photo[250:390, 20:180] = photo[130:270, 230:390]
    path = SOURCES / "coffee_edited.jpg"
    cv2.imwrite(str(path), photo, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return path


def main() -> int:
    if os.getenv("DEEPSHIELD_M02_BACKEND", "hf") == "stub":
        print("Refusing to build examples from the stub backend.")
        return 1
    examples = {
        "generated-face": ROOT / "eval" / "faces" / "test" / "fake" / "test_fake_04.jpg",
        "edited-photo": make_edited_photo(),
        "untouched-photo": SOURCES / "cat.jpg",
    }
    with tempfile.TemporaryDirectory() as temporary:
        for module, setting in EVIDENCE_SETTINGS.items():      # must be set before the engines load
            os.environ[setting] = str(Path(temporary) / module)
        from deep_shield.api.routes_intelligence import _analyze_path
        from deep_shield.reporting import render_analysis_report

        for example_id, source in examples.items():
            result = _analyze_path(source, source.name, [])
            failed = [m.module for m in result.module_results if m.status != "completed"]
            if failed:
                print(f"{example_id}: {failed} did not complete")
                return 1
            folder = OUT / example_id
            shutil.rmtree(folder, ignore_errors=True)
            folder.mkdir(parents=True)
            shutil.copy(source, folder / "source.jpg")
            for module in EVIDENCE_SETTINGS:
                evidence = Path(temporary) / module / result.media_id
                if evidence.is_dir():
                    shutil.copytree(evidence, folder / module)
            now = datetime.now(timezone.utc).isoformat(timespec="seconds")
            job = {"job_id": f"example-{example_id}", "status": "completed", "source_name": source.name,
                   "created_at": now, "updated_at": now, "media_id": result.media_id,
                   "result": result.model_dump(mode="json"), "error": None}
            (folder / "job.json").write_text(json.dumps(job, indent=1), encoding="utf-8")
            (folder / "report.pdf").write_bytes(render_analysis_report(result, job["job_id"]))
            print(f"\n{example_id} ({source.name})")
            for module in result.module_results:
                print(f"  {module.module}: {module.processing_ms} ms")
                for summary in module.task_summaries:
                    print(f"    {summary.task}: {summary.classification} {summary.score}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
