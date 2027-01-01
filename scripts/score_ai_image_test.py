"""Score the 240 held-out AI-image test pictures with the shipped model and save one score per picture.

    python scripts/score_ai_image_test.py

Needs models/ and data/m02_synth_train/ (downloaded by scripts/train_m02_synth_head.py). It trains nothing
and changes no model. scripts/check_reported_metrics.py turns the saved scores into the README's numbers.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deep_shield.engines.deepfake.classifiers import get_classifier  # noqa: E402
from deep_shield.engines.deepfake.config import TASK_SYNTH, EngineConfig  # noqa: E402

DATA = ROOT / "data/m02_synth_train"
OUTPUT = ROOT / "reports/m02_synth_training/test_scores.csv"
BATCH = 16


def main() -> None:
    with open(DATA / "manifest.csv", newline="", encoding="utf-8") as source:
        items = [row for row in csv.DictReader(source) if row["split"] == "test"]
    classifier = get_classifier(TASK_SYNTH, EngineConfig())
    if classifier.head is None:
        sys.exit(f"The trained head is not loaded: {classifier.head_note or 'models/m02_synth_head.npz is missing'}")
    with open(OUTPUT, "w", newline="", encoding="utf-8") as target:
        writer = csv.writer(target, lineterminator="\n")
        writer.writerow(["file", "source", "label", "score"])
        for start in range(0, len(items), BATCH):
            batch = items[start:start + BATCH]
            images = [Image.open(DATA / row["file"]).convert("RGB") for row in batch]
            for row, found in zip(batch, classifier.classify(images)):
                writer.writerow([row["file"], row["source"], row["label"], found.score])
    print(f"Saved {len(items)} scores to {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
