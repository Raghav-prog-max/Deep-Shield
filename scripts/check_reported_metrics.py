"""Recompute the README's face, AI-image, video and CCTV numbers from the saved per-item scores.

    python scripts/check_reported_metrics.py

This needs no model and no download. It proves that the summary numbers match the saved scores;
it does not rerun the model that produced those scores.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deep_shield.engines.deepfake.metrics import roc_auc, three_band  # noqa: E402

FACE = (0.156, 0.804)           # low and high limits stored in models/m02_face_head.npz
AI_IMAGE = (0.406, 0.75)        # the same, from models/m02_synth_head.npz


def show(name: str, rows: list[tuple[int, float]], limits: tuple[float, float] = FACE) -> None:
    low, high = limits
    labels, scores = [y for y, _ in rows], [s for _, s in rows]
    band = three_band(labels, scores, low, high)
    decided = [(y, s) for y, s in rows if s <= low or s >= high]
    correct = sum((s >= high) == bool(y) for y, s in decided)
    print(f"{name:<34} n={len(rows):<4} ROC-AUC {roc_auc(labels, scores):.3f}   "
          f"answers {band['coverage']:.0%} of cases, {correct}/{len(decided)} of those correct")


def main() -> None:
    with open(ROOT / "reports/m02_training/test_scores.csv", newline="", encoding="utf-8") as source:
        faces = [(r["source"], int(r["label"] == "fake"), float(r["trained_head_score"]))
                 for r in csv.DictReader(source)]
    print("Face manipulation, single faces (reports/m02_training/test_scores.csv)")
    show("  all faces", [(y, s) for _, y, s in faces])
    show("  faces from still images", [(y, s) for src, y, s in faces if not src.endswith("_video")])
    show("  faces from video frames", [(y, s) for src, y, s in faces if src.endswith("_video")])

    with open(ROOT / "reports/m02_synth_training/test_scores.csv", newline="", encoding="utf-8") as source:
        pictures = [(r["source"], int(r["label"] == "fake"), float(r["score"])) for r in csv.DictReader(source)]
    print("\nAI-generated image, whole picture (reports/m02_synth_training/test_scores.csv)")
    show("  all pictures", [(y, s) for _, y, s in pictures], AI_IMAGE)
    for name in sorted({source for source, _, _ in pictures}):
        show(f"  {name}", [(y, s) for source, y, s in pictures if source == name], AI_IMAGE)
    real = [s for _, y, s in pictures if not y]
    print(f"  real pictures wrongly flagged: {sum(s >= AI_IMAGE[1] for s in real)} of {len(real)}")

    report = json.loads((ROOT / "reports/video_benchmark.json").read_text(encoding="utf-8"))
    videos = report["m02_real_deepfake_videos"]["trained_head"]["per_video"]
    print("\nFace manipulation, whole videos (reports/video_benchmark.json)")
    show("  all videos", [(v["y"], v["score"]) for v in videos])
    for name in sorted({v["source"] for v in videos}):
        show(f"  {name}", [(v["y"], v["score"]) for v in videos if v["source"] == name])

    clips = report["m01_m03_ucf_crime_cctv"]["clips"]
    print("\nUnusual motion, CCTV clips flagged by the motion model (reports/video_benchmark.json)")
    for kind in ("normal", "anomaly"):
        chosen = [c for c in clips if c["label"] == kind]
        print(f"  {kind:<8} {sum(c['m03_gru_flagged'] > 0 for c in chosen)} of {len(chosen)} flagged")


if __name__ == "__main__":
    main()
