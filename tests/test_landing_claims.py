"""Every number and sample result on the landing page must match the saved files behind it."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGE = (ROOT / "frontend/components/ui/cairn-agents-landing.tsx").read_text(encoding="utf-8")
FACE, AI_IMAGE = (0.156, 0.804), (0.406, 0.75)      # low and high limits stored in the model heads


def right_answers(rows, limits):
    """(right, answered): the same rule the engine uses, unclear files are left out."""
    low, high = limits
    answered = [(fake, score) for fake, score in rows if score <= low or score >= high]
    return sum((score >= high) == fake for fake, score in answered), len(answered)


def read(path, column):
    with open(ROOT / path, newline="", encoding="utf-8") as source:
        return [(r["source"], r["label"] == "fake", float(r[column])) for r in csv.DictReader(source)]


def assert_row(name, total, result):
    assert f'name: "{name}", text: "{total}", result: "{result}"' in PAGE


def test_measured_results_match_saved_scores():
    faces = read("reports/m02_training/test_scores.csv", "trained_head_score")
    for name, is_video in (("Faces in photos", False), ("Faces in video", True)):
        rows = [(fake, score) for source, fake, score in faces if source.endswith("_video") == is_video]
        right, answered = right_answers(rows, FACE)
        assert_row(name, f"{len(rows)} faces", f"{right} of {answered} right")

    pictures = [(fake, score) for _, fake, score in read("reports/m02_synth_training/test_scores.csv", "score")]
    right, answered = right_answers(pictures, AI_IMAGE)
    assert_row("AI images", f"{len(pictures)} pictures", f"{right} of {answered} right")

    report = json.loads((ROOT / "reports/video_benchmark.json").read_text(encoding="utf-8"))
    videos = [(bool(v["y"]), v["score"]) for v in report["m02_real_deepfake_videos"]["trained_head"]["per_video"]]
    right, answered = right_answers(videos, FACE)
    assert_row("Whole videos", f"{len(videos)} videos", f"{right} of {answered} right")

    normal = [c for c in report["m01_m03_ucf_crime_cctv"]["clips"] if c["label"] == "normal"]
    assert_row("Movement", f"{len(normal)} normal clips", f"{sum(c['m03_gru_flagged'] > 0 for c in normal)} wrongly flagged")


def sample(name):
    job = json.loads((ROOT / f"frontend/public/examples/{name}/job.json").read_text(encoding="utf-8"))
    modules = job["result"]["module_results"]
    return ({s["task"]: s["classification"] for m in modules for s in m["task_summaries"]},
            [f for m in modules for f in m["findings"]])


def test_sample_results_match_saved_reports():
    edited, findings = sample("edited-photo")
    assert edited["copy_move"] == "copy_move_candidates_found"
    assert edited["synthetic_image"] == "ai_generation_indicated"
    assert edited["face_manipulation"].startswith("not_applicable")
    boxes = next(f for f in findings if f["task"] == "copy_move" and f["region"])["explanation"]
    for x, y, w, h in (boxes["source_bbox"], boxes["target_bbox"]):
        assert f"x: {x}, y: {y}, w: {w}, h: {h}" in PAGE

    face, _ = sample("generated-face")
    assert face["face_manipulation"] == "face_manipulation_indicated"
    assert face["synthetic_image"] == "ai_generation_indicated"
    assert sample("untouched-photo")[0]["synthetic_image"] == "ai_generation_indicated"


def test_no_invented_people():
    for word in ("quote:", "Analyst", "pilot", "Testimonials"):
        assert word not in PAGE
