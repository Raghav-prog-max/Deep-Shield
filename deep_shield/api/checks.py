"""The checks a reviewer can choose, and the loop that runs them one at a time.

A check is one question ("was an area copied?"). It maps to one or more engine calls, so the web
page can show each answer as soon as it is ready.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, NamedTuple

from deep_shield.api.routes_deepfake import get_engine as get_m02_engine
from deep_shield.api.routes_forensics import get_engine as get_m04_engine
from deep_shield.api.routes_threat import get_engine as get_m01_engine
from deep_shield.api.routes_video_events import get_engine as get_m03_engine
from deep_shield.common.schema import ModuleResult
from deep_shield.jobs.store import JobCheck

logger = logging.getLogger(__name__)


class Check(NamedTuple):
    media: tuple[str, ...]                 # media kinds the check can run on
    default_for: tuple[str, ...]           # media kinds it runs on when nothing is chosen
    run: Callable[..., list[ModuleResult]]


def _faces(path, name, zones, kind):
    tasks = ["face_manipulation"] + (["frequency_analysis"] if kind == "image" else [])
    return [get_m02_engine().analyze(path, tasks=tasks, source_name=name)]


def _ai_image(path, name, zones, kind):
    return [get_m02_engine().analyze(path, tasks=["synthetic_image"], source_name=name)]


def _edits(path, name, zones, kind):
    results = [get_m04_engine().analyze(path, source_name=name)]
    if kind == "image":
        results.append(get_m02_engine().analyze(path, tasks=["image_manipulation"], source_name=name))
    return results


def _objects(path, name, zones, kind):
    return [get_m01_engine().analyze(path, zones=zones, source_name=name)]


def _video_events(path, name, zones, kind):
    return [get_m03_engine().analyze(path, zones=zones, source_name=name)]


# In the order they run. The AI-image model is trained on photos, so it is opt-in for video.
CHECKS = {
    "faces": Check(("image", "video"), ("image", "video"), _faces),
    "ai_image": Check(("image", "video"), ("image",), _ai_image),
    "edits": Check(("image", "video"), ("image", "video"), _edits),
    "objects": Check(("image", "video"), ("image", "video"), _objects),
    "video_events": Check(("video",), ("video",), _video_events),
}


def parse_checks(text: str) -> list[str]:
    """Turn "faces,edits" into known check names. An empty string means "use the defaults"."""
    names = {name.strip() for name in text.split(",") if name.strip()}
    unknown = sorted(names - CHECKS.keys())
    if unknown:
        raise ValueError(f"Unknown check: {', '.join(unknown)}. Choose from: {', '.join(CHECKS)}.")
    return [name for name in CHECKS if name in names]


def select_checks(names: list[str], kind: str) -> list[str]:
    """The checks to run on this kind of media: the chosen ones, or the defaults."""
    if not names:
        return [name for name, check in CHECKS.items() if kind in check.default_for]
    unsuitable = [name for name in names if kind not in CHECKS[name].media]
    if unsuitable:
        raise ValueError(f"This check does not work on {kind} files: {', '.join(unsuitable)}.")
    return names


def run_checks(
    path: Path, filename: str, zones, kind: str, names: list[str],
    on_change: Callable[[list[JobCheck]], None] = lambda checks: None,
) -> list[JobCheck]:
    """Run each check in turn. One that breaks is marked "failed" and the others still run."""
    checks = [JobCheck(name=name) for name in names]
    for check in checks:
        check.status = "running"
        on_change(checks)
        try:
            check.results = CHECKS[check.name].run(path, filename, zones, kind)
            check.status = "failed" if any(map(_could_not_run, check.results)) else "done"
        except Exception:  # noqa: BLE001 - one broken check must not hide the others
            logger.exception("Check %s failed", check.name)
            check.status = "failed"
    on_change(checks)
    return checks


def _could_not_run(result: ModuleResult) -> bool:
    return result.status == "failed" or any(
        item.classification.startswith("not_run") for item in result.task_summaries)


def merge_by_module(results: list[ModuleResult]) -> list[ModuleResult]:
    """Join results of the same module, in module order, because the linker takes each module once."""
    merged: dict[str, ModuleResult] = {}
    for result in results:
        if result.module not in merged:
            merged[result.module] = result.model_copy(deep=True)
            continue
        whole = merged[result.module]
        if whole.status != result.status:
            whole.status = "partial"
        whole.tasks_requested += result.tasks_requested
        whole.task_summaries += result.task_summaries
        whole.findings += result.findings
        whole.warnings += [text for text in result.warnings if text not in whole.warnings]
        whole.media_info |= result.media_info
        whole.error = whole.error or result.error
        whole.processing_ms += result.processing_ms
    return [merged[name] for name in sorted(merged)]
