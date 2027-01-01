"""Choosing checks, results that arrive one by one, and the reviewer's decision."""
from __future__ import annotations

import io
import sqlite3

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from deep_shield.api import checks as checks_module
from deep_shield.api import routes_intelligence, uploads
from deep_shield.api.main import app
from deep_shield.common.schema import MediaType, ModuleResult, TaskSummary
from deep_shield.jobs.store import AnalysisJobStore
from deep_shield.jobs.worker import process

JOBS = "/api/v1/intelligence/jobs"
SHA = "b" * 64


def _result(module, task, status="completed", classification="observations"):
    return ModuleResult(
        module=module, engine_version="test", media_id=SHA[:16], media_sha256=SHA, media_type=MediaType.IMAGE,
        source_name="a.png", status=status, tasks_requested=[task],
        task_summaries=[TaskSummary(task=task, classification=classification, basis="test")])


@pytest.fixture
def client(tmp_path, monkeypatch):
    """The API with every engine replaced by a fake, so no model is needed."""
    monkeypatch.setenv("DEEPSHIELD_DATABASE_PATH", str(tmp_path / "jobs.sqlite3"))
    monkeypatch.setenv("DEEPSHIELD_JOB_UPLOAD_DIR", str(tmp_path / "uploads"))
    fakes = {
        "faces": lambda *a: [_result("M02_deepfake_image_integrity", "face_manipulation")],
        "ai_image": lambda *a: [_result("M02_deepfake_image_integrity", "synthetic_image")],
        "edits": lambda *a: [_result("M04_visual_forensics", "copy_move")],
        "objects": lambda *a: [_result("M01_threat_intelligence", "object_detection")],
    }
    for name, run in fakes.items():
        monkeypatch.setitem(checks_module.CHECKS, name, checks_module.CHECKS[name]._replace(run=run))
    uploads.reset_rate_limits()
    yield TestClient(app)
    uploads.reset_rate_limits()


def _break(monkeypatch, name, run):
    monkeypatch.setitem(checks_module.CHECKS, name, checks_module.CHECKS[name]._replace(run=run))


def _post(client, checks=None):
    buffer = io.BytesIO()
    Image.new("RGB", (32, 32), "teal").save(buffer, "PNG")
    return client.post(JOBS, files={"file": ("a.png", buffer.getvalue())},
                       data={} if checks is None else {"checks": checks})


def _work():
    store = AnalysisJobStore()
    job = store.claim_next("w")
    assert process(store, job, "w")
    return store.get(job.job_id)


def test_default_checks_for_an_image(client):
    body = _post(client).json()
    assert [(c["name"], c["status"]) for c in body["checks"]] == [
        ("faces", "waiting"), ("ai_image", "waiting"), ("edits", "waiting"), ("objects", "waiting")]
    done = _work()
    assert done.status == "completed" and {c.status for c in done.checks} == {"done"}
    # Two checks used module 02, and the result still lists each module once.
    assert [m.module[:3] for m in done.result.module_results] == ["M01", "M02", "M04"]
    assert [s.task for s in done.result.module_results[1].task_summaries] == ["face_manipulation", "synthetic_image"]


def test_only_the_chosen_check_runs(client):
    _post(client, "edits")
    done = _work()
    assert [c.name for c in done.checks] == ["edits"]
    assert [m.module for m in done.result.module_results] == ["M04_visual_forensics"]


@pytest.mark.parametrize("checks", ["nonsense", "faces,nonsense", "video_events"])
def test_wrong_check_is_refused_and_leaves_no_file(client, tmp_path, checks):
    assert _post(client, checks).status_code == 422
    folder = tmp_path / "uploads"
    assert not folder.exists() or list(folder.iterdir()) == []


def test_earlier_results_are_visible_while_a_later_check_runs(client, monkeypatch):
    seen = {}

    def slow_check(*args):
        seen.update(client.get(f"{JOBS}/{seen['id']}").json())
        return [_result("M04_visual_forensics", "copy_move")]

    _break(monkeypatch, "edits", slow_check)
    seen["id"] = _post(client, "faces,edits").json()["job_id"]
    _work()
    assert seen["status"] == "running" and seen["result"] is None
    assert [(c["name"], c["status"], len(c["results"])) for c in seen["checks"]] == [
        ("faces", "done", 1), ("edits", "running", 0)]


def test_one_broken_check_does_not_hide_the_others(client, monkeypatch):
    def crash(*args):
        raise RuntimeError("model file missing")

    _break(monkeypatch, "ai_image", crash)
    _break(monkeypatch, "faces", lambda *a: [_result(
        "M02_deepfake_image_integrity", "face_manipulation", "partial", "not_run_no_face_detector")])
    _post(client)
    done = _work()
    assert done.status == "partial" and done.error == "Could not run: faces, ai_image"
    assert {c.name: c.status for c in done.checks} == {
        "faces": "failed", "ai_image": "failed", "edits": "done", "objects": "done"}


def test_job_fails_when_every_check_breaks(client, monkeypatch):
    def crash(*args):
        raise RuntimeError("no")

    _break(monkeypatch, "edits", crash)
    _post(client, "edits")
    done = _work()
    assert done.status == "failed" and done.result is None


def test_decision_is_saved_and_reaches_the_pdf(client, monkeypatch):
    job_id = _post(client, "edits").json()["job_id"]
    url = f"{JOBS}/{job_id}/decision"
    decision = {"verdict": "edited", "reason": "  Two cups match exactly. "}
    assert client.put(url, json=decision).status_code == 409           # nothing to decide on yet
    before = _work()
    assert client.put(url, json={"verdict": "fake", "reason": "x"}).status_code == 422
    assert client.put(url, json={"verdict": "edited", "reason": "  "}).status_code == 422
    assert client.put(f"{JOBS}/{'0' * 32}/decision", json=decision).status_code == 404
    assert client.put(url, json=decision).status_code == 200

    after = client.get(f"{JOBS}/{job_id}").json()
    assert after["decision"]["verdict"] == "edited" and after["decision"]["reason"] == "Two cups match exactly."
    assert after["updated_at"] == before.updated_at                    # deletion is not postponed

    passed = {}
    render = routes_intelligence.render_analysis_report
    monkeypatch.setattr(routes_intelligence, "render_analysis_report",
                        lambda *a, **k: passed.update(k) or render(*a, **k))
    pdf = client.get(f"{JOBS}/{job_id}/report.pdf")
    assert pdf.content.startswith(b"%PDF") and passed["decision"].reason == "Two cups match exactly."


def test_browser_may_send_a_decision_from_the_public_site(client):
    response = client.options(f"{JOBS}/{'0' * 32}/decision", headers={
        "Origin": "https://deep-shield-sooty.vercel.app", "Access-Control-Request-Method": "PUT"})
    assert response.status_code == 200


def test_database_from_an_older_version_still_works(tmp_path):
    path = tmp_path / "old.sqlite3"
    with sqlite3.connect(path) as conn:
        conn.execute("""CREATE TABLE analysis_jobs (job_id TEXT PRIMARY KEY, status TEXT NOT NULL,
            source_name TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
            media_id TEXT, result_json TEXT, error TEXT)""")
        conn.execute("INSERT INTO analysis_jobs VALUES('old','failed','a.png','2026','2026',NULL,NULL,'x')")
    conn.close()
    job = AnalysisJobStore(path).get("old")
    assert job.checks == [] and job.decision is None
