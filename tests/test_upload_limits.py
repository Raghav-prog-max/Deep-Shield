"""Upload limits (size, type, rate, queue length) and automatic deletion."""
from __future__ import annotations

import io
import os
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from deep_shield.api import uploads
from deep_shield.api.main import app
from deep_shield.jobs.store import AnalysisJobStore

ROOT = Path(__file__).resolve().parents[1]
JOBS = "/api/v1/intelligence/jobs"


def _png(size=(32, 32)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, "teal").save(buffer, "PNG")
    return buffer.getvalue()


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPSHIELD_DATABASE_PATH", str(tmp_path / "jobs.sqlite3"))
    monkeypatch.setenv("DEEPSHIELD_JOB_UPLOAD_DIR", str(tmp_path / "uploads"))
    uploads.reset_rate_limits()
    yield TestClient(app)          # no "with": skips model warm-up, these tests never run a model
    uploads.reset_rate_limits()


def _post(client, name="a.png", content=None, **kwargs):
    return client.post(JOBS, files={"file": (name, _png() if content is None else content)}, **kwargs)


def test_valid_image_is_queued(client):
    assert _post(client).status_code == 202


def test_size_limit_rejects_and_leaves_no_file(client, tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPSHIELD_MAX_UPLOAD_MB", "1")
    assert _post(client, content=_png() + b"0" * (1 << 20)).status_code == 413
    assert list((tmp_path / "uploads").iterdir()) == []


def test_oversized_request_is_refused_before_the_body_is_stored(client, monkeypatch):
    monkeypatch.setenv("DEEPSHIELD_MAX_UPLOAD_MB", "1")
    monkeypatch.setattr(uploads, "save_upload", lambda *a, **k: pytest.fail("route should not run"))
    origin = "https://deep-shield-sooty.vercel.app"
    response = _post(client, content=b"0" * (3 << 20), headers={"Origin": origin})
    assert response.status_code == 413
    assert response.headers["access-control-allow-origin"] == origin
    assert client.post(JOBS, content=iter([b"chunked"])).status_code == 411      # length not declared


@pytest.mark.parametrize("name, content", [
    ("a.txt", b"hello"),                       # extension not allowed
    ("a.jpg", b"<script>alert(1)</script>"),   # content is not an image
    ("a.mp4", b"not a video at all"),          # content is not a video
])
def test_type_limit_checks_extension_and_content(client, tmp_path, name, content):
    assert _post(client, name, content).status_code == 415
    folder = tmp_path / "uploads"
    assert not folder.exists() or list(folder.iterdir()) == []


def test_empty_file_is_rejected(client):
    assert _post(client, content=b"").status_code == 400


def test_pixel_limit_stops_decompression_bombs(client, monkeypatch):
    monkeypatch.setattr(uploads, "MAX_IMAGE_PIXELS", 1000)
    assert _post(client, content=_png((100, 100))).status_code == 413


@pytest.mark.parametrize("path", [
    JOBS, "/api/v1/intelligence/analyze", "/api/v1/m01/analyze", "/api/v1/m02/analyze",
    "/api/v1/m03/analyze", "/api/v1/m04/analyze",
])
def test_every_upload_route_is_rate_limited(client, monkeypatch, path):
    monkeypatch.setenv("DEEPSHIELD_UPLOADS_PER_HOUR", "2")
    codes = [client.post(path, files={"file": ("a.txt", b"x")}).status_code for _ in range(3)]
    assert codes == [415, 415, 429]


def test_rate_limit_zero_disables_it(client, monkeypatch):
    monkeypatch.setenv("DEEPSHIELD_UPLOADS_PER_HOUR", "0")
    assert {_post(client, "a.txt", b"x").status_code for _ in range(40)} == {415}


def test_forwarded_header_is_ignored_unless_proxy_is_trusted(client, monkeypatch):
    monkeypatch.setenv("DEEPSHIELD_UPLOADS_PER_HOUR", "1")
    send = lambda ip: _post(client, "a.txt", b"x", headers={"X-Forwarded-For": ip}).status_code  # noqa: E731
    assert [send("1.1.1.1"), send("2.2.2.2")] == [415, 429]      # spoofing does not help
    uploads.reset_rate_limits()
    monkeypatch.setenv("DEEPSHIELD_TRUST_PROXY", "1")
    assert [send("9.9.9.9, 1.1.1.1"), send("8.8.8.8, 1.1.1.1"), send("2.2.2.2")] == [415, 429, 415]


def test_full_queue_returns_503(client, monkeypatch):
    monkeypatch.setenv("DEEPSHIELD_MAX_QUEUED_JOBS", "1")
    assert _post(client).status_code == 202
    assert _post(client).status_code == 503


def test_image_only_mode_rejects_video(client, monkeypatch):
    monkeypatch.setenv("DEEPSHIELD_IMAGE_ONLY", "1")
    video = (ROOT / "eval/videos/test/test_corridor_01.mp4").read_bytes()
    assert _post(client, "a.mp4", video).status_code == 415
    assert client.post("/api/v1/m03/analyze", files={"file": ("a.mp4", video)}).status_code == 415
    assert _post(client).status_code == 202


def test_limits_endpoint_reports_what_is_enforced(client, monkeypatch):
    monkeypatch.setenv("DEEPSHIELD_IMAGE_ONLY", "1")
    monkeypatch.setenv("DEEPSHIELD_MAX_UPLOAD_MB", "10")
    body = client.get("/api/v1/intelligence/limits").json()
    assert body == {"image_only": True, "max_upload_mb": 10, "uploads_per_hour": 20, "retention_hours": 1.0}


def test_purge_endpoint_needs_the_admin_token(client, monkeypatch):
    url = "/api/v1/intelligence/retention/purge?max_age_hours=0"
    monkeypatch.delenv("DEEPSHIELD_ADMIN_TOKEN", raising=False)
    assert client.post(url).status_code == 403
    monkeypatch.setenv("DEEPSHIELD_ADMIN_TOKEN", "test-only-token")
    assert client.post(url, headers={"X-Admin-Token": "wrong"}).status_code == 403
    assert client.post(url, headers={"X-Admin-Token": "test-only-token"}).status_code == 200


def test_purge_removes_leftovers_that_have_no_job(tmp_path):
    """Direct /mXX/analyze calls and crashed requests leave files that no job row points to."""
    store = AnalysisJobStore(tmp_path / "jobs.sqlite3")
    root = tmp_path / "evidence"
    old, new = root / "m02" / "oldmedia", root / "m02" / "newmedia"
    for folder in (old, new):
        folder.mkdir(parents=True)
        (folder / "face_F1.jpg").write_bytes(b"jpg")
    stale_upload = root / "m02" / "_uploads" / "crashed.jpg"
    stale_upload.parent.mkdir()
    stale_upload.write_bytes(b"jpg")
    two_hours_ago = time.time() - 7200
    os.utime(old / "face_F1.jpg", (two_hours_ago, two_hours_ago))
    os.utime(stale_upload, (two_hours_ago, two_hours_ago))

    store.purge_orphans(max_age_hours=1, evidence_root=root)
    assert not old.exists() and not stale_upload.exists()
    assert new.exists()


@pytest.mark.parametrize("setting, loads", [("0", True), ("1", False)])
def test_image_only_api_leaves_models_to_the_worker(monkeypatch, setting, loads):
    from deep_shield.api import main

    warmed = []
    monkeypatch.setenv("DEEPSHIELD_IMAGE_ONLY", setting)
    monkeypatch.setattr(main.get_engine(), "warmup", lambda: warmed.append(True))
    with TestClient(main.app):
        pass
    assert bool(warmed) is loads
