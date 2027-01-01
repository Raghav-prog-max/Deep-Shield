"""API for linking independent engine outputs for reviewer navigation."""
from pathlib import Path
import os
import re
import secrets
import tempfile
import uuid
from datetime import datetime, timezone
from io import BytesIO
from typing import Literal

from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from deep_shield.api import uploads
from deep_shield.api.checks import CHECKS, parse_checks, select_checks
from deep_shield.api.routes_deepfake import get_engine as get_m02_engine
from deep_shield.api.routes_forensics import get_engine as get_m04_engine
from deep_shield.api.routes_threat import get_engine as get_m01_engine
from deep_shield.api.routes_video_events import get_engine as get_m03_engine
from deep_shield.engines.deepfake.media import MediaError, media_kind
from deep_shield.intelligence import IntelligenceResult, LinkRequest, link_module_results
from deep_shield.engines.threat.config import parse_zones
from deep_shield.jobs import AnalysisJobStore, JobRecord
from deep_shield.jobs.store import Decision
from deep_shield.reporting import render_analysis_report

router = APIRouter(prefix="/api/v1/intelligence", tags=["Cross-module Intelligence"])
_JOB_ID = re.compile(r"^[a-f0-9]{32}$")


def _analyze_path(path: Path, filename: str, zones) -> IntelligenceResult:
    kind = media_kind(path)
    results = [
        get_m01_engine().analyze(path, zones=zones, source_name=filename),
        get_m02_engine().analyze(path, source_name=filename),
    ]
    if kind == "video":
        results.append(get_m03_engine().analyze(path, zones=zones, source_name=filename))
    results.append(get_m04_engine().analyze(path, source_name=filename))
    return link_module_results(results)


@router.post("/link", response_model=IntelligenceResult)
def link_results(request: LinkRequest):
    """Link submitted ModuleResults by same-media time and region overlap."""
    try:
        return link_module_results(request.module_results)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/analyze", response_model=IntelligenceResult,
             dependencies=[Depends(uploads.limit_upload_rate)])
def analyze_all(
    file: UploadFile = File(...),
    zones: str = Form("", description="Optional normalized polygons used by M01 and M03."),
):
    """Run applicable engines sequentially on one uploaded source file."""
    try:
        parsed_zones = parse_zones(zones or None)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    with tempfile.TemporaryDirectory(prefix="deep_shield_analysis_") as temporary:
        source, filename = uploads.save_upload(file, Path(temporary), "source")
        try:
            return _analyze_path(source, filename, parsed_zones)
        except (MediaError, OSError, ValueError) as exc:
            raise HTTPException(422, f"Unreadable media: {exc}") from exc


@router.post("/jobs", response_model=JobRecord, status_code=202,
             dependencies=[Depends(uploads.limit_upload_rate)])
def create_job(
    file: UploadFile = File(...),
    zones: str = Form("", description="Optional normalized polygons used by M01 and M03."),
    checks: str = Form("", description="Comma-separated names from GET /checks. Empty runs the defaults."),
):
    """Queue analysis and return a job ID for status/result polling."""
    try:
        parsed_zones = parse_zones(zones or None)
        chosen = parse_checks(checks)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    store = AnalysisJobStore()
    if store.count_active() >= uploads.max_queued_jobs():
        raise HTTPException(503, "The analysis queue is full. Try again in a few minutes.",
                            headers={"Retry-After": "120"})
    destination = Path(os.getenv("DEEPSHIELD_JOB_UPLOAD_DIR", "evidence_store/jobs/uploads"))
    if not destination.is_absolute():
        destination = Path(__file__).resolve().parents[2] / destination
    job_id = uuid.uuid4().hex
    source_path, filename = uploads.save_upload(file, destination, job_id)
    try:
        names = select_checks(chosen, media_kind(source_path))
        return store.create(job_id, filename, source_path, [zone.model_dump() for zone in parsed_zones], names)
    except ValueError as exc:
        source_path.unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception:
        source_path.unlink(missing_ok=True)
        raise


@router.get("/checks")
def list_checks():
    """The checks a job can run, in the order they run."""
    return [{"name": name, "media": check.media, "default_for": check.default_for}
            for name, check in CHECKS.items()]


@router.get("/limits")
def upload_limits():
    """The limits this server enforces, so the web page can show the real values."""
    return {
        "image_only": uploads.image_only(),
        "max_upload_mb": uploads.max_upload_mb(),
        "uploads_per_hour": uploads.uploads_per_hour(),
        "retention_hours": uploads.retention_hours(),
    }


@router.get("/jobs/{job_id}", response_model=JobRecord)
def get_job(job_id: str):
    if not _JOB_ID.fullmatch(job_id):
        raise HTTPException(400, "Invalid job ID")
    job = AnalysisJobStore().get(job_id)
    if job is None:
        raise HTTPException(404, "Analysis job not found")
    return job


@router.get("/jobs/{job_id}/result", response_model=IntelligenceResult)
def get_job_result(job_id: str):
    if not _JOB_ID.fullmatch(job_id):
        raise HTTPException(400, "Invalid job ID")
    job = AnalysisJobStore().get(job_id)
    if job is None:
        raise HTTPException(404, "Analysis job not found")
    if job.result is None:
        raise HTTPException(409, f"Job is {job.status}; result is not available yet")
    return job.result


@router.get("/jobs/{job_id}/report.pdf")
def get_job_report(job_id: str):
    if not _JOB_ID.fullmatch(job_id):
        raise HTTPException(400, "Invalid job ID")
    job = AnalysisJobStore().get(job_id)
    if job is None:
        raise HTTPException(404, "Analysis job not found")
    if job.result is None:
        raise HTTPException(409, f"Job is {job.status}; report is not available yet")
    content = render_analysis_report(job.result, job.job_id, decision=job.decision, note=job.error)
    return StreamingResponse(
        BytesIO(content),
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="deep-shield-{job.job_id}.pdf"'},
    )


class DecisionInput(BaseModel):
    verdict: Literal["edited", "not_edited", "needs_more_checks"]
    reason: str = Field(min_length=1, max_length=2000)


@router.put("/jobs/{job_id}/decision", response_model=Decision)
def save_decision(job_id: str, decision: DecisionInput):
    """Record what the reviewer decided. It replaces an earlier decision and appears in the PDF."""
    if not _JOB_ID.fullmatch(job_id):
        raise HTTPException(400, "Invalid job ID")
    reason = decision.reason.strip()
    if not reason:
        raise HTTPException(422, "Give a reason for the decision")
    store = AnalysisJobStore()
    job = store.get(job_id)
    if job is None:
        raise HTTPException(404, "Analysis job not found")
    if job.result is None:
        raise HTTPException(409, f"Job is {job.status}; there is no result to decide on yet")
    saved = Decision(verdict=decision.verdict, reason=reason,
                     decided_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    store.save_decision(job_id, saved)
    return saved


@router.delete("/jobs/{job_id}")
def delete_job(job_id: str):
    """Retention control: delete a job record and its derived evidence."""
    if not _JOB_ID.fullmatch(job_id):
        raise HTTPException(400, "Invalid job ID")
    if not AnalysisJobStore().delete(job_id):
        raise HTTPException(404, "Analysis job not found")
    return {"deleted": job_id}


@router.post("/retention/purge")
def purge_expired_jobs(max_age_hours: float = 168.0, x_admin_token: str = Header("")):
    """Delete every finished job older than max_age_hours. Affects all users, so it needs
    the X-Admin-Token header to match DEEPSHIELD_ADMIN_TOKEN; without that setting it is off."""
    expected = os.getenv("DEEPSHIELD_ADMIN_TOKEN", "")
    if not expected or not secrets.compare_digest(x_admin_token.encode(), expected.encode()):
        raise HTTPException(403, "Admin token required")
    if max_age_hours < 0:
        raise HTTPException(422, "max_age_hours must be non-negative")
    purged = AnalysisJobStore().purge_expired(max_age_hours)
    return {"purged_jobs": purged, "max_age_hours": max_age_hours}


@router.get("/models")
def list_loaded_models_and_parameters():
    """Return all loaded weights, revisions, parameter counts, and calibrated thresholds across M01-M04."""
    return {
        "m01_threat_intelligence": get_m01_engine().health(),
        "m02_deepfake_image_integrity": get_m02_engine().health(),
        "m03_video_events": get_m03_engine().health(),
        "m04_visual_forensics": get_m04_engine().health(),
    }
