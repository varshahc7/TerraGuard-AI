import os
import uuid
from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks, UploadFile, File, Form
from sqlalchemy.orm import Session
from typing import List, Optional
from datetime import datetime
from PIL import Image, UnidentifiedImageError

from app.config import settings
from app.database import get_db, SessionLocal
from app.models import DetectionJob, DetectedChange, SatelliteScene, MonitoringZone
from app.schemas import (
    DetectionJobCreate, DetectionJobResponse, DetectedChangeSchema,
    LevirPredictionRequest, LevirPredictionResponse
)
from app.core.deps import get_current_user, require_roles, log_audit
from app.services.change_detection.service import change_detection_service
from app.services.levir_service import levir_model_service

router = APIRouter(prefix="/api/analysis", tags=["AI Change Detection Analysis"])

MAX_LEVIR_UPLOAD_BYTES = 20 * 1024 * 1024
ALLOWED_LEVIR_FORMATS = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".tif": "TIFF", ".tiff": "TIFF"}


def _run_levir_prediction(earlier_path: str, later_path: str, threshold: float):
    try:
        return levir_model_service.run_prediction(
            earlier_path=earlier_path, later_path=later_path, threshold=threshold,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Registered scene image is unavailable.") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Model prediction failed.") from exc



def execute_detection_background(job_id: int):
    """Background worker for long-running change detection pipeline"""
    db = SessionLocal()
    try:
        change_detection_service.run_detection_pipeline(db, job_id)
    except Exception as e:
        print(f"Background execution error for job {job_id}: {e}")
    finally:
        db.close()

@router.get("/jobs", response_model=List[DetectionJobResponse])
def list_jobs(db: Session = Depends(get_db), current_user = Depends(get_current_user)):
    jobs = db.query(DetectionJob).order_by(DetectionJob.created_at.desc()).all()
    results = []
    for j in jobs:
        count = db.query(DetectedChange).filter(DetectedChange.job_id == j.id).count()
        res = DetectionJobResponse.model_validate(j)
        res.changes_count = count
        results.append(res)
    return results

@router.get("/jobs/{job_id}", response_model=DetectionJobResponse)
def get_job(job_id: int, db: Session = Depends(get_db), current_user = Depends(get_current_user)):
    job = db.query(DetectionJob).filter(DetectionJob.id == job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    count = db.query(DetectedChange).filter(DetectedChange.job_id == job.id).count()
    res = DetectionJobResponse.model_validate(job)
    res.changes_count = count
    return res

@router.post("/run", response_model=DetectionJobResponse)
def run_analysis(
    req: DetectionJobCreate,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
    current_user = Depends(require_roles(["ADMIN", "MONITORING_OFFICER"]))
):
    job_code = f"JOB-{uuid.uuid4().hex[:8].upper()}"
    job = DetectionJob(
        job_code=job_code,
        zone_id=req.zone_id,
        historical_scene_id=req.historical_scene_id,
        recent_scene_id=req.recent_scene_id,
        algorithm=req.algorithm,
        status="PENDING",
        progress=0,
        parameters=req.parameters,
        created_at=datetime.utcnow()
    )
    db.add(job)
    db.commit()
    db.refresh(job)

    # Launch in background so API remains fast & non-blocking
    background_tasks.add_task(execute_detection_background, job.id)

    log_audit(db, current_user.email, "LAUNCH_DETECTION", "DETECTION_JOB", str(job.id), f"Launched {job.job_code}")

    res = DetectionJobResponse.model_validate(job)
    res.changes_count = 0
    return res

@router.get("/changes", response_model=List[DetectedChangeSchema])
def list_changes(
    zone_id: Optional[int] = None,
    category: Optional[str] = None,
    risk_level: Optional[str] = None,
    trend: Optional[str] = None,
    db: Session = Depends(get_db),
    current_user = Depends(get_current_user)
):
    query = db.query(DetectedChange)
    if zone_id:
        query = query.filter(DetectedChange.zone_id == zone_id)
    if category:
        query = query.filter(DetectedChange.category == category)
    if risk_level:
        query = query.filter(DetectedChange.risk_level == risk_level)
    if trend:
        query = query.filter(DetectedChange.trend == trend)
    changes = query.order_by(DetectedChange.created_at.desc()).all()
    return [DetectedChangeSchema.model_validate(c) for c in changes]

@router.post("/levir/predict", response_model=LevirPredictionResponse)
def predict_levir_change(req: LevirPredictionRequest, db: Session = Depends(get_db),
                         current_user=Depends(get_current_user)):
    """Run inference against registered scenes only; arbitrary local paths are rejected."""
    if not req.earlier_scene_id or not req.later_scene_id:
        raise HTTPException(status_code=400, detail="Both earlier_scene_id and later_scene_id are required.")
    if req.earlier_scene_id == req.later_scene_id:
        raise HTTPException(status_code=400, detail="Select two different satellite scenes.")
    hist_scene = db.query(SatelliteScene).filter(SatelliteScene.id == req.earlier_scene_id).first()
    recent_scene = db.query(SatelliteScene).filter(SatelliteScene.id == req.later_scene_id).first()
    if not hist_scene:
        raise HTTPException(status_code=404, detail="Earlier satellite scene not found.")
    if not recent_scene:
        raise HTTPException(status_code=404, detail="Later satellite scene not found.")

    prediction = _run_levir_prediction(
        hist_scene.image_path, recent_scene.image_path,
        req.threshold if req.threshold is not None else 0.7,
    )
    candidate_alert_id = candidate_alert_code = None
    if req.generate_alert:
        target_zone_id = req.zone_id or recent_scene.zone_id or hist_scene.zone_id
        if target_zone_id is None:
            raise HTTPException(status_code=400, detail="A monitoring zone is required to generate an alert.")
        if not db.query(MonitoringZone.id).filter(MonitoringZone.id == target_zone_id).first():
            raise HTTPException(status_code=404, detail="Monitoring zone not found.")
        alert = levir_model_service.generate_potential_change_alert(
            db=db, prediction_result=prediction, zone_id=target_zone_id,
            historical_scene=hist_scene, recent_scene=recent_scene, parcel_id=req.parcel_id,
        )
        if alert:
            candidate_alert_id, candidate_alert_code = alert.id, alert.alert_code
            log_audit(db, current_user.email, "GENERATE_LEVIR_ALERT", "ALERT", str(alert.id),
                      f"Generated alert {alert.alert_code} via LEVIR-CD+ model")
    return LevirPredictionResponse(
        model_name=prediction["model_name"], model_type=prediction["model_type"],
        feature_schema=prediction["feature_schema"], threshold=prediction["threshold"],
        dimensions=prediction["dimensions"], total_pixels=prediction["total_pixels"],
        changed_pixels=prediction["changed_pixels"],
        changed_pixel_percentage=prediction["changed_pixel_percentage"],
        mean_probability=prediction["mean_probability"], max_probability=prediction["max_probability"],
        min_probability=prediction["min_probability"], mask_url=prediction["mask_url"],
        overlay_url=prediction["overlay_url"], earlier_image_url=hist_scene.image_url,
        later_image_url=recent_scene.image_url, candidate_alert_id=candidate_alert_id,
        candidate_alert_code=candidate_alert_code, disclaimer=prediction["disclaimer"],
    )


@router.post("/levir/predict-upload", response_model=LevirPredictionResponse)
async def predict_levir_upload(
    earlier_file: UploadFile = File(...), later_file: UploadFile = File(...),
    threshold: float = Form(0.7), zone_id: Optional[int] = Form(None),
    generate_alert: bool = Form(False), db: Session = Depends(get_db),
    current_user=Depends(get_current_user),
):
    """Validate uploaded JPG/PNG/TIFF pairs and cap each file at 20 MB."""
    if not 0 <= threshold <= 1:
        raise HTTPException(status_code=400, detail="Threshold must be between 0 and 1.")
    if generate_alert and zone_id is None:
        raise HTTPException(status_code=400, detail="A monitoring zone is required to generate an alert.")
    if zone_id is not None and not db.query(MonitoringZone.id).filter(MonitoringZone.id == zone_id).first():
        raise HTTPException(status_code=404, detail="Monitoring zone not found.")

    upload_dir = os.path.join(settings.STORAGE_DIR, "imagery")
    os.makedirs(upload_dir, exist_ok=True)
    token = uuid.uuid4().hex
    saved_paths = []
    try:
        for upload, label in ((earlier_file, "earlier"), (later_file, "later")):
            suffix = os.path.splitext(upload.filename or "")[1].lower()
            expected_format = ALLOWED_LEVIR_FORMATS.get(suffix)
            if expected_format is None:
                raise HTTPException(status_code=400, detail="Images must be JPG, PNG or TIFF files.")
            content_type = (upload.content_type or "").split(";", 1)[0].lower()
            expected_types = {"JPEG": {"image/jpeg"}, "PNG": {"image/png"},
                              "TIFF": {"image/tiff", "image/tif"}}
            if content_type and content_type not in expected_types[expected_format]:
                raise HTTPException(status_code=400, detail="Image extension and content type do not match.")
            path = os.path.join(upload_dir, f"levir_{label}_{token}{suffix}")
            saved_paths.append(path)
            total = 0
            with open(path, "wb") as output:
                while chunk := await upload.read(1024 * 1024):
                    total += len(chunk)
                    if total > MAX_LEVIR_UPLOAD_BYTES:
                        raise HTTPException(status_code=413, detail="Each image must be 20 MB or smaller.")
                    output.write(chunk)
            if total == 0:
                raise HTTPException(status_code=400, detail="Uploaded image cannot be empty.")
            try:
                with Image.open(path) as img:
                    img.verify()
                with Image.open(path) as img:
                    if img.format != expected_format:
                        raise HTTPException(status_code=400, detail="Image contents do not match the filename extension.")
            except HTTPException:
                raise
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                raise HTTPException(status_code=400, detail="Uploaded file is not a valid image.") from exc

        prediction = _run_levir_prediction(saved_paths[0], saved_paths[1], threshold)
        candidate_alert_id = candidate_alert_code = None
        if generate_alert and zone_id is not None:
            alert = levir_model_service.generate_potential_change_alert(
                db=db, prediction_result=prediction, zone_id=zone_id,
                historical_scene=None, recent_scene=None,
            )
            if alert:
                candidate_alert_id, candidate_alert_code = alert.id, alert.alert_code
                log_audit(db, current_user.email, "GENERATE_LEVIR_ALERT", "ALERT", str(alert.id),
                          f"Generated alert {alert.alert_code} via LEVIR-CD+ model")
        return LevirPredictionResponse(
            model_name=prediction["model_name"], model_type=prediction["model_type"],
            feature_schema=prediction["feature_schema"], threshold=prediction["threshold"],
            dimensions=prediction["dimensions"], total_pixels=prediction["total_pixels"],
            changed_pixels=prediction["changed_pixels"],
            changed_pixel_percentage=prediction["changed_pixel_percentage"],
            mean_probability=prediction["mean_probability"], max_probability=prediction["max_probability"],
            min_probability=prediction["min_probability"], mask_url=prediction["mask_url"],
            overlay_url=prediction["overlay_url"],
            earlier_image_url=f"/storage/imagery/{os.path.basename(saved_paths[0])}",
            later_image_url=f"/storage/imagery/{os.path.basename(saved_paths[1])}",
            candidate_alert_id=candidate_alert_id, candidate_alert_code=candidate_alert_code,
            disclaimer=prediction["disclaimer"],
        )
    except Exception:
        db.rollback()
        raise
    finally:
        for path in saved_paths:
            if os.path.exists(path):
                os.remove(path)
        await earlier_file.close()
        await later_file.close()
