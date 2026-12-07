import os
import shutil
import uuid
from datetime import date, datetime
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from sqlalchemy.orm import Session

from app.config import settings
from app.database import get_db
from app.models import MonitoringZone, SatelliteScene
from app.schemas import SatelliteSceneSchema
from app.core.deps import get_current_user, require_roles, log_audit
from app.services.satellite_provider import get_satellite_provider

router = APIRouter(prefix="/api/imagery", tags=["Satellite Imagery"])

ALLOWED_IMAGE_TYPES = {
    ".jpg": {"image/jpeg"},
    ".jpeg": {"image/jpeg"},
    ".png": {"image/png"},
    ".tif": {"image/tiff", "image/tif"},
    ".tiff": {"image/tiff", "image/tif"},
}
MAX_IMAGE_UPLOAD_BYTES = 20 * 1024 * 1024


def _validate_image_upload(file: UploadFile) -> str:
    """Validate the actual image payload, not only its user-supplied filename."""
    suffix = Path(file.filename or "").suffix.lower()
    allowed_types = ALLOWED_IMAGE_TYPES.get(suffix)
    if not allowed_types:
        raise HTTPException(status_code=400, detail="Unsupported image format. Allowed: JPG, PNG, TIF.")

    content_type = (file.content_type or "").split(";", 1)[0].strip().lower()
    if content_type and content_type not in allowed_types:
        raise HTTPException(status_code=400, detail="Image extension and content type do not match.")
    return suffix


def _store_image(file_path: str, suffix: str) -> tuple[str, str]:
    """Decode the uploaded image and create a normalized JPEG thumbnail."""
    try:
        with Image.open(file_path) as image:
            image.verify()
        with Image.open(file_path) as image:
            image_format = (image.format or "").upper()
            expected_formats = {
                ".jpg": {"JPEG"}, ".jpeg": {"JPEG"}, ".png": {"PNG"},
                ".tif": {"TIFF"}, ".tiff": {"TIFF"},
            }
            if image_format not in expected_formats[suffix]:
                raise HTTPException(status_code=400, detail="Uploaded file content does not match its extension.")
            image = image.convert("RGB")
            image.thumbnail((256, 256))
            thumb_name = f"thumb_{Path(file_path).stem}.jpg"
            thumb_path = os.path.join(settings.STORAGE_DIR, "imagery", thumb_name)
            image.save(thumb_path, "JPEG", quality=85, optimize=True)
            return f"/storage/imagery/{Path(file_path).name}", f"/storage/imagery/{thumb_name}"
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid supported image.") from exc


@router.get("", response_model=List[SatelliteSceneSchema])
def list_imagery(
    zone_id: Optional[int] = None,
    provider: Optional[str] = None,
    db: Session = Depends(get_db),
    current_user=Depends(get_current_user),
):
    query = db.query(SatelliteScene)
    if zone_id is not None:
        query = query.filter(SatelliteScene.zone_id == zone_id)
    if provider:
        query = query.filter(SatelliteScene.provider == provider)
    scenes = query.order_by(SatelliteScene.acquisition_date.desc()).all()
    return [SatelliteSceneSchema.model_validate(scene) for scene in scenes]


@router.get("/{scene_id}", response_model=SatelliteSceneSchema)
def get_scene(
    scene_id: int,
    db: Session = Depends(get_db),
    current_user=Depends(get_current_user),
):
    scene = db.query(SatelliteScene).filter(SatelliteScene.id == scene_id).first()
    if not scene:
        raise HTTPException(status_code=404, detail="Scene not found")
    return SatelliteSceneSchema.model_validate(scene)


@router.post("/upload", response_model=SatelliteSceneSchema)
async def upload_imagery(
    file: UploadFile = File(...),
    title: str = Form(...),
    acquisition_date: str = Form(...),
    zone_id: Optional[int] = Form(None),
    provider: str = Form("LOCAL_UPLOAD"),
    cloud_coverage: float = Form(0.0),
    db: Session = Depends(get_db),
    current_user=Depends(require_roles(["ADMIN", "MONITORING_OFFICER"])),
):
    suffix = _validate_image_upload(file)
    if not title.strip():
        raise HTTPException(status_code=400, detail="Image title is required.")
    if not 0 <= cloud_coverage <= 100:
        raise HTTPException(status_code=400, detail="Cloud coverage must be between 0 and 100 percent.")
    try:
        parsed_date = date.fromisoformat(acquisition_date)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Acquisition date must use YYYY-MM-DD format.") from exc
    if zone_id is not None and not db.query(MonitoringZone.id).filter(MonitoringZone.id == zone_id).first():
        raise HTTPException(status_code=404, detail="Monitoring zone not found.")

    filename = f"{uuid.uuid4()}{suffix}"
    dest_path = os.path.join(settings.STORAGE_DIR, "imagery", filename)
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    size = 0
    try:
        with open(dest_path, "wb") as destination:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_IMAGE_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="Image upload exceeds the 20 MB limit.")
                destination.write(chunk)
        if size == 0:
            raise HTTPException(status_code=400, detail="Uploaded image is empty.")

        image_url, thumb_url = _store_image(dest_path, suffix)
        scene = SatelliteScene(
            title=title.strip(),
            provider=provider.strip() or "LOCAL_UPLOAD",
            acquisition_date=parsed_date.isoformat(),
            cloud_coverage_percentage=cloud_coverage,
            resolution_meters=10.0,
            image_path=dest_path,
            image_url=image_url,
            thumbnail_url=thumb_url,
            zone_id=zone_id,
            created_at=datetime.utcnow(),
        )
        db.add(scene)
        db.commit()
        db.refresh(scene)
    except Exception:
        db.rollback()

        if os.path.exists(dest_path):
            os.remove(dest_path)

        thumb_path = os.path.join(
            settings.STORAGE_DIR,
            "imagery",
            f"thumb_{Path(dest_path).stem}.jpg"
        )

        if os.path.exists(thumb_path):
            os.remove(thumb_path)

        raise
    finally:
        await file.close()

    log_audit(db, current_user.email, "UPLOAD_IMAGERY", "SATELLITE_SCENE", str(scene.id), f"Uploaded scene {title.strip()}")
    return SatelliteSceneSchema.model_validate(scene)


@router.get("/provider/search")
def search_provider_imagery(
    zone_id: int,
    start_date: str = "2026-01-01",
    end_date: str = "2026-10-23",
    db: Session = Depends(get_db),
    current_user=Depends(get_current_user),
):
    zone = db.query(MonitoringZone).filter(MonitoringZone.id == zone_id).first()
    if not zone:
        raise HTTPException(status_code=404, detail="Monitoring zone not found.")
    try:
        start = date.fromisoformat(start_date)
        end = date.fromisoformat(end_date)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Dates must use YYYY-MM-DD format.") from exc
    if end < start:
        raise HTTPException(status_code=400, detail="End date cannot be earlier than start date.")

    provider = get_satellite_provider("COPERNICUS" if settings.COPERNICUS_ENABLED else "LOCAL")
    results = provider.search_scenes(
        bbox=[77.6, 12.9, 77.7, 13.0],
        start_date=start.isoformat(),
        end_date=end.isoformat(),
    )
    return {
        "provider": "Copernicus Sentinel-2 CDSE" if settings.COPERNICUS_ENABLED else "TerraGuard Local Karnataka Demo Repository",
        "results": results,
    }
