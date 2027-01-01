"""Idempotent delta-sync ingestion service for POST /api/v1/sync/batch."""

from __future__ import annotations

from datetime import datetime, timezone

from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.models.screening import AnganwadiCentre, ScreeningRecord, SyncBatchLog
from app.schemas.sync import (
    BatchSyncRequest,
    BatchSyncResponse,
    RecordSyncResult,
    RecordSyncStatus,
    ScreeningRecordIn,
)


def _wkt_point(lat: float | None, lon: float | None) -> str | None:
    if lat is None or lon is None:
        return None
    return f"SRID=4326;POINT({lon:.6f} {lat:.6f})"


def process_sync_batch(db: Session, payload: BatchSyncRequest) -> BatchSyncResponse:
    """Validate and idempotently ingest a batch of mobile screening records."""
    now = datetime.now(timezone.utc)
    results: list[RecordSyncResult] = []
    accepted_count = 0
    duplicate_count = 0
    rejected_count = 0
    seen_in_batch: set[str] = set()

    # Ensure Anganwadi centre row exists for spatial indexing
    awc = db.get(AnganwadiCentre, payload.awc_code)
    if awc is None:
        first_lat = None
        first_lon = None
        for raw in payload.records:
            if raw.get("latitude") is not None and raw.get("longitude") is not None:
                first_lat = float(raw["latitude"])
                first_lon = float(raw["longitude"])
                break
        awc = AnganwadiCentre(
            awc_code=payload.awc_code,
            name=f"AWC {payload.awc_code}",
            latitude=first_lat,
            longitude=first_lon,
            geom=_wkt_point(first_lat, first_lon),
        )
        db.add(awc)
        db.flush()

    for raw_item in payload.records:
        raw_id = str(raw_item.get("screening_id", "unknown"))
        try:
            rec = ScreeningRecordIn.model_validate(raw_item)
        except ValidationError as exc:
            first_err = exc.errors()[0]
            loc = ".".join(str(part) for part in first_err.get("loc", []))
            msg = f"{loc}: {first_err.get('msg', 'validation error')}"
            results.append(
                RecordSyncResult(
                    screening_id=raw_id,
                    status=RecordSyncStatus.REJECTED,
                    error=msg,
                )
            )
            rejected_count += 1
            continue

        sid = str(rec.screening_id)
        if sid in seen_in_batch or db.get(ScreeningRecord, sid) is not None:
            results.append(
                RecordSyncResult(
                    screening_id=sid,
                    status=RecordSyncStatus.DUPLICATE_IGNORED,
                )
            )
            duplicate_count += 1
            continue

        seen_in_batch.add(sid)
        db_record = ScreeningRecord(
            screening_id=sid,
            batch_id=str(payload.batch_id),
            device_id=payload.device_id,
            awc_code=payload.awc_code,
            child_local_ref=rec.child_local_ref,
            age_months=rec.age_months,
            sex=rec.sex,
            weight_kg=rec.weight_kg,
            height_cm=rec.height_cm,
            muac_cm=rec.muac_cm,
            bilateral_pitting_edema=rec.bilateral_pitting_edema,
            whz_score=rec.whz_score,
            waz_score=rec.waz_score,
            haz_score=rec.haz_score,
            estimated_hb_tier=rec.estimated_hb_tier.value,
            overall_risk_tier=rec.overall_risk_tier.value,
            preferred_language=rec.preferred_language.value,
            calibration_quality_score=rec.calibration_quality_score,
            latitude=rec.latitude,
            longitude=rec.longitude,
            geom=_wkt_point(rec.latitude, rec.longitude),
            referral_recommended=rec.referral_recommended,
            clinical_disclaimer_ack=rec.clinical_disclaimer_ack,
            client_updated_at=rec.client_updated_at,
            server_received_at=now,
        )
        db.add(db_record)
        results.append(
            RecordSyncResult(
                screening_id=sid,
                status=RecordSyncStatus.ACCEPTED,
            )
        )
        accepted_count += 1

    batch_log = SyncBatchLog(
        batch_id=str(payload.batch_id),
        device_id=payload.device_id,
        awc_code=payload.awc_code,
        submitted_at=payload.submitted_at,
        server_received_at=now,
        accepted_count=accepted_count,
        duplicate_count=duplicate_count,
        rejected_count=rejected_count,
    )
    db.add(batch_log)
    db.commit()

    return BatchSyncResponse(
        batch_id=str(payload.batch_id),
        server_received_at=now,
        results=results,
        accepted_count=accepted_count,
        duplicate_count=duplicate_count,
        rejected_count=rejected_count,
    )
