"""FastAPI route definitions for PoshanScan sync and PHC dashboard."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from app.db import get_db
from app.models.screening import AnganwadiCentre, ScreeningRecord
from app.schemas.dashboard import (
    DashboardSummaryResponse,
    HeatmapFeature,
    HeatmapFeatureCollection,
    ReferralItem,
    ReferralListResponse,
)
from app.schemas.sync import (
    CLINICAL_SAFETY_DISCLAIMERS,
    BatchSyncRequest,
    BatchSyncResponse,
    EstimatedHbTier,
    OverallRiskTier,
    PreferredLanguage,
)
from app.services.sync_service import process_sync_batch

router = APIRouter()


def _severity_weight(overall_tier: str, hb_tier: str) -> float:
    weight = 0.25
    if overall_tier == OverallRiskTier.SEVERE_SAM.value:
        weight += 3.0
    elif overall_tier == OverallRiskTier.MAM.value:
        weight += 1.5
    if hb_tier == EstimatedHbTier.SEVERE.value:
        weight += 2.5
    elif hb_tier == EstimatedHbTier.MODERATE.value:
        weight += 1.5
    elif hb_tier == EstimatedHbTier.MILD.value:
        weight += 0.5
    return weight


def _referral_priority(rec: ScreeningRecord) -> tuple[int, int, float]:
    # Lower tuple sorts first: unacknowledged first, highest clinical urgency first, newest first
    ack_rank = 1 if rec.referral_acknowledged else 0
    urgency = 3
    if rec.overall_risk_tier == OverallRiskTier.SEVERE_SAM.value or rec.estimated_hb_tier == EstimatedHbTier.SEVERE.value:
        urgency = 0
    elif rec.overall_risk_tier == OverallRiskTier.MAM.value or rec.estimated_hb_tier == EstimatedHbTier.MODERATE.value:
        urgency = 1
    elif rec.referral_recommended:
        urgency = 2
    ts = rec.server_received_at.timestamp() if rec.server_received_at else 0.0
    return (ack_rank, urgency, -ts)


@router.get("/health")
def health_check(db: Session = Depends(get_db)) -> dict[str, str]:
    db.execute(text("SELECT 1"))
    return {"status": "ok", "service": "poshanscan-backend"}


@router.post("/api/v1/sync/batch", response_model=BatchSyncResponse)
def sync_batch(payload: BatchSyncRequest, db: Session = Depends(get_db)) -> BatchSyncResponse:
    """Frozen idempotent delta-sync endpoint (PROJECT_SPEC.md Section 4)."""
    return process_sync_batch(db=db, payload=payload)


@router.get("/api/v1/dashboard/summary", response_model=DashboardSummaryResponse)
def dashboard_summary(db: Session = Depends(get_db)) -> DashboardSummaryResponse:
    rows = db.scalars(select(ScreeningRecord)).all()
    overall_counts = {t.value: 0 for t in OverallRiskTier}
    hb_counts = {t.value: 0 for t in EstimatedHbTier}
    lang_counts = {t.value: 0 for t in PreferredLanguage}

    pending_refs = 0
    ack_refs = 0
    for r in rows:
        if r.overall_risk_tier in overall_counts:
            overall_counts[r.overall_risk_tier] += 1
        if r.estimated_hb_tier in hb_counts:
            hb_counts[r.estimated_hb_tier] += 1
        if r.preferred_language in lang_counts:
            lang_counts[r.preferred_language] += 1
        if r.referral_recommended:
            if r.referral_acknowledged:
                ack_refs += 1
            else:
                pending_refs += 1

    return DashboardSummaryResponse(
        total_screenings=len(rows),
        pending_referrals=pending_refs,
        acknowledged_referrals=ack_refs,
        overall_risk_counts=overall_counts,
        hb_tier_counts=hb_counts,
        language_counts=lang_counts,
        clinical_safety_disclaimer=CLINICAL_SAFETY_DISCLAIMERS,
    )


@router.get("/api/v1/dashboard/heatmap", response_model=HeatmapFeatureCollection)
def dashboard_heatmap(db: Session = Depends(get_db)) -> HeatmapFeatureCollection:
    rows = db.scalars(select(ScreeningRecord)).all()
    awc_map = {a.awc_code: a for a in db.scalars(select(AnganwadiCentre)).all()}

    clusters: dict[str, dict] = defaultdict(
        lambda: {
            "awc_code": "",
            "awc_name": "",
            "latitude": None,
            "longitude": None,
            "total": 0,
            "severe_sam": 0,
            "mam": 0,
            "severe_hb": 0,
            "moderate_hb": 0,
            "intensity_sum": 0.0,
        }
    )

    for r in rows:
        lat = r.latitude
        lon = r.longitude
        awc = awc_map.get(r.awc_code)
        if (lat is None or lon is None) and awc is not None:
            lat = awc.latitude
            lon = awc.longitude
        if lat is None or lon is None:
            continue

        c = clusters[r.awc_code]
        c["awc_code"] = r.awc_code
        c["awc_name"] = awc.name if awc else f"AWC {r.awc_code}"
        c["latitude"] = lat
        c["longitude"] = lon
        c["total"] += 1
        if r.overall_risk_tier == OverallRiskTier.SEVERE_SAM.value:
            c["severe_sam"] += 1
        elif r.overall_risk_tier == OverallRiskTier.MAM.value:
            c["mam"] += 1
        if r.estimated_hb_tier == EstimatedHbTier.SEVERE.value:
            c["severe_hb"] += 1
        elif r.estimated_hb_tier == EstimatedHbTier.MODERATE.value:
            c["moderate_hb"] += 1
        c["intensity_sum"] += _severity_weight(r.overall_risk_tier, r.estimated_hb_tier)

    features: list[HeatmapFeature] = []
    for c in clusters.values():
        features.append(
            HeatmapFeature(
                geometry={
                    "type": "Point",
                    "coordinates": [c["longitude"], c["latitude"]],
                },
                properties={
                    "awc_code": c["awc_code"],
                    "awc_name": c["awc_name"],
                    "total_screenings": c["total"],
                    "severe_sam_count": c["severe_sam"],
                    "mam_count": c["mam"],
                    "severe_anemia_count": c["severe_hb"],
                    "moderate_anemia_count": c["moderate_hb"],
                    "severity_weight": round(c["intensity_sum"], 2),
                },
            )
        )

    return HeatmapFeatureCollection(
        features=features,
        clinical_safety_disclaimer=CLINICAL_SAFETY_DISCLAIMERS["en"],
    )


@router.get("/api/v1/dashboard/referrals", response_model=ReferralListResponse)
def dashboard_referrals(
    awc_code: str | None = Query(default=None),
    acknowledged: bool | None = Query(default=None),
    include_all_flagged: bool = Query(default=True),
    db: Session = Depends(get_db),
) -> ReferralListResponse:
    stmt = select(ScreeningRecord)
    if awc_code:
        stmt = stmt.where(ScreeningRecord.awc_code == awc_code)
    if acknowledged is not None:
        stmt = stmt.where(ScreeningRecord.referral_acknowledged == acknowledged)

    rows = db.scalars(stmt).all()
    filtered = [
        r
        for r in rows
        if r.referral_recommended
        or (
            include_all_flagged
            and (
                r.overall_risk_tier != OverallRiskTier.NORMAL.value
                or r.estimated_hb_tier in (EstimatedHbTier.MODERATE.value, EstimatedHbTier.SEVERE.value)
            )
        )
    ]
    filtered.sort(key=_referral_priority)

    items = [
        ReferralItem(
            screening_id=r.screening_id,
            awc_code=r.awc_code,
            child_local_ref=r.child_local_ref,
            age_months=r.age_months,
            sex=r.sex,
            whz_score=r.whz_score,
            muac_cm=r.muac_cm,
            bilateral_pitting_edema=r.bilateral_pitting_edema,
            overall_risk_tier=r.overall_risk_tier,
            estimated_hb_tier=r.estimated_hb_tier,
            preferred_language=r.preferred_language,
            calibration_quality_score=r.calibration_quality_score,
            latitude=r.latitude,
            longitude=r.longitude,
            referral_recommended=r.referral_recommended,
            referral_acknowledged=r.referral_acknowledged,
            referral_acknowledged_at=r.referral_acknowledged_at,
            client_updated_at=r.client_updated_at,
            server_received_at=r.server_received_at,
            clinical_safety_label=CLINICAL_SAFETY_DISCLAIMERS.get(
                r.preferred_language, CLINICAL_SAFETY_DISCLAIMERS["en"]
            ),
        )
        for r in filtered
    ]

    return ReferralListResponse(
        total=len(items),
        items=items,
        clinical_safety_disclaimer=CLINICAL_SAFETY_DISCLAIMERS,
    )


@router.patch("/api/v1/dashboard/referrals/{screening_id}/ack")
def acknowledge_referral(screening_id: str, db: Session = Depends(get_db)) -> dict[str, str | bool]:
    rec = db.get(ScreeningRecord, screening_id)
    if rec is None:
        raise HTTPException(status_code=404, detail="Screening record not found")
    rec.referral_acknowledged = True
    rec.referral_acknowledged_at = datetime.now(timezone.utc)
    db.commit()
    return {
        "screening_id": rec.screening_id,
        "referral_acknowledged": True,
        "clinical_safety_disclaimer": CLINICAL_SAFETY_DISCLAIMERS["en"],
    }
