"""PHC Dashboard API response schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel


class DashboardSummaryResponse(BaseModel):
    total_screenings: int
    pending_referrals: int
    acknowledged_referrals: int
    overall_risk_counts: dict[str, int]
    hb_tier_counts: dict[str, int]
    language_counts: dict[str, int]
    clinical_safety_disclaimer: dict[str, str]


class HeatmapFeature(BaseModel):
    type: str = "Feature"
    geometry: dict[str, Any]
    properties: dict[str, Any]


class HeatmapFeatureCollection(BaseModel):
    type: str = "FeatureCollection"
    features: list[HeatmapFeature]
    clinical_safety_disclaimer: str


class ReferralItem(BaseModel):
    screening_id: str
    awc_code: str
    child_local_ref: str
    age_months: int
    sex: str
    whz_score: float
    muac_cm: float | None
    bilateral_pitting_edema: bool
    overall_risk_tier: str
    estimated_hb_tier: str
    preferred_language: str
    calibration_quality_score: float
    latitude: float | None
    longitude: float | None
    referral_recommended: bool
    referral_acknowledged: bool
    referral_acknowledged_at: datetime | None
    client_updated_at: datetime
    server_received_at: datetime
    clinical_safety_label: str


class ReferralListResponse(BaseModel):
    total: int
    items: list[ReferralItem]
    clinical_safety_disclaimer: dict[str, str]
