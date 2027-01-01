"""Frozen Sync API schemas for POST /api/v1/sync/batch (PROJECT_SPEC.md Section 4)."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field, field_validator


class EstimatedHbTier(str, Enum):
    NORMAL = "NORMAL"
    MILD = "MILD"
    MODERATE = "MODERATE"
    SEVERE = "SEVERE"


class OverallRiskTier(str, Enum):
    NORMAL = "NORMAL"
    MAM = "MAM"
    SEVERE_SAM = "SEVERE_SAM"


class PreferredLanguage(str, Enum):
    EN = "en"
    HI = "hi"
    OR = "or"


class RecordSyncStatus(str, Enum):
    ACCEPTED = "ACCEPTED"
    DUPLICATE_IGNORED = "DUPLICATE_IGNORED"
    REJECTED = "REJECTED"


CLINICAL_SAFETY_DISCLAIMERS: dict[str, str] = {
    "en": "First-Level Screening / Triage Risk (Not a Confirmatory Diagnosis)",
    "hi": "प्रथम-स्तरीय स्क्रीनिंग / ट्राइएज जोखिम (पुष्टिकारक निदान नहीं)",
    "or": "ପ୍ରଥମ-ସ୍ତରୀୟ ସ୍କ୍ରିନିଂ / ଟ୍ରାଇଏଜ୍ ବିପଦ (ନିଶ୍ଚିତ ରୋଗ ନିର୍ଣ୍ଣୟ ନୁହେଁ)",
}


class ScreeningRecordIn(BaseModel):
    """Validated screening record payload inside a delta-sync batch."""

    screening_id: UUID
    client_updated_at: datetime
    child_local_ref: str = Field(min_length=1, max_length=128)
    age_months: int = Field(ge=0, le=60)
    sex: str = Field(pattern="^(M|F)$")
    weight_kg: float = Field(gt=0.5, le=45.0)
    height_cm: float = Field(ge=40.0, le=135.0)
    muac_cm: float | None = Field(default=None, ge=6.0, le=30.0)
    bilateral_pitting_edema: bool = False
    whz_score: float = Field(ge=-10.0, le=10.0)
    waz_score: float = Field(ge=-10.0, le=10.0)
    haz_score: float = Field(ge=-10.0, le=10.0)

    # Frozen contract enums
    estimated_hb_tier: EstimatedHbTier
    overall_risk_tier: OverallRiskTier
    preferred_language: PreferredLanguage

    calibration_quality_score: float = Field(ge=0.0, le=1.0)
    latitude: float | None = Field(default=None, ge=-90.0, le=90.0)
    longitude: float | None = Field(default=None, ge=-180.0, le=180.0)
    referral_recommended: bool
    clinical_disclaimer_ack: bool

    @field_validator("clinical_disclaimer_ack")
    @classmethod
    def _must_ack_disclaimer(cls, value: bool) -> bool:
        if not value:
            raise ValueError("clinical_disclaimer_ack must be true for screening triage records.")
        return value


class BatchSyncRequest(BaseModel):
    """Frozen POST /api/v1/sync/batch request envelope.

    `records` are validated per-item inside the service so a single invalid
    record does not reject valid records in the same offline batch.
    """

    batch_id: UUID
    device_id: str = Field(min_length=1, max_length=128)
    awc_code: str = Field(min_length=1, max_length=64)
    submitted_at: datetime
    records: list[dict[str, Any]] = Field(min_length=1, max_length=200)


class RecordSyncResult(BaseModel):
    screening_id: str
    status: RecordSyncStatus
    error: str | None = None


class BatchSyncResponse(BaseModel):
    batch_id: str
    server_received_at: datetime
    results: list[RecordSyncResult]
    accepted_count: int
    duplicate_count: int
    rejected_count: int
