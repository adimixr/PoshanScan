"""Integration tests for frozen POST /api/v1/sync/batch contract & PHC dashboard endpoints."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from app.db import Base, build_engine, get_db
from app.main import create_app
from app.schemas.sync import CLINICAL_SAFETY_DISCLAIMERS


@pytest.fixture()
def client(tmp_path):
    db_path = tmp_path / "test_poshanscan.db"
    engine = build_engine(f"sqlite:///{db_path}")
    Base.metadata.create_all(bind=engine)
    TestingSession = sessionmaker(bind=engine, autocommit=False, autoflush=False)

    app = create_app()

    def override_get_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()
    engine.dispose()


def _sample_record(
    screening_id: str | None = None,
    hb_tier: str = "MODERATE",
    risk_tier: str = "MAM",
    lang: str = "or",
    referral: bool = True,
) -> dict:
    return {
        "screening_id": screening_id or str(uuid.uuid4()),
        "client_updated_at": datetime.now(timezone.utc).isoformat(),
        "child_local_ref": "AWC-01-CHILD-09",
        "age_months": 24,
        "sex": "F",
        "weight_kg": 9.4,
        "height_cm": 82.0,
        "muac_cm": 11.8,
        "bilateral_pitting_edema": False,
        "whz_score": -2.45,
        "waz_score": -2.10,
        "haz_score": -1.65,
        "estimated_hb_tier": hb_tier,
        "overall_risk_tier": risk_tier,
        "preferred_language": lang,
        "calibration_quality_score": 0.91,
        "latitude": 20.2961,
        "longitude": 85.8245,
        "referral_recommended": referral,
        "clinical_disclaimer_ack": True,
    }


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_sync_batch_idempotency_and_partial_rejection(client: TestClient) -> None:
    sid_valid = str(uuid.uuid4())
    sid_invalid_enum = str(uuid.uuid4())

    bad_record = _sample_record(screening_id=sid_invalid_enum)
    bad_record["estimated_hb_tier"] = "CRITICAL"  # Violates frozen enum

    payload = {
        "batch_id": str(uuid.uuid4()),
        "device_id": "android-redmi-9a-001",
        "awc_code": "AWC-ODISHA-101",
        "submitted_at": datetime.now(timezone.utc).isoformat(),
        "records": [
            _sample_record(screening_id=sid_valid, hb_tier="SEVERE", risk_tier="SEVERE_SAM", lang="hi"),
            bad_record,
        ],
    }

    # First submission: 1 accepted, 1 rejected (invalid enum does not corrupt valid record)
    r1 = client.post("/api/v1/sync/batch", json=payload)
    assert r1.status_code == 200
    body1 = r1.json()
    assert body1["accepted_count"] == 1
    assert body1["duplicate_count"] == 0
    assert body1["rejected_count"] == 1
    assert body1["results"][0]["status"] == "ACCEPTED"
    assert body1["results"][1]["status"] == "REJECTED"

    # Second identical submission of the valid record: idempotent DUPLICATE_IGNORED
    replay_payload = {
        "batch_id": str(uuid.uuid4()),
        "device_id": "android-redmi-9a-001",
        "awc_code": "AWC-ODISHA-101",
        "submitted_at": datetime.now(timezone.utc).isoformat(),
        "records": [
            _sample_record(screening_id=sid_valid, hb_tier="SEVERE", risk_tier="SEVERE_SAM", lang="hi"),
        ],
    }
    r2 = client.post("/api/v1/sync/batch", json=replay_payload)
    assert r2.status_code == 200
    body2 = r2.json()
    assert body2["accepted_count"] == 0
    assert body2["duplicate_count"] == 1
    assert body2["results"][0]["status"] == "DUPLICATE_IGNORED"


def test_frozen_enums_and_dashboard_endpoints(client: TestClient) -> None:
    # Submit all three frozen languages & risk combinations
    batch = {
        "batch_id": str(uuid.uuid4()),
        "device_id": "android-awc-02",
        "awc_code": "AWC-ODISHA-202",
        "submitted_at": datetime.now(timezone.utc).isoformat(),
        "records": [
            _sample_record(hb_tier="NORMAL", risk_tier="NORMAL", lang="en", referral=False),
            _sample_record(hb_tier="MILD", risk_tier="MAM", lang="hi", referral=False),
            _sample_record(hb_tier="SEVERE", risk_tier="SEVERE_SAM", lang="or", referral=True),
        ],
    }
    sync_resp = client.post("/api/v1/sync/batch", json=batch)
    assert sync_resp.status_code == 200
    assert sync_resp.json()["accepted_count"] == 3

    summary = client.get("/api/v1/dashboard/summary").json()
    assert summary["total_screenings"] == 3
    assert summary["pending_referrals"] == 1
    assert summary["overall_risk_counts"] == {"NORMAL": 1, "MAM": 1, "SEVERE_SAM": 1}
    assert summary["hb_tier_counts"]["SEVERE"] == 1
    assert summary["language_counts"] == {"en": 1, "hi": 1, "or": 1}
    assert summary["clinical_safety_disclaimer"] == CLINICAL_SAFETY_DISCLAIMERS

    heatmap = client.get("/api/v1/dashboard/heatmap").json()
    assert heatmap["type"] == "FeatureCollection"
    assert len(heatmap["features"]) == 1
    props = heatmap["features"][0]["properties"]
    assert props["awc_code"] == "AWC-ODISHA-202"
    assert props["severe_sam_count"] == 1
    assert props["severity_weight"] > 0

    referrals = client.get("/api/v1/dashboard/referrals").json()
    assert referrals["total"] == 2  # SEVERE_SAM + MAM flagged
    top_item = referrals["items"][0]
    assert top_item["overall_risk_tier"] == "SEVERE_SAM"
    assert top_item["clinical_safety_label"] == CLINICAL_SAFETY_DISCLAIMERS["or"]

    # Acknowledge top referral
    ack_resp = client.patch(f"/api/v1/dashboard/referrals/{top_item['screening_id']}/ack")
    assert ack_resp.status_code == 200
    assert ack_resp.json()["referral_acknowledged"] is True

    summary_after = client.get("/api/v1/dashboard/summary").json()
    assert summary_after["pending_referrals"] == 0
    assert summary_after["acknowledged_referrals"] == 1
