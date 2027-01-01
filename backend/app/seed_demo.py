"""Seed realistic rural Odisha Anganwadi Centres and screening data for local PHC demos."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

from app.db import SessionLocal, init_db
from app.models.screening import AnganwadiCentre
from app.schemas.sync import BatchSyncRequest
from app.services.sync_service import process_sync_batch


def seed_demo_data() -> None:
    init_db()
    db = SessionLocal()
    try:
        centres = [
            ("AWC-KRD-001", "Khordha Sadar AWC-1", "Khordha", "Khordha", "PHC-KRD-01", 20.1860, 85.6220),
            ("AWC-KRD-002", "Jatni Rural AWC-4", "Jatni", "Khordha", "PHC-KRD-01", 20.1592, 85.7069),
            ("AWC-KRD-003", "Begunia Tribal AWC-2", "Begunia", "Khordha", "PHC-BGN-02", 20.2054, 85.4481),
            ("AWC-KRD-004", "Balipatna River AWC-3", "Balipatna", "Khordha", "PHC-BLP-01", 20.2145, 85.9480),
        ]
        for code, name, block, dist, phc, lat, lon in centres:
            if db.get(AnganwadiCentre, code) is None:
                db.add(
                    AnganwadiCentre(
                        awc_code=code,
                        name=name,
                        block_name=block,
                        district_name=dist,
                        phc_code=phc,
                        latitude=lat,
                        longitude=lon,
                        geom=f"SRID=4326;POINT({lon:.6f} {lat:.6f})",
                    )
                )
        db.commit()

        now = datetime.now(timezone.utc)
        sample_batches = [
            (
                "AWC-KRD-003",
                20.2054,
                85.4481,
                [
                    ("CH-BGN-101", 19, "F", 7.1, 76.0, 11.1, True, -3.45, -3.12, -2.10, "SEVERE", "SEVERE_SAM", "or", True),
                    ("CH-BGN-102", 28, "M", 9.6, 86.0, 12.0, False, -2.35, -2.20, -1.80, "MODERATE", "MAM", "or", True),
                    ("CH-BGN-103", 15, "F", 9.4, 77.0, 13.8, False, -0.20, -0.45, -0.30, "NORMAL", "NORMAL", "or", False),
                ],
            ),
            (
                "AWC-KRD-001",
                20.1860,
                85.6220,
                [
                    ("CH-KRD-201", 32, "M", 10.1, 89.0, 11.3, False, -3.18, -2.85, -1.50, "MODERATE", "SEVERE_SAM", "hi", True),
                    ("CH-KRD-202", 22, "F", 10.2, 83.0, 12.3, False, -1.65, -1.40, -0.90, "MILD", "MAM", "en", True),
                ],
            ),
            (
                "AWC-KRD-004",
                20.2145,
                85.9480,
                [
                    ("CH-BLP-301", 11, "F", 6.2, 69.0, 11.8, False, -2.75, -2.60, -1.40, "SEVERE", "MAM", "or", True),
                ],
            ),
        ]

        for awc_code, lat, lon, children in sample_batches:
            records = []
            for idx, c in enumerate(children):
                ref, age, sex, wt, ht, muac, edema, whz, waz, haz, hb, risk, lang, referral = c
                records.append(
                    {
                        "screening_id": str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{awc_code}-{ref}")),
                        "client_updated_at": (now - timedelta(hours=idx + 1)).isoformat(),
                        "child_local_ref": ref,
                        "age_months": age,
                        "sex": sex,
                        "weight_kg": wt,
                        "height_cm": ht,
                        "muac_cm": muac,
                        "bilateral_pitting_edema": edema,
                        "whz_score": whz,
                        "waz_score": waz,
                        "haz_score": haz,
                        "estimated_hb_tier": hb,
                        "overall_risk_tier": risk,
                        "preferred_language": lang,
                        "calibration_quality_score": 0.92,
                        "latitude": lat,
                        "longitude": lon,
                        "referral_recommended": referral,
                        "clinical_disclaimer_ack": True,
                    }
                )
            req = BatchSyncRequest(
                batch_id=uuid.uuid4(),
                device_id=f"DEV-{awc_code}",
                awc_code=awc_code,
                submitted_at=now,
                records=records,
            )
            process_sync_batch(db, req)
        print("Seeded PoshanScan demo AWC & screening records.")
    finally:
        db.close()


if __name__ == "__main__":
    seed_demo_data()
