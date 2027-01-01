"""PostGIS-ready SQLAlchemy models for Anganwadi centres, screenings, and sync batches."""

from __future__ import annotations

from datetime import datetime, timezone

from geoalchemy2 import Geography
from sqlalchemy import Boolean, DateTime, Float, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy.types import TypeDecorator

from app.db import Base


class PostGISPointCompat(TypeDecorator):
    """Uses PostGIS GEOGRAPHY(POINT, 4326) on PostgreSQL and WKT text on SQLite."""

    impl = Text
    cache_ok = True

    def load_dialect_impl(self, dialect):
        if dialect.name == "postgresql":
            return dialect.type_descriptor(
                Geography(geometry_type="POINT", srid=4326, spatial_index=True)
            )
        return dialect.type_descriptor(Text())

    def process_bind_param(self, value, dialect):
        if value is None:
            return None
        if dialect.name == "postgresql":
            return value
        return str(value)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class AnganwadiCentre(Base):
    """Anganwadi Centre spatial registry."""

    __tablename__ = "anganwadi_centres"

    awc_code: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    block_name: Mapped[str] = mapped_column(String(120), nullable=False, default="Unknown")
    district_name: Mapped[str] = mapped_column(String(120), nullable=False, default="Unknown")
    phc_code: Mapped[str] = mapped_column(String(64), nullable=False, default="PHC-DEFAULT", index=True)
    latitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    longitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    geom: Mapped[str | None] = mapped_column(PostGISPointCompat(), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)


class ScreeningRecord(Base):
    """Idempotent child malnutrition & anemia triage screening record."""

    __tablename__ = "screenings"

    screening_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    batch_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    device_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    awc_code: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    child_local_ref: Mapped[str] = mapped_column(String(128), nullable=False, index=True)

    age_months: Mapped[int] = mapped_column(Integer, nullable=False)
    sex: Mapped[str] = mapped_column(String(1), nullable=False)
    weight_kg: Mapped[float] = mapped_column(Float, nullable=False)
    height_cm: Mapped[float] = mapped_column(Float, nullable=False)
    muac_cm: Mapped[float | None] = mapped_column(Float, nullable=True)
    bilateral_pitting_edema: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    whz_score: Mapped[float] = mapped_column(Float, nullable=False)
    waz_score: Mapped[float] = mapped_column(Float, nullable=False)
    haz_score: Mapped[float] = mapped_column(Float, nullable=False)

    # Frozen contract enums (PROJECT_SPEC.md Section 4.1)
    estimated_hb_tier: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    overall_risk_tier: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    preferred_language: Mapped[str] = mapped_column(String(8), nullable=False)

    calibration_quality_score: Mapped[float] = mapped_column(Float, nullable=False)
    latitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    longitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    geom: Mapped[str | None] = mapped_column(PostGISPointCompat(), nullable=True)

    referral_recommended: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, index=True)
    referral_acknowledged: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, index=True)
    referral_acknowledged_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    clinical_disclaimer_ack: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)

    client_updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    server_received_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False, index=True
    )


class SyncBatchLog(Base):
    """Audit log of delta-sync batches received from mobile devices."""

    __tablename__ = "sync_batches"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    batch_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    device_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    awc_code: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    submitted_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    server_received_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    accepted_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    duplicate_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    rejected_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
