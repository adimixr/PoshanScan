# PoshanScan — System Architecture (`ARCHITECTURE.md`)

> **Companion to:** [PROJECT_SPEC.md](./PROJECT_SPEC.md)  
> **Architectural Style:** Offline-First Edge AI + Idempotent Delta-Sync + Spatial Public Health Triage

---

## 1. High-Level System Overview

PoshanScan operates across two connectivity domains:
1. **Edge Domain (Rural Anganwadi Centre — Zero Connectivity):** Budget Android app running quantized TFLite models, OpenCV/CIELAB calibration, WHO LMS Z-score engine, trilingual nutrition rule engine, offline TTS, and SQLite outbox.
2. **Cloud / District Domain (Intermittent Sync → PHC Decision Support):** FastAPI ingestion backend with PostGIS-ready spatial storage serving the Next.js + Leaflet District PHC Heatmap & High-Risk Referral Dashboard.

```mermaid
flowchart LR
    subgraph Edge["Edge Domain (Rural AWC — 100% Offline)"]
        Card["Printable ArUco + Color Card"] --> Cam["Android Camera Capture"]
        Cam --> Calib["CIELAB Illumination Normalization"]
        Calib --> TFLite["Quantized TFLite Pallor Model"]
        Anthro["Age, Sex, Weight, Height, MUAC, Edema"] --> WHO["WHO Z-Score & Risk Engine"]
        TFLite --> Fusion["Triage Fusion + Safety Guardrail"]
        WHO --> Fusion
        Fusion --> Diet["Trilingual Nutrition Rules (en / hi / or)"]
        Fusion --> TTS["Offline TTS Readout"]
        Fusion --> SQLite[("Local SQLite + Sync Outbox")]
    end

    subgraph Cloud["District / Cloud Domain (Intermittent Connectivity)"]
        SQLite -- "POST /api/v1/sync/batch (Idempotent Delta)" --> API["FastAPI Sync & Query API"]
        API --> DB[("SQLite Dev / PostgreSQL + PostGIS Prod")]
        DB --> PHC["Next.js + Tailwind + Leaflet PHC Dashboard"]
    end
```

---

## 2. Module Architectures

### 2.1 `/ml-pipeline` (Python)
Responsible for offline model generation, calibration artifact generation, and deterministic clinical rule validation.

- **ArUco + Color Calibration Card Generator (`src/calibration_card.py`):**
  - Generates print-ready 300 DPI PDF/PNG cards (`A5` / `A6` laminated card format) with 4 corner `cv2.aruco.DICT_4X4_50` fiducials (`ID 0..3`), an anatomical ROI cutout/alignment window, and 6–8 matte color reference patches (neutral white, 50% gray, dark gray, plus calibrated red/pink/skin-tone references) with known ground-truth CIELAB `(L*, a*, b*)` targets.
- **CIELAB Lighting Normalization Engine (`src/cielab_calibrator.py`):**
  1. Detect 4 ArUco markers; enforce minimum marker pixel size and homography reprojection error threshold.
  2. Warp perspective to canonical card coordinates and extract patch medians (trimmed mean to reject specular highlights).
  3. Fit illumination/color correction on the patches, then measure the result in **CIELAB**:
     - Fit a gain and a power per channel in linear RGB (`corrected = gain * observed ** power`). The gain undoes the light's color and brightness; the power undoes the camera's tone curve.
     - Not an affine fit in CIELAB: that matches the patches closely but shifts pale tissue towards red, which hides severe pallor.
     - Compute `calibration_quality_score` (`0.0–1.0`) from residual $\Delta E_{00}$ / $\Delta E_{76}$, blur variance (Laplacian), and clipped-pixel ratio. Reject captures below quality threshold (`< 0.60`).
- **Anemia Pallor Model & TFLite Export (`src/train_pallor.py`, `src/export_tflite.py`):**
  - Lightweight feature/CNN hybrid (e.g., MobileNetV3-Small / compact ROI color-histogram + CIELAB `a*` erythema index + scikit-learn/TensorFlow classifier) quantized to `INT8` / `FP16` `.tflite` (< 5 MB) for sub-250ms inference on budget ARM CPUs.
  - Outputs calibrated probability distribution mapped strictly to frozen `estimated_hb_tier`: `NORMAL`, `MILD`, `MODERATE`, `SEVERE`.
- **WHO Z-Score & Trilingual Nutrition Rules (`src/who_zscore.py`, `src/nutrition_rules.py`, `locales/*.json`):**
  - Implements exact WHO 2006 Child Growth Standards LMS formula:
    $$Z = \frac{(y / M)^L - 1}{L \cdot S}$$
    with WHO tail-adjustment correction for $|Z| > 3$ (`SD3pos`, `SD23pos`, `SD3neg`, `SD23neg`).
  - Deterministic risk fusion into frozen `overall_risk_tier`:
    - `SEVERE_SAM`: `WHZ < -3.0` OR `MUAC < 11.5 cm` OR `bilateral_pitting_edema == true`
    - `MAM`: (`-3.0 <= WHZ < -2.0` OR `11.5 <= MUAC < 12.5 cm`) AND no edema
    - `NORMAL`: Otherwise (flagging isolated `WAZ < -2.0` / `HAZ < -2.0` as secondary growth-faltering advisory)
  - Exports verified JSON locale bundles (`en.json`, `hi.json`, `or.json`) containing UI strings, clinical safety disclaimer, and tiered local diet recommendations.

---

### 2.2 `/mobile-app` (Flutter — Budget Android Target)
Clean, layered offline-first architecture designed for 2 GB RAM devices:

```text
mobile-app/
├── assets/
│   ├── models/              # Quantized .tflite pallor classifier + calibration config JSON
│   ├── who_lms/             # Compact WHO LMS JSON tables (0-60 months)
│   └── locales/             # en.json, hi.json, or.json (including safety guardrail & diet rules)
└── lib/
    ├── core/                # Constants, frozen enums, localization loader, TTS wrapper
    ├── data/
    │   ├── local_db/        # SQLite (sqflite) tables: children, screenings, sync_outbox
    │   └── sync/            # Connectivity listener + WorkManager/background batch uploader
    ├── domain/
    │   ├── services/        # CIELAB preprocessor, TFLite interpreter, WHO Z-score calculator
    │   └── rules/           # Risk fusion + trilingual diet & referral engine
    └── presentation/        # Guided ArUco camera overlay, anthropometry form, triage result card
```

#### Key Mobile Engineering Decisions
- **Memory Safety:** Resize/crop camera frames in native/isolate memory before CIELAB normalization; dispose `Image` buffers and reuse a single singleton `tflite_flutter` `Interpreter` (2 CPU threads, NNAPI fallback disabled if unstable on older MediaTek chipsets).
- **Idempotent Sync Outbox:** Every saved screening writes atomically to `screenings` and `sync_outbox` (`status = 'PENDING'`, `screening_id = UUIDv4`). Background sync batches up to 50 pending records to `POST /api/v1/sync/batch` and transitions `ACCEPTED` / `DUPLICATE_IGNORED` items to `'SYNCED'`, leaving `'REJECTED'` items flagged with diagnostic error details.
- **Clinical Safety UI:** Result screen pins the localized `First-Level Screening / Triage Risk (Not a Confirmatory Diagnosis)` banner above both anemia and malnutrition tiers and triggers optional offline `flutter_tts` audio readout in `preferred_language`.

---

### 2.3 `/backend` (Python FastAPI + PostGIS-Ready Schema)
Stateless REST API service supporting zero-setup SQLite for local dev and PostgreSQL + PostGIS for district/production deployment.

#### Database Schema (PostGIS-Ready)
Using SQLAlchemy 2.0 + GeoAlchemy2-compatible abstractions (storing `latitude`/`longitude` columns in SQLite and `GEOGRAPHY(Point, 4326)` alongside numeric coordinates in PostgreSQL):

- **`anganwadi_centres`**: `awc_code` (PK), `name`, `block_name`, `district_name`, `phc_code`, `latitude`, `longitude`, `location` (PostGIS Point, nullable in SQLite).
- **`screenings`**:
  - `screening_id` (`UUID`, PK — client-generated idempotency key)
  - `batch_id` (`UUID`, indexed)
  - `device_id` (`TEXT`), `awc_code` (`TEXT`, FK/indexed), `child_local_ref` (`TEXT`)
  - `age_months` (`INT`), `sex` (`CHAR(1)`), `weight_kg` (`FLOAT`), `height_cm` (`FLOAT`), `muac_cm` (`FLOAT`), `bilateral_pitting_edema` (`BOOL`)
  - `whz_score` (`FLOAT`), `waz_score` (`FLOAT`), `haz_score` (`FLOAT`)
  - `estimated_hb_tier` (`ENUM: NORMAL | MILD | MODERATE | SEVERE`)
  - `overall_risk_tier` (`ENUM: NORMAL | MAM | SEVERE_SAM`)
  - `preferred_language` (`ENUM: en | hi | or`)
  - `calibration_quality_score` (`FLOAT`), `referral_recommended` (`BOOL`), `clinical_disclaimer_ack` (`BOOL`)
  - `latitude` (`DOUBLE`), `longitude` (`DOUBLE`), `geom` (PostGIS Point)
  - `client_updated_at` (`TIMESTAMPTZ`), `server_received_at` (`TIMESTAMPTZ`)
- **`sync_batches`**: Audit log of batch submissions (`batch_id`, `device_id`, `accepted_count`, `duplicate_count`, `rejected_count`, `received_at`).

#### API Endpoints
- `GET /health` — Service & DB health check.
- `POST /api/v1/sync/batch` — Frozen idempotent delta-sync endpoint (see `PROJECT_SPEC.md` §4).
- `GET /api/v1/dashboard/summary` — Aggregate counts by `overall_risk_tier`, `estimated_hb_tier`, AWC, and time window.
- `GET /api/v1/dashboard/heatmap` — GeoJSON `FeatureCollection` weighted by `SEVERE_SAM` / `SEVERE` anemia density for Leaflet heatmap rendering.
- `GET /api/v1/dashboard/referrals` — Prioritized high-risk referral queue (`SEVERE_SAM`, `SEVERE` anemia, `MODERATE` anemia + `MAM`) with filter by block/PHC/AWC and referral acknowledgment status.

---

### 2.4 `/phc-dashboard` (Next.js + Tailwind CSS + Leaflet)
Medical Officer / District PHC web console for spatial surveillance and referral triage.

- **Spatial Heatmap (Leaflet):** Dynamic client-only (`ssr: false`) Leaflet map rendering AWC clusters, intensity heatmap (`leaflet.heat` or circle-density layer), and drill-down popups showing SAM/MAM and Severe/Moderate Anemia prevalence.
- **High-Risk Referral Alert Queue:** Real-time filterable table prioritizing `SEVERE_SAM` and `SEVERE` anemia cases with AWC contact/location metadata, calibration quality badge, and mandatory clinical safety disclaimer banner (`First-Level Screening / Triage Risk (Not a Confirmatory Diagnosis)`).
- **Trilingual Support:** Shares locale schema conventions (`en`, `hi`, `or`) so PHC staff can view patient/AWW preferred language context and export bilingual/trilingual referral slips.

---

## 3. Data Flow: End-to-End Screening & Sync Sequence

```mermaid
sequenceDiagram
    actor AWW as Anganwadi Worker
    participant App as Mobile App (Offline)
    participant Local as SQLite Outbox
    participant API as FastAPI Backend
    participant PHC as PHC Dashboard

    AWW->>App: Select language (en / hi / or) & enter child anthropometry
    AWW->>App: Capture photo with ArUco + Color Card
    App->>App: Detect 4 ArUco markers + CIELAB white/color normalization
    alt Calibration Quality < 0.60
        App-->>AWW: Reject & prompt retake (glare / blur / missing marker)
    else Calibration Quality >= 0.60
        App->>App: Run TFLite pallor model + WHO Z-score & risk fusion
        App->>Local: Save screening + enqueue PENDING in sync_outbox
        App-->>AWW: Show Risk Tier + Safety Disclaimer + Diet Plan + Offline TTS
    end
    Note over App,API: Later, when intermittent connectivity is detected
    App->>API: POST /api/v1/sync/batch (up to 50 records)
    API->>API: Check screening_id idempotency & validate frozen enums
    API-->>App: 200 OK (ACCEPTED / DUPLICATE_IGNORED / REJECTED)
    App->>Local: Mark ACCEPTED & DUPLICATE_IGNORED as SYNCED
    PHC->>API: Poll /api/v1/dashboard/heatmap & /referrals
    API-->>PHC: High-risk alerts + PostGIS spatial GeoJSON
```

---

## 4. Phase Gate & Verification Strategy

1. **Phase 1 — `/ml-pipeline`:** Printable ArUco card PDF/PNG, CIELAB color-constancy unit tests (synthetic illuminant shifts), WHO LMS test vectors verified against WHO reference tables, TFLite export + inference smoke test, and validated `en`/`hi`/`or` locale bundles.
2. **Phase 2 — `/backend`:** FastAPI app with Alembic/SQLAlchemy PostGIS-ready schema, strict Pydantic validation of frozen `POST /api/v1/sync/batch` contract, idempotency test suite, and dashboard GeoJSON/referral endpoints.
3. **Phase 3 — `/mobile-app`:** Flutter offline-first screening flow, native/FFI or Dart CIELAB card calibration + TFLite inference, SQLite + sync outbox, trilingual UI + offline TTS, tested against frozen backend contract.
4. **Phase 4 — `/phc-dashboard`:** Next.js + Tailwind + Leaflet heatmap + high-risk referral alert queue integrated with `/backend` API.
5. **Phase 5 — End-to-End Verification:** Contract integration tests, airplane-mode mobile verification, clinical guardrail audit across all 3 languages, and documentation/runbook finalization.
