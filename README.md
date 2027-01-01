# PoshanScan

An offline-first screening aid for child anemia risk and malnutrition, designed for health workers with budget phones and no signal.

A phone photo taken under a yellow bulb makes healthy skin look different from the same skin in daylight. PoshanScan puts a printed colour card in the photo, uses it to undo the lighting, and only then lets a small model judge how pale the tissue is. Growth measurements are scored alongside it with fixed rules.

> **Research prototype. Do not use it to screen children.** The model has only seen synthetic data, and nothing here has been clinically tested. See [Known problems](#known-problems). By design, a result is a first-level screening risk, never a diagnosis.

<img src="ml-pipeline/assets/calibration_card.png" width="480" alt="The calibration card: four square markers in the corners, colour patches along the top and bottom, and a window in the middle for the photographed tissue">

## What exists today

| Part | State |
| :-- | :-- |
| Colour card and lighting correction | Working, tested on synthetic images |
| Anemia risk model (TensorFlow Lite, 6 KB) | Works on synthetic images; not trained or tested on real photos |
| Growth scores and malnutrition rules | Working, tested against WHO's published 2006 tables |
| Advice text in English, Hindi and Odia | Written; needs review by native speakers and a nutritionist |
| Sync API (FastAPI) | Working with SQLite; PostgreSQL with PostGIS is planned for and untested |
| Android app (Flutter) | Not started; only its data files are in place |
| Health centre dashboard (Next.js) | Not started; the API endpoints for it exist |

## How it works

1. **Find the card.** Four ArUco markers locate the card and straighten the perspective. If any marker is missing, the photo is rejected.
2. **Correct the colour.** The card's patches have known colours. For red, green and blue separately, a gain undoes the colour of the light and a power curve undoes the camera's processing. The same correction is applied to the tissue in the window, which is then measured in CIELAB.
3. **Check the photo.** Blur, glare and leftover colour error make up a quality score. Photos below 0.60, or with too much colour error left, are rejected.
4. **Estimate pallor.** Twelve colour features go through a small dense network, which gives one of four risk tiers: normal, mild, moderate or severe.
5. **Score growth.** Age, sex, weight and height become z-scores with the WHO LMS method and WHO's 2006 tables: length lying down under 24 months, standing height from then on. Arm circumference and swelling of both feet feed the same rules. Moderate and severe malnutrition both lead to a referral.
6. **Sync later.** Each record gets its ID on the device. The API ignores records it already has and rejects bad ones individually, so a phone can safely send the same batch again.

Lighting correction on synthetic card images, as average colour error of the tissue in the window (ΔE, lower is better):

| Simulated light | Before | After |
| :-- | --: | --: |
| Warm tungsten bulb | 26.1 | 0.3 |
| Cool shade | 25.5 | 0.2 |

These two lights suit the method well, so the numbers flatter it. The tests also use random lights with colour mixing and camera tone curves, where redness (`a*`) is off by 0.5 to 0.9 on average. Real cameras, paper and printers have not been measured.

## Known problems

- **The model has never seen a real photo.** The colour ranges for each tier are assumptions, and both the training and test data are made from them. It gets 96% on that test data, and 60 of 60 synthetic card images right in daylight, tungsten light and cool shade, from smooth to very grainy. That shows the software works. It says nothing about real children.
- **Lighting correction has limits.** Some lamps and cameras mix colours in ways the card cannot fully reveal. If the card's patches are still far off after correction, the photo is rejected, but that limit was set on simulations and needs real photos.
- **Some heights cannot be scored.** WHO's tables cover 45 to 110 cm under 24 months and 65 to 120 cm from 24 months. Outside that, the code raises an error instead of guessing.
- **The API has no login.** Records include a child reference, health data and location. Do not put it on a network with real data.

## Run it

You need Python 3.11 or 3.12. The commands are for PowerShell; on Linux or macOS, use `.venv/bin/python`.

**Model and calibration**

```powershell
cd ml-pipeline
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest
```

To rebuild the card, the model, the growth table and the language files, run `.venv\Scripts\python src\build_assets.py`. It overwrites the current ones, including the copies in `mobile-app/assets`. The growth table itself comes from WHO's `anthro` package through [`scripts/build_who_lms.py`](ml-pipeline/scripts/build_who_lms.py).

**API**

```powershell
cd backend
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest
.venv\Scripts\python -m app.seed_demo                      # optional: six invented records
.venv\Scripts\python -m uvicorn app.main:app --port 8000   # docs at http://localhost:8000/docs
```

| Endpoint | Purpose |
| :-- | :-- |
| `POST /api/v1/sync/batch` | Send up to 200 screenings |
| `GET /api/v1/dashboard/summary` | Counts by risk tier |
| `GET /api/v1/dashboard/heatmap` | Screenings as GeoJSON |
| `GET /api/v1/dashboard/referrals` | Referrals, most urgent first |
| `PATCH /api/v1/dashboard/referrals/{screening_id}/ack` | Mark a referral as seen |

## Where things are

| Path | Contents |
| :-- | :-- |
| [`ml-pipeline/`](ml-pipeline/) | Card, colour correction, model, growth scores, advice text |
| [`backend/`](backend/) | Sync and dashboard API |
| [`mobile-app/assets/`](mobile-app/assets/) | Model, tables and languages, ready for the app |
| [`docs/`](docs/) | The card as a printable PDF |
| [`ARCHITECTURE.md`](ARCHITECTURE.md), [`PROJECT_SPEC.md`](PROJECT_SPEC.md) | The full design, including parts that are not built yet |

## What comes next

1. Collect real photos with lab-measured hemoglobin, under ethics approval. Nothing about accuracy can be claimed before this.
2. Build the Android app, then the dashboard.

## License

The code is under the [MIT License](LICENSE). **WHO's growth data is under [GPL-3.0](LICENSES/GPL-3.0-only.txt) instead.** That covers these three files, which hold the same table:

- `ml-pipeline/src/who_lms_2006.json`
- `ml-pipeline/assets/who_lms.json`
- `mobile-app/assets/who_lms/who_lms.json`

The data is © World Health Organization, from its [`anthro`](https://github.com/WorldHealthOrganization/anthro) package. It was converted to JSON and reduced to monthly and 0.5 cm steps by [`build_who_lms.py`](ml-pipeline/scripts/build_who_lms.py). If you distribute something that includes these files, such as the app, check what GPL-3.0 asks of you.

The tests quote a few measurements from WHO's [published tables](https://www.who.int/tools/child-growth-standards/standards) to check the results against. WHO has not reviewed or endorsed this project.
