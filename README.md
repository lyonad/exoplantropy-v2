# Exoplantropy-v2

Reproducible transit-photometry astrophysics pipelines, calibrated cross-mission
machine-learning models, and an interactive Flask web platform for vetting and
prioritizing exoplanet candidates from NASA's **Kepler (KOI)**, **K2**, and
**TESS (TOI)** archives.

Developed by **Team Syntropy** (Universitas Negeri Semarang & Universitas Bina
Nusantara) with mentorship from **BRIN** (National Research and Innovation
Agency).

---

## Key Capabilities

- **Auditable Cross-Mission Data Harmonization (`scripts/prepare_data.py`):**
  Unifies **19,073** NASA Exoplanet Archive records (**9,564** Kepler + **7,703**
  TESS + **1,806** coalesced K2) with K2 `% -> ppm` transit depth alignment
  ($\times 10{,}000$), physical-bounds sanitization, sky cross-matching
  ($<10^{\prime\prime}$ connecting **259** cross-mission star systems / **636**
  linked rows), and machine-readable provenance (`data/processed/data_provenance.json`).
- **Embedded Transit Physics Engineering (`scripts/physics.py`):**
  Transforms the 10 standardized input observables into **25** features inside
  every scikit-learn `Pipeline` (including $R_p / R_\star$, transit depth
  consistency $\log_{10}(\delta_{\text{obs}} / \delta_{\text{geom}})$,
  Keplerian semi-major axis $a / R_\star$, duration-to-Keplerian-limit ratio
  $T_{\text{obs}} / T_{\text{max}}$, stellar density $\rho_\star$, and
  radiative equilibrium consistency) with **zero train–serve skew**.
- **Leak-Free Multi-Model Portfolio + Consensus Ensemble:**
  Seven classifiers (**CatBoost**, **XGBoost**, **LightGBM**, **Gradient
  Boosting**, **Random Forest**, **MLP**, **Logistic Regression**) plus a
  validated **3-GBDT Consensus Ensemble** (`ROC-AUC 0.9667`, `PR-AUC 0.9423`,
  `F1 0.8932`, `ECE 0.0114`), trained strictly on vetted labels (`CONFIRMED` vs
  `FALSE_POSITIVE`) with host-star-grouped `StratifiedGroupKFold` and audited
  via **Leave-One-Mission-Out (LOMO)** cross-mission generalization.
- **Interactive Scientific Observatory Web App (`app.py` + Offline Local CSS):**
  - **Observatory Design System:** Deep nocturnal midnight-blue craft (`#060c1a`)
    with **`Syne` + `Inter`** typography (Syne for display headlines & wordmark,
    Inter for body/UI prose, zero serif, zero `<12px` text, tabular figures), local compiled
    `static/css/tailwind.min.css` (100% offline-capable, zero runtime CDN),
    astronomical coordinate reticles, hairline section rulers, viewfinder
    corner brackets, and full responsiveness across `100%`, `125%`, `150%`,
    tablet, and mobile viewports.
  - **Landing Observatory (`/`):** Full-viewport hero with direct NASA target
    query console, live **Tufte proportional mission spectrum bar**, interactive
    **Semi-3D Transit Specimen** with synced phase-folded light curve, and a
    lightweight click-to-load (`youtube-nocookie.com`) **ExoPlanTropy v1
    Archival Film** showcase.
  - **Manual Lab (`/manual`):** Authentic NASA presets (*Kepler-22 b*, *TOI-700 d*,
    *K2-18 b*, *Eclipsing Binary FP*), interactive **Semi-3D Orbital Transit
    Observatory + Synchronized Synthetic Light Curve** (quadratic limb
    darkening, animated photospheric granulation, true orbital occlusion,
    contact markers `T1–T4`, camera tilt/parallax, `1:1` vs clear scale,
    synthetic noise), operating-mode thresholds (*Discovery / Balanced /
    Follow-up / Standard*), OOD & physical plausibility alerts, `NaN`-preserving
    deep-links from `/search`, and **local SHAP explanations**.
  - **Batch Analysis & Triage (`/batch`):** Mission-filtered catalogues,
    one-click **8,096 unvetted `CANDIDATE` prioritization** (also honored on
    uploaded CSVs), tolerant CSV uploads (accepts standard 10-feature and raw
    NASA Kepler/K2/TESS schemas with duplicate-header handling and explicit
    `depth_unit_mode`), interactive filtering, consensus/spread/OOD badges, and
    CSV-injection-safe export.
  - **Cross-Mission Search (`/search`):** Cached, namespace-aware (`KOI`/`TOI`/
    `KIC`/`TIC`/`EPIC`) and typo-tolerant search across all **19,073** NASA
    targets with embedded Semi-3D transit simulation, catalog percentile bars,
    cross-mission sibling links, and local SHAP attribution.
  - **Model Card & Retraining Lab (`/project`):** Live grouped-CV & LOMO
    leaderboards, interactive 7-model feature importance tabs, confusion matrix
    switcher, calibration/PR/LOMO charts, and a hardened leak-free custom
    retraining sandbox (locked by default unless
    `EXOPLANTROPY_ALLOW_WEB_RETRAIN=1`, CSRF-protected, saved to `models/custom/`).
- **Zero-Backend Static Deployment (`scripts/build_static.py` + `vercel.json`):**
  Exports the full site plus pre-computed 7-model predictions, OOD audits,
  and exact **CatBoost TreeSHAP** attributions for all **19,073** NASA objects,
  4 presets, and 8 batch leaderboards into `dist/` (`~8.6 MB`) for instant
  static hosting on Vercel while preserving the Flask backend intact.

---

## Quick Start

### Prerequisites

- Python 3.10+ (verified on Python 3.13)
- [Git LFS](https://git-lfs.com/) (for downloading `models/*.joblib` when cloning)

### Installation

```powershell
python -m venv .venv
. .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Optional Flask environment override: copy `.env.example` to `.env` to set
`FLASK_SECRET_KEY`. Never commit `.env`.

### Reproducing the Full Scientific Pipeline

```powershell
# 1. Rebuild harmonized catalog & provenance from data/raw/*.csv
python scripts/prepare_data.py

# 2. Retrain all 7 models, Consensus Ensemble, registry.json & evaluation charts
python scripts/train_all.py

# 3. Run the automated verification suite (36 tests: physics, anti-leakage, security, web)
python -m pytest -v

# 4. Launch the Flask web application (FLASK_DEBUG defaults safely to 0)
python app.py
```

The web server starts at `http://127.0.0.1:5000`.

### Static Deployment to Vercel (Zero Backend)

To deploy ExoPlanTropy v2 as a fast, zero-backend static site on Vercel (with all 19,073 NASA catalog predictions, CatBoost TreeSHAP attributions, 4 presets, 8 batch leaderboards, and live client-side Semi-3D physics pre-bundled, while new custom ML inputs, CSV uploads, and retraining display calm static-mode notices):

```powershell
# Rebuild the static bundle in dist/ from the trained models & templates
python scripts/build_static.py
```

`vercel.json`, `.vercelignore`, and `dist/vercel.json` are pre-configured for zero-backend static hosting (`"framework": null`, `"cleanUrls": true`) so Vercel serves `dist/` directly without invoking its Python/Flask Serverless Function builder (`requirements.txt` exceeds the 500 MB AWS Lambda size limit).

In **Vercel Project → Settings**:
1. **Build and Deployment → Framework Preset**: select **`Other`** (if Vercel previously auto-detected `Flask`).
2. **General → Root Directory**: set to **`dist`** (recommended — guarantees Vercel never scans root `app.py` or `requirements.txt` and deploys the `~8.6 MB` static bundle directly in seconds).
3. Push the repository (including `dist/`) to GitHub and **Redeploy**, or run `vercel --prod` from the project root.

---

## Web Routes

| Route | Method | Description |
|---|---|---|
| `/` | `GET` | Full-viewport observatory landing page, direct NASA ID query bar, Tufte mission spectrum, live Semi-3D specimen & v1 archival film |
| `/manual` | `GET`, `POST` | Manual 10-feature scoring, NASA presets, interactive Semi-3D orbit + limb-darkened light curve, OOD/physics checks & local SHAP |
| `/api/simulate` | `POST` | JSON endpoint returning live physical transit curve & plausibility checks |
| `/batch` | `GET`, `POST` | Multi-model consensus batch ranking (bundled missions, `CANDIDATE`-only triage, or tolerant CSV upload) |
| `/download/<token>` | `GET` | Formula-injection-safe CSV export from bounded TTL cache |
| `/search` | `GET`, `POST` | Namespace-aware, typo-tolerant candidate search with embedded Semi-3D simulation, feature percentiles, cross-mission links & SHAP |
| `/project` | `GET`, `POST` | Model card, grouped-CV/LOMO benchmarks, 7-model feature importance & confusion matrix explorer, and opt-in custom retraining sandbox |
| `/about` | `GET` | Team Syntropy profiles, BRIN mentorship, v1 archival film, documentary sessions & NASA acknowledgements |

---

## Evaluation Summary (Grouped Hold-out & LOMO)

Evaluated on strictly vetted labels (`10,977` targets: `4,593 CONFIRMED` vs
`6,384 FALSE_POSITIVE`; `8,096` unvetted `CANDIDATE` rows excluded from
training and reserved for triage) using **host-star-grouped `StratifiedGroupKFold`**
(zero shared `star_group_id` between train and test):

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier ↓ | ECE ↓ | LOMO Mean AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Consensus Ensemble (Cat+XGB+LGBM)** | **0.9111** | 0.8730 | **0.9143** | **0.8932** | **0.9667** | **0.9423** | **0.0671** | **0.0114** | — |
| CatBoost | 0.9106 | 0.8755 | 0.9109 | 0.8928 | 0.9656 | 0.9376 | 0.0672 | 0.0162 | 0.8724 |
| LightGBM | 0.9106 | 0.8794 | 0.9053 | 0.8921 | 0.9660 | 0.9422 | 0.0680 | 0.0131 | 0.8813 |
| XGBoost | 0.9060 | 0.8728 | 0.9019 | 0.8874 | 0.9655 | 0.9408 | 0.0687 | 0.0177 | **0.8846** |
| Gradient Boosting | 0.9005 | 0.8692 | 0.8929 | 0.8808 | 0.9614 | 0.9317 | 0.0723 | 0.0175 | 0.8662 |
| Random Forest | 0.8973 | 0.8630 | 0.8906 | 0.8765 | 0.9588 | 0.9240 | 0.0753 | 0.0332 | 0.8751 |
| MLP | 0.8937 | 0.8589 | 0.8850 | 0.8720 | 0.9548 | 0.9122 | 0.0793 | 0.0192 | 0.7755 |
| Logistic Regression | 0.8318 | 0.7859 | 0.8320 | 0.8084 | 0.9077 | 0.8328 | 0.1190 | 0.0335 | 0.7616 |

See [docs/MODEL_CARD.md](docs/MODEL_CARD.md) for full per-mission scores,
before-vs-after comparisons, ablation results (including rejected experiments),
operating thresholds, and scientific limitations.

---

## Repository Layout

```text
Exoplantropy-v2/
├── app.py                         # Flask application factory & web routes (auto-reload + cache-busting)
├── vercel.json                    # Zero-backend Vercel static hosting config (outputDirectory: dist)
├── dist/                          # Generated static site bundle for Vercel (HTML, assets & precomputed JSON)
├── data/
│   ├── raw/                       # Raw NASA catalogues (kepler_koi.csv, k2_candidates.csv, tess_toi.csv)
│   ├── processed/                 # combined_exoplanets.csv, data_provenance.json, cleaned_exoplanets.csv
│   └── schemas/                   # Column dictionaries for raw and unified catalogs
├── docs/
│   ├── README.md                  # Technical architecture, physics equations, CSV contracts & static build
│   ├── MODEL_CARD.md              # Full scientific model card, ablations, deployment modes & limitations
│   ├── luz_2024_ensemble_ml_exoplanet_identification.pdf
│   └── malik_2022_exoplanet_detection_ml.pdf
├── models/                        # Compressed pipelines (*.joblib via Git LFS) & registry.json
├── notebooks/                     # Historical EDA, unification & experiment notebooks (01..05)
├── reports/
│   ├── metrics/                   # Per-model & consensus ensemble metrics JSON
│   ├── confusion_matrices/        # Hold-out confusion matrix heatmaps (PNG)
│   ├── feature_importance/        # Feature importance / coefficient tables (CSV)
│   └── evaluation/                # benchmark_summary.json & diagnostic plots (PR, calibration, LOMO)
├── scripts/
│   ├── physics.py                 # Transit physics transformer, light-curve synthesis & plausibility
│   ├── prepare_data.py            # Reproducible harmonization & provenance builder
│   ├── common.py                  # Shared paths, dataset loaders, aliases & OOD detector
│   ├── training_core.py           # Leak-free grouped-CV, LOMO & visual evaluation core
│   ├── train_all.py               # Orchestrator for all 7 models + Consensus Ensemble + registry
│   ├── train_*.py                 # Individual CLI trainers (7 models)
│   └── build_static.py            # Deterministic zero-backend Vercel exporter (dist/ + precomputed JSON)
├── services/
│   ├── exoplanet_service.py       # Cached inference, consensus, simulation & retraining facade
│   ├── catalog_service.py         # Tolerant CSV mapping, namespace-aware search & percentiles
│   ├── explain_service.py         # Local TreeSHAP / linear / perturbation explanations
│   └── security_utils.py          # CSV injection escaping, upload limits & TTL cache
├── static/
│   ├── css/                       # Local compiled tailwind.min.css + observatory styles.css
│   ├── js/                        # transit_physics/scene/instrument, home_specimen, page & static_runtime
│   └── img/                       # Observatory logo, LinkedIn SVG, BRIN/NASA partners & team portraits
├── templates/                     # Unified Jinja2 views extending base.html + _instrument.html macros
├── tests/                         # Automated 36-test pytest suite (physics, ML parity, security, Flask)
└── requirements.txt               # Reproducible Python dependencies
```

---

## Acknowledgements & License

Created by **Team Syntropy** (Universitas Negeri Semarang & Universitas Bina
Nusantara) with mentorship from **BRIN** and open archives from **NASA's
Exoplanet Archive**. Released under the [MIT License](LICENSE).
