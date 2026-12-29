# Exoplantropy-v2 Documentation & Reference Literature

This directory holds reference research papers and technical architecture notes
for **Exoplantropy-v2**.

---

## System Architecture

```text
data/raw/*.csv (NASA Exoplanet Archive: Kepler, K2, TESS)
        │
        ▼  notebooks/04_data_unification.ipynb
data/processed/combined_exoplanets.csv  (19,073 rows, 10 features + 4 metadata cols)
        │
        ▼  scripts/common.py  (load_combined_dataset + DataFrameSimpleImputer)
        ├───────────────────────────────┐
        ▼                               ▼
scripts/train_*.py              services/exoplanet_service.py
(CLI training & evaluation)     (Inference, transit sim, retraining, Gemini tools)
        │                               │
        ▼                               ▼
models/*.joblib                 app.py + templates/*.html + static/
reports/{metrics,               (Flask web dashboard: /, /manual, /batch,
 confusion_matrices,             /search, /ai, /project, /about)
 feature_importance}/
```

### Key Modules

- **`scripts/common.py`** — Defines project paths (`DATA_PATH`, `MODELS_DIR`,
  `REPORTS_DIR`, `METRICS_DIR`, `CONFUSION_MATRICES_DIR`,
  `FEATURE_IMPORTANCE_DIR`), `STANDARD_FEATURES`, `Dataset`,
  `DataFrameSimpleImputer`, and dataset loaders.
- **`common.py` (root)** — Compatibility re-export (`from scripts.common import *`)
  so pickled pipelines referencing `common.DataFrameSimpleImputer` load cleanly
  when `app.py` runs from the repository root.
- **`services/exoplanet_service.py`** — Central business logic shared by Flask
  and CLI tools:
  - Model registry (`DATASET_CONFIG`) mapping all 7 production models in `models/`
    and metrics in `reports/metrics/`.
  - Inference (`run_predictions`) with feature alignment and numeric coercion.
  - Heuristic transit light-curve & orbital geometry generator
    (`generate_transit_simulation`).
  - Custom retraining pipeline (`train_custom_model`, `save_trained_model`).
  - Gemini AI function-calling loop (`configure_gemini`, `call_gemini`,
    `get_gemini_tools`) exposing 4 tools: `search_exoplanet_candidates`,
    `get_top_candidate_predictions`, `get_model_performance_metrics`, and
    `plot_pixelfile`.
- **`app.py`** — Flask application factory (`create_app()`) binding routes,
  template rendering, in-memory CSV download caching (`/download/<token>`), and
  team/institution metadata.

---

## Uploaded CSV Contracts

### Batch Inference (`/batch`)

Uploaded CSV files must contain all **10 required numeric feature columns**:

`orbital_period_days`, `transit_duration_hr`, `transit_depth_ppm`,
`planet_radius_rearth`, `equilibrium_temp_k`, `insolation_flux_earth`,
`stellar_teff_k`, `stellar_radius_rsun`, `stellar_logg_cgs`, `magnitude`

Optional identifier columns automatically preserved in results if present:
`unified_id`, `stellar_id`, `disposition`, `mission`.

### Additional Training Data (`prepare_additional_training_data`)

Requires the 10 feature columns above **plus** a `disposition` column whose
values (case-insensitive) are in `{CONFIRMED, FALSE_POSITIVE, CANDIDATE}`.

---

## Data & Modelling Caveats (Current Baseline)

1. **Label definition in CLI training vs. notebook experiments:**
   - `notebooks/05_model_experiments.ipynb` excludes `CANDIDATE` rows and trains
     strictly on `CONFIRMED` (`1`) vs. `FALSE_POSITIVE` (`0`).
   - `scripts/common.py` (`load_combined_dataset`) currently retains `CANDIDATE`
     rows and maps only `CONFIRMED` to `1` (so unvetted candidates are treated
     as `0` during CLI training).
2. **Cross-mission unit note (K2 transit depth):**
   - In NASA's raw K2 table (`data/schemas/k2_schema.txt`), `pl_trandep` is
     recorded in percent (`%`), whereas Kepler (`koi_depth`) and TESS
     (`pl_trandep`) are in parts per million (`ppm`). `04_data_unification.ipynb`
     currently maps K2 `pl_trandep` directly without a `× 10,000` conversion.
3. **Imputed variant (`cleaned_exoplanets.csv`):**
   - Iterative linear-regression imputation in `04_data_unification.ipynb` is
     unbounded and can introduce negative values in physical columns. The
     production pipeline in `scripts/common.py` uses `combined_exoplanets.csv`
     with median imputation (`DataFrameSimpleImputer`) instead.
4. **Shared cross-mission models:**
   - All three dataset keys (`tess`, `kepler`, `k2`) currently point to the same
     unified `combined_exoplanets.csv` dataset and the same 7 cross-mission
     pipelines in `models/`.

---

## Reference Research Papers

1. **[luz_2024_ensemble_ml_exoplanet_identification.pdf](luz_2024_ensemble_ml_exoplanet_identification.pdf)**
   - **Citation:** Luz, T. S. F., Braga, R. A. S., & Ribeiro, E. R. (2024).
     *Assessment of Ensemble-Based Machine Learning Algorithms for Exoplanet
     Identification.* Electronics, 13(19), 3950.
     https://doi.org/10.3390/electronics13193950
   - **Relevance:** Demonstrates the effectiveness of ensemble tree classifiers
     and cross-validated evaluation on NASA's Kepler Object of Interest (KOI)
     tabular catalogue, motivating Exoplantropy-v2's multi-ensemble portfolio.

2. **[malik_2022_exoplanet_detection_ml.pdf](malik_2022_exoplanet_detection_ml.pdf)**
   - **Citation:** Malik, A., Moster, B. P., & Obermeier, C. (2022). *Exoplanet
     detection using machine learning.* Monthly Notices of the Royal
     Astronomical Society (MNRAS), 513(4), 5505–5516.
     https://doi.org/10.1093/mnras/stab3692
   - **Relevance:** Evaluates gradient-boosted decision trees (LightGBM) across
     Kepler, K2, and TESS data as a fast, interpretable alternative to heavy
     deep-learning architectures for transit vetting.
