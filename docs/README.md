# Exoplantropy-v2 — Technical Architecture, Transit Physics & Data Contracts

This document details the engineering architecture, astrophysical feature
definitions, harmonization guarantees, CSV contracts, and reference literature
behind **Exoplantropy-v2**. For full model benchmarks, ablation evidence, and
scientific caveats, see [MODEL_CARD.md](MODEL_CARD.md).

---

## System Architecture

```text
data/raw/{kepler_koi,k2_candidates,tess_toi}.csv   (NASA Exoplanet Archive, 2 Oct 2025)
        │
        ▼  scripts/prepare_data.py  (K2 coalescing, %->ppm unit fix, sky <10" star grouping)
data/processed/combined_exoplanets.csv  (19,073 rows: 10 features + 9 metadata cols)
data/processed/data_provenance.json     (SHA-256 hashes, anomaly & cross-match audit)
        │
        ▼  scripts/common.py + scripts/physics.py (TransitPhysicsTransformer, OODDetector)
        ├──────────────────────────────────────────────┐
        ▼                                              ▼
scripts/training_core.py + train_*.py          services/
  - StratifiedGroupKFold (star_group_id)         - exoplanet_service.py (registry, cache, inference)
  - Leave-One-Mission-Out (LOMO) audit           - catalog_service.py   (tolerant CSV, namespace search)
  - Operating thresholds & visual reports        - explain_service.py   (TreeSHAP / local attributions)
        │                                        - security_utils.py    (CSV-injection, TTL cache)
        ▼                                              │
models/{*.joblib, registry.json}                       ▼
reports/{metrics, confusion_matrices,          app.py + templates/{base,_instrument,*.html}
 feature_importance, evaluation}/              static/{css/tailwind.min.css, css/styles.css, js/*.js}
        │                                      (Live Flask app: /, /manual, /api/simulate,
        │                                       /batch, /download, /search, /project, /about)
        ▼  scripts/build_static.py  (optional zero-backend static export)
dist/ + vercel.json
  - Rendered static HTML (cleanUrls) + copied static/ & reports/{eval,cm}/
  - static/data/{presets_static, batch_static, catalog_static}.json (all 19,073 objects + TreeSHAP)
  - static/js/static_runtime.js (client-side search, batch triage, CSV export & static-mode notices)
```

---

## Data Harmonization & Provenance Guarantees (`scripts/prepare_data.py`)

1. **K2 Multi-Release Coalescing:**
   Raw `k2_candidates.csv` contains 4,004 rows across multiple literature releases
   for 1,806 unique objects (`pl_name`). Sorting by `(default_flag DESC,
   releasedate DESC)` and coalescing non-null measurements recovers hundreds of
   peer-reviewed values (`+382` transit depths, `+297` transit durations, `+235`
   stellar $\log g$, `+214` stellar $T_{\text{eff}}$, `+180` insolation fluxes)
   with **0** disposition conflicts.
2. **Cross-Mission Transit Depth Unit Alignment:**
   Raw K2 `pl_trandep` is published in **percent (`%`)**, whereas Kepler
   `koi_depth` and TESS `pl_trandep` are in **parts per million (`ppm`)**.
   Multiplying K2 `pl_trandep` by `10,000` aligns all three missions' median
   observed-to-geometric depth ratio $\delta_{\text{obs}} / (R_p/R_\star)^2$:
   - **K2:** `1.0716` *(previously `0.00011`)*
   - **Kepler:** `1.1070`
   - **TESS:** `1.1240`
3. **Physical Sanitization:**
   Strictly non-physical measurements (non-positive periods/durations/depths/fluxes
   or transit depths $> 10^6\text{ ppm} = 100\%$) are coerced to `NaN` rather than
   silently distorted or dropped, and logged in `data_provenance.json`.
4. **Host-Star Grouping & Cross-Mission Linking:**
   A union-find graph over `(mission, stellar_id)` and 3D unit-sphere `cKDTree`
   sky matching within **10 arcseconds** yields **16,675** canonical
   `star_group_id`s (**1,745** multi-object systems and **259** cross-mission
   star groups linking **636** rows across Kepler, K2, and TESS—such as
   `Kepler-1 b` / `K00001.01` $\leftrightarrow$ `TESS 2140.01`).

> **Note on `data/processed/cleaned_exoplanets.csv`:** Retained untouched only
> for backward compatibility with legacy notebook `05_model_experiments.ipynb`.
> All production training and web serving use `combined_exoplanets.csv` with
> leak-free median imputation inside each model pipeline.

---

## Embedded Transit Astrophysics Features (`scripts/physics.py`)

`TransitPhysicsTransformer` operates strictly row-by-row inside every model
`Pipeline`, taking the **10** standard observables and generating **15**
physically grounded derived features (**25** total):

| Derived Feature | Formula / Definition | Astrophysical Role |
|---|---|---|
| `log10_*` (7 features) | $\log_{10}$ of period, duration, depth, $R_p$, $T_{\text{eq}}$, insolation, $R_\star$ | Compresses 5–7 orders of magnitude skew for linear, MLP, and tree splits |
| `radius_ratio_rp_rs` | $k = R_p / (109.076\, R_\star)$ | Directly separates planets ($k \lesssim 0.15$) from stellar companions |
| `log_depth_consistency` | $\log_{10}\!\left(\delta_{\text{obs}} / (k^2 \cdot 10^6)\right)$ | Detects dilution/blending & grazing eclipsing binaries (ranked #3 LightGBM, #5 CatBoost) |
| `transit_duty_cycle` | $T_{\text{dur}} / (24 P)$ | Flags overly wide eclipses relative to orbital period (#4 CatBoost) |
| `log10_stellar_density_solar` | $(\log g - 4.438) - \log_{10}(R_\star / R_\odot)$ | Separates dense main-sequence dwarfs from inflated giants |
| `log10_a_over_rs` | $\log_{10}\!\left(4.2065\,(\rho_\star/\rho_\odot \cdot P^2)^{1/3}\right)$ | Scaled orbital separation from Kepler's 3rd Law |
| `duration_to_tmax_ratio` | $T_{\text{obs}} / \left[\frac{24 P}{\pi}\arcsin\!\left(\frac{1+k}{a/R_\star}\right)\right]$ | **#1 feature in CatBoost & #2 in LightGBM** — flags unphysically long transits ($T/T_{\max} > 1.5$) |
| `log_teq_consistency` | $\log_{10}\!\left(T_{\text{eq}} / (T_{\text{eff}}\sqrt{R_\star / 2a})\right)$ | Radiative equilibrium self-consistency check (#5 LightGBM) |
| `log10_stellar_luminosity` | $2\log_{10}(R_\star/R_\odot) + 4\log_{10}(T_{\text{eff}}/5772)$ | Bolometric host-star luminosity proxy |

---

## Observatory Frontend & Semi-3D Visualization Architecture

- **Design System & Typography (`static/css/styles.css`, `static/css/tailwind.min.css`):**
  - Pre-compiled local Tailwind v3 bundle (`tailwind.min.css`) removes runtime
    CDN dependency for 100% offline reliability.
  - **`Syne` + `Inter`** typography pairing (`Syne` for display headlines,
    section headings, and wordmark; `Inter` for UI, labels, and body prose; zero
    serif, `>= 12px` minimum everywhere) paired with tabular system monospace strictly
    for tabular telemetry, catalog IDs, coordinates, and numeric tables.
  - Shared presentation macros in `templates/_instrument.html` provide hairline
    section rulers (`obs-ruler`), viewfinder corner brackets (`obs-frame`),
    and the click-to-load `youtube-nocookie.com` archival film facade
    (`video_archive`, wired in `static/js/ui_core.js`).
- **Client-Side Transit Physics & Semi-3D Stage (`static/js/transit_*.js`):**
  - `transit_physics.js` enforces exact sky-plane contact parity with Python
    `scripts/physics.py` ($z(T_1) = z(T_4) = 1 + k$, zero out-of-transit flux
    leakage) and quadratic limb darkening $(u_1, u_2)$ keyed to $T_{\text{eff}}$.
  - `transit_scene.js` renders a HiDPI Canvas-2D layered cosmos, cellular
    photospheric granulation, coronal plumes, per-pixel phase-lit planet /
    backlit atmospheric rim (or self-luminous grazing stellar companion for
    eclipsing binaries), true front/back orbital occlusion, and glowing
    `T1–T4` markers.
  - `transit_instrument.js` synchronizes the Semi-3D stage with a full-span
    interactive phase-folded light curve, scrubbing glow response, `1:1` vs
    clear scale transition, and synthetic photometric noise.

---

## Uploaded CSV Contracts, Namespace Search & Security Hardening

### Batch Inference (`/batch`)
- **Standard columns:** `orbital_period_days`, `transit_duration_hr`,
  `transit_depth_ppm`, `planet_radius_rearth`, `equilibrium_temp_k`,
  `insolation_flux_earth`, `stellar_teff_k`, `stellar_radius_rsun`,
  `stellar_logg_cgs`, `magnitude`.
- **Tolerant NASA alias mapping:** Raw Kepler (`koi_period`, `koi_duration`,
  `koi_depth`, `koi_prad`, `koi_teq`, `koi_insol`, `koi_steff`, `koi_srad`,
  `koi_slogg`, `koi_kepmag`), TESS (`pl_orbper`, `pl_trandurh`, `pl_trandep`,
  `pl_rade`, `pl_eqt`, `pl_insol`, `st_teff`, `st_rad`, `st_logg`, `st_tmag`),
  and K2 (`pl_trandur`, `sy_kepmag`) are mapped automatically. Repeated CSV
  column headers are deduplicated safely without crashing, `depth_unit_mode`
  (`auto` via astrophysical $(R_p/R_\star)^2$ consistency, `ppm`, or `percent`)
  controls K2 `% -> ppm` conversion, and `candidates_only` filtering is honored
  on uploaded CSVs whenever a `disposition` column is present. At least 6 of 10
  features must be present; missing columns stay `NaN` for leak-free pipeline
  median imputation.
- **Namespace-aware search (`services/catalog_service.py`):**
  Queries with explicit mission/catalog prefixes (`TOI`, `TIC`, `EPIC`, `KIC`,
  `KOI`, `K2`, `Kepler`) stay strictly scoped to compatible namespaces (e.g.,
  `TOI 100` or `EPIC 700` never return Kepler KIC collisions).
- **Security safeguards (`services/security_utils.py`, `app.py`):**
  - `FLASK_DEBUG` defaults safely to `"0"`; `TEMPLATES_AUTO_RELOAD = True` and
    `?v=<mtime>` static cache-busting keep templates and CSS synchronized.
  - Hard upload limits: `.csv` extension only, max 15 MB (16 MB WSGI limit), max
    50,000 rows.
  - Export CSVs escape leading formula-injection triggers (`=`, `+`, `-`, `@`,
    `\t`, `\r` — CWE-1236) while preserving signed numeric columns.
  - Export tokens are stored in a thread-safe bounded LRU + 30-minute TTL cache
    (`BoundedDownloadCache`), preventing unbounded memory growth.
  - HTTP responses include `X-Content-Type-Options: nosniff`,
    `X-Frame-Options: SAMEORIGIN`, and `Referrer-Policy: strict-origin-when-cross-origin`.

### Custom Retraining (`/project`)
- Locked by default (`HTTP 403`) unless launched with
  `EXOPLANTROPY_ALLOW_WEB_RETRAIN=1`; requires CSRF token, optional
  `EXOPLANTROPY_ADMIN_TOKEN`, and non-blocking `_RETRAIN_LOCK` concurrency guard.
- Saves to isolated `models/custom/` sandbox by default (production overwrite
  requires explicit `EXOPLANTROPY_ALLOW_PROD_OVERWRITE=1`, syncing
  `registry.json`, `benchmark_summary.json`, confusion matrices, and feature
  importance atomically).
- Accepts any CSV matching the feature contract above plus a label column
  (`disposition`, `koi_disposition`, or `tfopwg_disp`) with values mapping to
  `CONFIRMED` or `FALSE_POSITIVE`. Extra rows are grouped by host star via
  explicit IDs, 3D sky matching (`<10″`), and prefix stems **prior** to
  `StratifiedGroupKFold` splitting to preserve zero host-star leakage.

---

## Zero-Backend Static Deployment Architecture (`scripts/build_static.py`)

`python scripts/build_static.py` freezes the Flask platform into a self-contained
`dist/` bundle (`~8.65 MB`) configured by root `vercel.json` (`framework: null`,
`outputDirectory: "dist"`, `cleanUrls: true`), `.vercelignore` (excluding Python
backend/ML files), and a self-contained `dist/vercel.json` (`outputDirectory: "."`)
for direct Vercel deployments with `Root Directory = dist`:

- **`dist/static/data/presets_static.json` (`~15 KB`):** Pre-computed 7-model
  probabilities, OOD scores, physics checks, CatBoost TreeSHAP attributions,
  and per-mode/per-model thresholds for all 4 NASA presets.
- **`dist/static/data/batch_static.json` (`~191 KB`):** Pre-computed top-250
  ranked rows (with all 7 individual model probabilities) and full-catalog
  summary counts for `all`, `kepler`, `k2`, and `tess` (`all` and
  `CANDIDATE`-only).
- **`dist/static/data/catalog_static.json` (`~5.4 MB` raw / `~1.1 MB` gzip):**
  All **19,073** NASA objects with 10 features, 7 model probabilities, OOD
  status/flags, 101-point mission quantile lookup tables, cross-mission links,
  and exact **CatBoost TreeSHAP** concept attributions.
- **`static/js/static_runtime.js`:** Injected only into `dist/*.html`. Powers
  live client-side namespace search, Semi-3D transit mounting in `/search`,
  live consensus/threshold/model-subset recalculation & formula-safe CSV export
  in `/batch`, and preset/catalog scoring in `/manual`, while displaying calm
  unavailable notices for brand-new custom ML parameters, new CSV uploads, and
  custom model retraining.

---

## Reference Research Literature

1. **[luz_2024_ensemble_ml_exoplanet_identification.pdf](luz_2024_ensemble_ml_exoplanet_identification.pdf)**
   - Luz, T. S. F., Braga, R. A. S., & Ribeiro, E. R. (2024). *Assessment of
     Ensemble-Based Machine Learning Algorithms for Exoplanet Identification.*
     Electronics, 13(19), 3950. https://doi.org/10.3390/electronics13193950
2. **[malik_2022_exoplanet_detection_ml.pdf](malik_2022_exoplanet_detection_ml.pdf)**
   - Malik, A., Moster, B. P., & Obermeier, C. (2022). *Exoplanet detection
     using machine learning.* MNRAS, 513(4), 5505–5516.
     https://doi.org/10.1093/mnras/stab3692
