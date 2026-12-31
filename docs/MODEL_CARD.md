# Exoplantropy-v2 — Scientific Model Card

**Version:** 2.0 (Cross-Mission Physics-Informed & Host-Star Grouped Edition)  
**Authors:** Team Syntropy (Universitas Negeri Semarang & Universitas Bina Nusantara), mentored by BRIN  
**Data Snapshot:** NASA Exoplanet Archive (Kepler KOI, K2, TESS TOI — exported 2 October 2025)

---

## 1. Model Purpose & Scope

### Intended Use
- **Primary:** Automated vetting triage and probability-calibrated prioritization
  of transiting exoplanet candidates across **Kepler**, **K2**, and **TESS**
  tabular catalogues—especially ranking the **8,096** unvetted `CANDIDATE`
  entries for human expert review and telescope follow-up.
- **Secondary:** Educational exploration of transit photometry physics, model
  uncertainty, and feature attribution (SHAP).

### Out-of-Scope / Scientific Limitations
- **Not a standalone discovery confirmation tool:** Tabular transit parameters
  cannot rule out all astrophysical false positives (e.g., sub-arcsecond
  background eclipsing binaries requiring high-resolution speckle/AO imaging or
  radial-velocity mass confirmation).
- **Non-transit detection methods:** Models are trained strictly on transit
  catalogues and should not be applied to radial-velocity-only, microlensing, or
  direct-imaging detections.

---

## 2. Training Data & Label Semantics

| Mission | Confirmed (`1`) | False Positive (`0`) | Vetted Training Subtotal | Unvetted `CANDIDATE` (Inference Pool) | Total |
|---|---:|---:|---:|---:|---:|
| **Kepler (KOI)** | 2,746 | 4,839 | 7,585 | 1,979 | 9,564 |
| **TESS (TOI)** | 1,267 | 1,295 | 2,562 | 5,141 | 7,703 |
| **K2** | 580 | 250 | 830 | 976 | 1,806 |
| **Total** | **4,593 (41.8%)** | **6,384 (58.2%)** | **10,977** | **8,096** | **19,073** |

### Critical Scientific Improvement Over Baseline v1
- **v1 baseline flaw:** Included all 8,096 unvetted `CANDIDATE` rows in class
  `0` alongside `FALSE_POSITIVE`, used an ungrouped random split (allowing
  multi-planet stars and cross-mission duplicates across train/test), left K2
  `pl_trandep` in `%` ($10{,}000\times$ off), and called `.fillna(0.0)` during
  web inference (causing a mean `0.334` probability shift on K2 rows!).
- **v2 protocol:** Trains strictly on vetted `CONFIRMED` vs `FALSE_POSITIVE`
  (`10,977` rows across `9,348` unique host-star groups), uses
  **`StratifiedGroupKFold`** grouped by `star_group_id` (**0** host-star overlap
  between train and test), embeds 15 transit physics features inside each
  pipeline, and preserves `NaN`s into the pipeline's median imputer at inference.

---

## 3. Quantitative Benchmarks

### A. Grouped Hold-Out Test Set (`n = 2,182`, zero host-star leakage)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier ↓ | Log-Loss ↓ | ECE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Consensus Ensemble (Cat+XGB+LGBM)** | **0.9111** | 0.8730 | **0.9143** | **0.8932** | **0.9667** | **0.9423** | **0.0671** | **0.2244** | **0.0114** |
| CatBoost | 0.9106 | 0.8755 | 0.9109 | 0.8928 | 0.9656 | 0.9376 | 0.0672 | 0.2255 | 0.0162 |
| LightGBM | 0.9106 | **0.8794** | 0.9053 | 0.8921 | 0.9660 | 0.9422 | 0.0680 | 0.2279 | 0.0131 |
| XGBoost | 0.9060 | 0.8728 | 0.9019 | 0.8874 | 0.9655 | 0.9408 | 0.0687 | 0.2298 | 0.0177 |
| Gradient Boosting | 0.9005 | 0.8692 | 0.8929 | 0.8808 | 0.9614 | 0.9317 | 0.0723 | 0.2423 | 0.0175 |
| Random Forest | 0.8973 | 0.8630 | 0.8906 | 0.8765 | 0.9588 | 0.9240 | 0.0753 | 0.2554 | 0.0332 |
| MLP | 0.8937 | 0.8589 | 0.8850 | 0.8720 | 0.9548 | 0.9122 | 0.0793 | 0.2738 | 0.0192 |
| Logistic Regression | 0.8318 | 0.7859 | 0.8320 | 0.8084 | 0.9077 | 0.8328 | 0.1190 | 0.3792 | 0.0335 |

### B. Per-Mission Hold-Out Breakdown (Consensus Ensemble)

| Mission | Hold-out Support | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Kepler** | 1,506 | 0.9236 | 0.8750 | 0.9072 | 0.8908 | 0.9746 | 0.9442 | 0.0568 |
| **K2** | 162 | 0.9630 | 0.9735 | 0.9735 | 0.9735 | 0.9881 | 0.9937 | 0.0336 |
| **TESS** | 514 | 0.8580 | 0.8286 | 0.9027 | 0.8641 | 0.9224 | 0.9032 | 0.1076 |

### C. Cross-Mission Generalization — Leave-One-Mission-Out (LOMO)
*Trained strictly on 2 NASA missions (excluding overlapping star groups) and evaluated zero-shot on the unseen 3rd mission:*

| Model | Unseen Kepler AUC | Unseen K2 AUC | Unseen TESS AUC | Mean LOMO AUC |
|---|---:|---:|---:|---:|
| **XGBoost** | 0.9271 | 0.9521 | **0.7745** | **0.8846** |
| **LightGBM** | 0.9263 | 0.9591 | 0.7585 | 0.8813 |
| **Random Forest** | **0.9321** | **0.9699** | 0.7233 | 0.8751 |
| **CatBoost** | 0.9190 | 0.9572 | 0.7410 | 0.8724 |
| **Gradient Boosting** | 0.9242 | 0.9575 | 0.7169 | 0.8662 |
| **MLP** | 0.8741 | 0.8735 | 0.5790 | 0.7755 |
| **Logistic Regression** | 0.8494 | 0.8417 | 0.5938 | 0.7616 |

**Key Domain-Shift Finding:** Zero-shot transfer to Kepler (`0.92–0.93`) and K2
(`0.95–0.97`) is strong, while zero-shot transfer to **TESS** drops to
`0.74–0.77` (compared to `0.9224` when TESS examples are included in training).
This reflects genuine astrophysical & instrumental selection differences: TESS
targets stars ~3.7 magnitudes brighter, observes shorter 27-day sectors (biasing
toward shorter orbital periods), and has a larger pixel scale ($21^{\prime\prime}$
vs Kepler's $4^{\prime\prime}$), increasing background eclipsing binary blending.

### D. Astronomical Operating Modes (Consensus Ensemble, tuned on OOF CV)

| Mode | Threshold | OOF Prec / Rec | Hold-out Precision | Hold-out Recall | Hold-out F1 | Recommended Use Case |
|---|---:|---:|---:|---:|---:|---|
| **Discovery** | `0.4688` | 0.874 / 0.920 | 0.8655 | **0.9211** | 0.8924 | Wide-net screening to avoid missing rare candidates |
| **Balanced** | `0.4275` | 0.868 / 0.929 | 0.8565 | 0.9290 | 0.8913 | General catalogue vetting |
| **Follow-up Triage** | `0.6202` | 0.900 / 0.876 | **0.8932** | 0.8771 | 0.8851 | High-purity prioritization for scarce telescope time |

---

## 4. Ablation Study & Experiments Rejected

Every modeling decision was validated via 5-fold `StratifiedGroupKFold` + LOMO:

1. **Accepted — Embedded Transit Physics (`10 -> 25` features):**
   Improved every model on both grouped CV (CatBoost AUC `0.9594 -> 0.9674`,
   LogReg AUC `0.8568 -> 0.9101`) and LOMO (XGBoost LOMO mean F1
   `0.7621 -> 0.7919`, Kepler zero-shot AUC `0.8973 -> 0.9269`). Physics features
   (`duration_to_tmax_ratio`, `log_depth_consistency`, `transit_duty_cycle`) rose
   directly into the top 5 most important features of both CatBoost and LightGBM.
2. **Accepted — 3-GBDT Soft-Vote Consensus Ensemble (`CatBoost + XGBoost + LightGBM`):**
   Outperformed every individual model in AUC (`0.9667`), PR-AUC (`0.9423`),
   F1 (`0.8932`), Brier (`0.0671`), Log-Loss (`0.2244`), and ECE (`0.0114`).
3. **Rejected — Binary Missingness Indicators (`isna_*`):**
   Barely changed grouped CV (`+0.0004` AUC) while **degrading K2 LOMO AUC by
   `-2.4` to `-3.1` points** (`0.9575 -> 0.9266` on CatBoost) because missingness
   patterns act as mission-pipeline proxies rather than planetary physics.
4. **Rejected — Post-hoc `CalibratedClassifierCV` Wrapping on GBDTs:**
   Worsened LightGBM calibration and discrimination (`ECE 0.0262 -> 0.0495–0.0578`,
   `Brier 0.0700 -> 0.0753–0.0763`) due to internal data splitting; instead,
   regularizing LightGBM (`num_leaves=31`, `min_child_samples=30`, `reg_lambda=2.0`)
   cut its ECE in half (`0.0117` CV / `0.0131` hold-out) while improving F1.
5. **Rejected — 5-Model Linear Stacking & 4-Model Ensemble (+RF):**
   Adding Random Forest (`softvote_4`) or fitting a Logistic Regression stacking
   meta-learner (`stacking_5`) worsened calibration (`ECE 0.0107` and `0.0190`)
   and Log-Loss compared to `softvote_3` (`ECE 0.0088` CV / `0.0114` hold-out).
6. **Trade-off Evaluated — Dropping `magnitude`:**
   Removing `magnitude` improved LOMO F1 at fixed `t=0.5` (`0.7919 -> 0.8028` for
   XGBoost) due to lower threshold shift across surveys, but degraded grouped-CV
   AUC across all missions (`-0.004` to `-0.011` on TESS) and slightly lowered
   LOMO mean AUC (`0.8843 -> 0.8830`). Kept `magnitude` for optimal ranking
   accuracy while documenting survey brightness shift transparently.

---

## 5. Visual Diagnostics

All evaluation figures generated by `scripts/train_all.py` live under
`reports/evaluation/` and `reports/confusion_matrices/`:
- `reports/evaluation/model_comparison.png`
- `reports/evaluation/calibration_curves.png`
- `reports/evaluation/precision_recall_curves.png`
- `reports/evaluation/lomo_generalization.png`
- `reports/confusion_matrices/*.png` (all 7 models + `consensus_ensemble.png`)

---

## 6. Deployment Modes & Audit Integrity

### Local Flask Mode (`python app.py`)
- Full live inference across all 7 trained scikit-learn/GBDT pipelines,
  uploaded CSV harmonization & batch triage, and opt-in custom model retraining
  (`EXOPLANTROPY_ALLOW_WEB_RETRAIN=1`, sandboxed to `models/custom/`).

### Static Vercel Mode (`python scripts/build_static.py` → `dist/`)
- Serves **100% pre-computed real model outputs** (zero synthetic/hard-coded
  approximations): all **19,073** NASA catalog objects with 7-model
  probabilities, OOD flags, percentiles, cross-mission links, and exact
  **CatBoost TreeSHAP** attributions, plus 4 NASA presets and 8 batch catalog
  leaderboards with client-side threshold/model-subset recalculation and
  formula-safe CSV export.
- Client-side **Semi-3D Orbital Transit & Synthetic Light Curve** remains 100%
  real-time on every parameter slider.
- Features requiring live Python execution (new custom parameter ML scoring in
  `/manual`, new CSV uploads in `/batch`, and custom retraining in `/project`)
  are explicitly disabled with clear static-mode notices.

### Verified Audit Guarantees (`36` automated pytest checks)
- **Single-source-of-truth consensus voting:** Per-model calibrated thresholds
  and vote counts remain consistent across all 4 operating modes.
- **Zero train–serve skew on deep-links:** Unobserved NASA fields remain empty
  (`NaN` for the trained median imputer) when loaded from `/search` into
  `/manual`.
- **OOD integrity:** All-`NaN` and extreme sentinel rows are explicitly flagged
  as `ood` (`d = 9.99`) rather than silently imputed as `in_distribution`.
- **Honest local attribution units:** TreeSHAP reports exact log-odds for
  gradient-boosted trees and exact `Δ probabilitas` for Random Forest.
