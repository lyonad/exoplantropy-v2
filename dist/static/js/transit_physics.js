/**
 * Exoplantropy-v2 | Client-Side Transit Photometry Astrophysics Engine
 * Pure, dependency-free physical geometry & quadratic limb-darkened synthetic
 * light-curve solver. Mirrors IAU constants used in scripts/physics.py without
 * touching backend contracts.
 */
(function (global) {
  "use strict";

  const R_SUN_TO_R_EARTH = 109.07637070600963;
  const LOGG_SUN_CGS = 4.438068;
  const TEFF_SUN_K = 5772.0;
  const KEPLER_A_OVER_RS_COEFF = 4.20649;

  function safeNum(val, fallback, minVal, maxVal) {
    if (val === null || val === undefined || val === "") return fallback;
    const n = Number(val);
    if (!Number.isFinite(n)) return fallback;
    if (minVal !== undefined && n < minVal) return fallback;
    if (maxVal !== undefined && n > maxVal) return fallback;
    return n;
  }

  function clamp(v, lo, hi) {
    return Math.min(hi, Math.max(lo, v));
  }

  /**
   * Approximate readable blackbody-inspired star palette & quadratic limb-darkening
   * coefficients (u1, u2) as a function of stellar effective temperature T_eff [K].
   */
  function stellarAppearance(teffK) {
    if (teffK >= 9500) {
      return {
        spectral: "B/A-type (Hot Blue-White)",
        core: "#ffffff",
        mid: "#dbeafe",
        edge: "#60a5fa",
        glow: "rgba(96, 165, 250, 0.34)",
        u1: 0.22,
        u2: 0.26,
      };
    }
    if (teffK >= 7200) {
      return {
        spectral: "A-type (Blue-White)",
        core: "#ffffff",
        mid: "#e0f2fe",
        edge: "#93c5fd",
        glow: "rgba(147, 197, 253, 0.32)",
        u1: 0.28,
        u2: 0.27,
      };
    }
    if (teffK >= 6000) {
      return {
        spectral: "F-type (Yellow-White)",
        core: "#ffffff",
        mid: "#fef9c3",
        edge: "#fde047",
        glow: "rgba(253, 224, 71, 0.28)",
        u1: 0.36,
        u2: 0.26,
      };
    }
    if (teffK >= 5200) {
      return {
        spectral: "G-type (Sun-like)",
        core: "#ffffff",
        mid: "#fde68a",
        edge: "#f59e0b",
        glow: "rgba(245, 158, 11, 0.30)",
        u1: 0.43,
        u2: 0.24,
      };
    }
    if (teffK >= 3900) {
      return {
        spectral: "K-type (Orange Dwarf)",
        core: "#fff7ed",
        mid: "#fdba74",
        edge: "#ea580c",
        glow: "rgba(234, 88, 12, 0.30)",
        u1: 0.52,
        u2: 0.22,
      };
    }
    return {
      spectral: "M-type (Red Dwarf)",
      core: "#ffedd5",
      mid: "#fb923c",
      edge: "#dc2626",
      glow: "rgba(220, 38, 38, 0.30)",
      u1: 0.58,
      u2: 0.20,
    };
  }

  /**
   * Exact circle-circle intersection area for unit star (R=1) and planet radius k
   * separated by projected sky distance z (in units of R_*).
   */
  function circleOverlapArea(z, k) {
    if (z >= 1.0 + k) return 0.0;
    if (z <= Math.abs(1.0 - k)) {
      const rMin = Math.min(1.0, k);
      return Math.PI * rMin * rMin;
    }
    const c1 = clamp((z * z + 1.0 - k * k) / (2.0 * z), -1.0, 1.0);
    const c2 = clamp((z * z + k * k - 1.0) / (2.0 * z * k), -1.0, 1.0);
    const term = Math.max(
      0.0,
      (-z + 1.0 + k) * (z + 1.0 - k) * (z - 1.0 + k) * (z + 1.0 + k)
    );
    return Math.acos(c1) + k * k * Math.acos(c2) - 0.5 * Math.sqrt(term);
  }

  /**
   * Deterministic PRNG (Mulberry32) so synthetic photometric noise does not jitter
   * wildly on every animation frame, only updating when parameters change.
   */
  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a |= 0;
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function gaussianPair(rng) {
    const u1 = Math.max(1e-9, rng());
    const u2 = rng();
    const r = Math.sqrt(-2.0 * Math.log(u1));
    return r * Math.cos(2.0 * Math.PI * u2);
  }

  /**
   * Solve full circular transit geometry, contact points T1..T4, limb-darkened
   * flux evaluator, geometric consistency overlay, and physical diagnostics.
   */
  function buildTransitModel(rawParams, defaults) {
    const p = rawParams || {};
    const d = defaults || {};
    const notices = [];

    const checkNonPhysical = (key, label, lo, hi) => {
      const v = p[key];
      if (v === null || v === undefined || v === "") return;
      const num = Number(v);
      if (!Number.isFinite(num) || (lo !== undefined && num < lo) || (hi !== undefined && num > hi)) {
        notices.push({
          level: "warning",
          code: "INVALID_INPUT",
          text: `Parameter ${label} (${v}) tidak valid secara fisik, sehingga simulasi memakai nilai aman sementara.`,
        });
      }
    };

    checkNonPhysical("orbital_period_days", "Periode Orbit", 1e-3, 1e6);
    checkNonPhysical("transit_duration_hr", "Durasi Transit", 1e-3, 1e4);
    checkNonPhysical("transit_depth_ppm", "Kedalaman Transit", 1e-2, 1e6);
    checkNonPhysical("planet_radius_rearth", "Radius Planet", 1e-2, 1e6);
    checkNonPhysical("stellar_radius_rsun", "Radius Bintang", 1e-2, 2000);

    const periodDays = clamp(safeNum(p.orbital_period_days, safeNum(d.orbital_period_days, 5.7), 1e-3, 1e6), 0.05, 5e4);
    const periodHr = periodDays * 24.0;
    const durationHr = clamp(safeNum(p.transit_duration_hr, safeNum(d.transit_duration_hr, 3.2), 1e-3, 1e4), 0.05, periodHr * 0.48);
    const depthPpm = clamp(safeNum(p.transit_depth_ppm, safeNum(d.transit_depth_ppm, 850), 1e-2, 1e6), 1.0, 950000.0);
    const planetR = clamp(safeNum(p.planet_radius_rearth, safeNum(d.planet_radius_rearth, 2.5), 1e-2, 1e6), 0.05, 5000.0);
    const stRad = clamp(safeNum(p.stellar_radius_rsun, safeNum(d.stellar_radius_rsun, 1.0), 1e-2, 2000), 0.05, 500.0);
    const stLogg = clamp(safeNum(p.stellar_logg_cgs, safeNum(d.stellar_logg_cgs, LOGG_SUN_CGS), -1.0, 8.0), 0.0, 7.0);
    const stTeff = clamp(safeNum(p.stellar_teff_k, safeNum(d.stellar_teff_k, TEFF_SUN_K), 1000, 1e5), 2200, 35000);
    const magnitude = clamp(safeNum(p.magnitude, safeNum(d.magnitude, 13.0), -5, 30), 2.0, 22.0);
    const eqTempK = safeNum(p.equilibrium_temp_k, safeNum(d.equilibrium_temp_k, 800), 1, 1e5);

    // Stellar density & Kepler's 3rd law a / R_*
    const rhoSolar = clamp(Math.pow(10.0, stLogg - LOGG_SUN_CGS) / stRad, 1e-5, 1e4);
    const aOverRs = clamp(KEPLER_A_OVER_RS_COEFF * Math.cbrt(rhoSolar * periodDays * periodDays), 1.8, 400.0);

    // Geometric vs depth-inferred radius ratios
    const kGeom = planetR / (stRad * R_SUN_TO_R_EARTH);
    const depthFrac = clamp(depthPpm / 1e6, 1e-6, 0.95);
    const kDepth = Math.sqrt(depthFrac);
    const expectedDepthPpm = Math.min(1e6, kGeom * kGeom * 1e6);
    const depthRatio = depthPpm / Math.max(expectedDepthPpm, 1e-3);

    // Max circular central transit duration T_max
    const sinArg = clamp((1.0 + Math.min(kGeom, 2.0)) / aOverRs, 1e-5, 1.0);
    const tMaxHr = (periodHr / Math.PI) * Math.asin(sinArg);
    const durToTmax = durationHr / Math.max(tMaxHr, 1e-4);

    // Effective planet radius ratio for chord rendering (use depth-anchored k, clamped)
    const kVis = clamp(kDepth, 0.004, 0.65);

    // Infer impact parameter b from observed / T_max.
    // For oversized eclipsing-binary companions (Rp > 22 R_earth) whose depth & duration
    // exceed single-star planetary limits, model a high-b grazing stellar chord so the
    // V-shaped grazing eclipse geometry is faithfully represented.
    let impactParameter = durToTmax < 1.0
      ? clamp(Math.sqrt(Math.max(0.0, 1.0 - durToTmax * durToTmax)), 0.0, 0.97)
      : 0.0;
    if (planetR > 22.0 && kVis >= 0.25 && impactParameter < 0.72) {
      impactParameter = clamp(1.0 - kVis * 0.45, 0.75, 0.88);
    }

    const durationFraction = clamp(durationHr / periodHr, 0.0005, 0.45);
    const isGrazing = (impactParameter + kVis) >= 0.995;

    // Contact phases T1..T4 (in orbital phase, transit centered at 0)
    // Exact circular-orbit outer contact equation at phase = +/- D/2:
    //   aEff^2 * sin^2(pi*D) + b^2 * cos^2(pi*D) = (1 + k)^2  =>  z(T1) = z(T4) = 1 + k identically!
    const halfTot = durationFraction / 2.0;
    const t1Phase = -halfTot;
    const t4Phase = halfTot;

    const sinPiD = Math.max(Math.sin(Math.PI * durationFraction), 1e-5);
    const cosPiD = Math.cos(Math.PI * durationFraction);
    const exactOuterSq = Math.max(1e-6, Math.pow(1.0 + kVis, 2) - Math.pow(impactParameter * cosPiD, 2));
    const aEff = Math.sqrt(exactOuterSq) / sinPiD;

    let t2Phase = 0.0;
    let t3Phase = 0.0;
    const denomSq = Math.max(1e-9, aEff * aEff - impactParameter * impactParameter);
    const innerNum = Math.pow(Math.max(0.0, 1.0 - kVis), 2) - impactParameter * impactParameter;
    if (!isGrazing && innerNum > 0 && denomSq > 0) {
      const sinIn = Math.sqrt(Math.min(1.0, innerNum / denomSq));
      const phiIn = Math.asin(sinIn) / (2.0 * Math.PI);
      t2Phase = -Math.min(halfTot, phiIn);
      t3Phase = Math.min(halfTot, phiIn);
    }

    const starStyle = stellarAppearance(stTeff);
    const u1 = starStyle.u1;
    const u2 = starStyle.u2;
    const iMean = 1.0 - u1 / 3.0 - u2 / 6.0;

    // Raw drop function for arbitrary k
    function rawDropAtZ(z, kVal) {
      const area = circleOverlapArea(z, kVal);
      if (area <= 0) return 0.0;
      const rEff = Math.min(z, 0.999);
      const mu = Math.sqrt(Math.max(0.0, 1.0 - rEff * rEff));
      const limbI = 1.0 - u1 * (1.0 - mu) - u2 * Math.pow(1.0 - mu, 2);
      return (area / Math.PI) * (limbI / iMean);
    }

    // Center raw drop at phase = 0 (z = impactParameter) for depth anchoring
    const centerRawDrop = Math.max(1e-9, rawDropAtZ(impactParameter, kVis));
    const depthAnchorScale = depthFrac / centerRawDrop;

    function projectedZ(phase) {
      // Only front half of orbit (|phase| < 0.25) causes transit
      const wrapped = ((phase + 0.5) % 1.0 + 1.0) % 1.0 - 0.5;
      if (Math.abs(wrapped) >= 0.25) return 999.0;
      const theta = 2.0 * Math.PI * wrapped;
      const x = aEff * Math.sin(theta);
      const y = impactParameter * Math.cos(theta);
      return Math.sqrt(x * x + y * y);
    }

    function fluxAtPhase(phase) {
      const z = projectedZ(phase);
      if (z >= 1.0 + kVis) return 1.0;
      const drop = rawDropAtZ(z, kVis) * depthAnchorScale;
      return clamp(1.0 - drop, 0.0, 1.0);
    }

    // Expected geometric depth curve (if depth diverges meaningfully from (Rp/R*)^2)
    const hasDepthMismatch = depthRatio < 0.60 || depthRatio > 1.75;
    const kGeomClamped = clamp(kGeom, 0.004, 0.65);
    const geomDepthFrac = clamp(expectedDepthPpm / 1e6, 1e-6, 0.95);
    const geomCenterDrop = Math.max(1e-9, rawDropAtZ(impactParameter, kGeomClamped));
    const geomScale = geomDepthFrac / geomCenterDrop;

    function geometricFluxAtPhase(phase) {
      const z = projectedZ(phase);
      if (z >= 1.0 + kGeomClamped) return 1.0;
      return clamp(1.0 - rawDropAtZ(z, kGeomClamped) * geomScale, 0.0, 1.0);
    }

    function stageAtPhase(phase) {
      const wrapped = ((phase + 0.5) % 1.0 + 1.0) % 1.0 - 0.5;
      if (wrapped < t1Phase || wrapped > t4Phase) return "Out of Transit (Baseline)";
      if (isGrazing) {
        return Math.abs(wrapped) < halfTot * 0.18 ? "Mid-Transit (Grazing)" : (wrapped < 0 ? "Ingress (Grazing)" : "Egress (Grazing)");
      }
      if (wrapped < t2Phase) return "Ingress (T₁ → T₂)";
      if (wrapped <= t3Phase) return Math.abs(wrapped) < halfTot * 0.12 ? "Mid-Transit (T₀)" : "Full Transit (T₂ → T₃)";
      return "Egress (T₃ → T₄)";
    }

    // Scientific & physical notices (honest, educational)
    if (hasDepthMismatch) {
      notices.push({
        level: "info",
        code: "DEPTH_GEOM_DIFF",
        text:
          `Ketidakkonsistenan parameter: kedalaman terinput (${Math.round(depthPpm).toLocaleString("id-ID")} ppm) ` +
          `berbeda ${depthRatio.toFixed(2)}× dari perkiraan geometris (R_p/R_*)² ≈ ${Math.round(expectedDepthPpm).toLocaleString("id-ID")} ppm. ` +
          `Kurva putus-putus kuning menampilkan kedalaman geometris sebagai pembanding.`,
      });
    }
    if (planetR > 22.0) {
      notices.push({
        level: "warning",
        code: "OVERSIZED_COMPANION",
        text: `Radius ${planetR.toFixed(1)} R⊕ melampaui batas planet raksasa (~22 R⊕); profil fisik lebih konsisten dengan katai coklat atau eclipsing binary.`,
      });
    }
    if (durToTmax > 1.55) {
      notices.push({
        level: "warning",
        code: "DURATION_EXCEEDS_TMAX",
        text: `Durasi transit (${durationHr.toFixed(2)} jam) = ${durToTmax.toFixed(2)}× batas orbit melingkar Keplerian (T_max ≈ ${tMaxHr.toFixed(2)} jam).`,
      });
    }
    if (isGrazing) {
      notices.push({
        level: "info",
        code: "GRAZING_GEOMETRY",
        text: `Geometri grazing (b + R_p/R_* ≥ 1): planet hanya melintas sebagian di tepi bintang sehingga kurva berbentuk V (tanpa dasar datar T₂–T₃).`,
      });
    }

    // Zoomed transit window: +/- 2.6 * durationFraction, clamped cleanly
    const zoomHalfWindow = clamp(Math.max(durationFraction * 2.6, 0.012), 0.012, 0.5);

    // Precompute deterministic synthetic photometric noise samples for zoom & full views
    const seed = Math.floor(periodDays * 100 + depthPpm * 0.1 + stTeff + magnitude * 100);
    const rng = mulberry32(seed);
    // Illustrative scatter scales with brightness & transit depth so signal stays intelligible
    const magFactor = Math.pow(10.0, 0.12 * (magnitude - 11.0));
    const noiseSigma = clamp(depthFrac * 0.14 * clamp(magFactor, 0.45, 2.2), 1.5e-5, Math.max(depthFrac * 0.32, 0.008));

    function sampleCurve(halfWindow, nPts) {
      const phases = new Array(nPts);
      const fluxes = new Array(nPts);
      const geomFluxes = hasDepthMismatch ? new Array(nPts) : null;
      for (let i = 0; i < nPts; i++) {
        const ph = -halfWindow + (2.0 * halfWindow * i) / (nPts - 1);
        phases[i] = ph;
        fluxes[i] = fluxAtPhase(ph);
        if (geomFluxes) geomFluxes[i] = geometricFluxAtPhase(ph);
      }
      // 110 illustrative synthetic scatter points
      const nNoise = 110;
      const noisePts = new Array(nNoise);
      for (let i = 0; i < nNoise; i++) {
        const ph = -halfWindow + (2.0 * halfWindow * (i + 0.5 * (rng() - 0.5))) / nNoise;
        const baseF = fluxAtPhase(ph);
        noisePts[i] = { phase: ph, flux: clamp(baseF + gaussianPair(rng) * noiseSigma, 0.0, 1.05) };
      }
      return { phases, fluxes, geomFluxes, noisePts, halfWindow };
    }

    return {
      periodDays,
      periodHr,
      durationHr,
      tMaxHr,
      durToTmax,
      depthPpm,
      depthFrac,
      expectedDepthPpm,
      depthRatio,
      hasDepthMismatch,
      planetR,
      stRad,
      stLogg,
      stTeff,
      magnitude,
      eqTempK,
      rhoSolar,
      aOverRs,
      kGeom,
      kDepth,
      kVis,
      impactParameter,
      durationFraction,
      isGrazing,
      t1Phase,
      t2Phase,
      t3Phase,
      t4Phase,
      zoomHalfWindow,
      starStyle,
      u1,
      u2,
      noiseSigmaPpm: Math.round(noiseSigma * 1e6),
      notices,
      fluxAtPhase,
      geometricFluxAtPhase,
      stageAtPhase,
      sampleCurve,
    };
  }

  global.ExoTransitPhysics = {
    R_SUN_TO_R_EARTH,
    LOGG_SUN_CGS,
    TEFF_SUN_K,
    KEPLER_A_OVER_RS_COEFF,
    buildTransitModel,
    stellarAppearance,
  };
})(window);
