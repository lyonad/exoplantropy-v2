/**
 * ExoPlanTropy v2 | Static Deployment Runtime (Zero-Backend Vercel Mode)
 *
 * Loaded ONLY by static-exported pages in `dist/`. Leaves the live Flask
 * backend completely untouched while enabling full client-side exploration of
 * all 19,073 precomputed NASA objects, 4 presets, 8 batch catalog leaderboards,
 * exact CatBoost TreeSHAP attributions, and real-time Semi-3D transit physics.
 *
 * Features that require live Python compute (new custom ML parameter inference,
 * new CSV uploads, and custom model retraining) display calm, explicit notices.
 */
(function () {
  "use strict";

  const FEATURE_META = {
    orbital_period_days: ["Periode Orbit (P)", "hari"],
    transit_duration_hr: ["Durasi Transit (T_dur)", "jam"],
    transit_depth_ppm: ["Kedalaman (δ)", "ppm"],
    planet_radius_rearth: ["Radius Planet (R_p)", "R⊕"],
    equilibrium_temp_k: ["Suhu Setimbang (T_eq)", "K"],
    insolation_flux_earth: ["Insolasi (S)", "S⊕"],
    stellar_teff_k: ["Suhu Bintang (T_eff)", "K"],
    stellar_radius_rsun: ["Radius Bintang (R_*)", "R☉"],
    stellar_logg_cgs: ["Gravitasi (log g)", "cgs"],
    magnitude: ["Magnitudo", "mag"],
  };

  const FEATURE_GROUPS = [
    ["Orbit & Sinyal Transit", "text-sky-300", ["orbital_period_days", "transit_duration_hr", "transit_depth_ppm"]],
    ["Properti Planet", "text-emerald-300", ["planet_radius_rearth", "equilibrium_temp_k", "insolation_flux_earth"]],
    ["Bintang Induk", "text-amber-300", ["stellar_teff_k", "stellar_radius_rsun", "stellar_logg_cgs", "magnitude"]],
  ];

  const jsonCache = new Map();
  let activeSearchInstrument = null;

  function fetchJson(url) {
    if (!jsonCache.has(url)) {
      jsonCache.set(
        url,
        fetch(url).then((r) => {
          if (!r.ok) throw new Error(`Gagal memuat ${url} (HTTP ${r.status})`);
          return r.json();
        })
      );
    }
    return jsonCache.get(url);
  }

  function esc(val) {
    return String(val == null ? "" : val)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function fmtInt(n) {
    return Math.round(Number(n) || 0).toLocaleString("id-ID");
  }

  function fmtCompact(v) {
    if (v == null || !Number.isFinite(Number(v))) return "-";
    const num = Number(v);
    if (Math.abs(num) >= 1000) return num.toFixed(1);
    if (Math.abs(num) >= 10) return Number(num.toPrecision(4)).toString();
    return Number(num.toPrecision(4)).toString();
  }

  function rulerHtml(left, right) {
    return `
      <div class="obs-ruler has-base is-section" aria-hidden="true">
        <div class="obs-ruler-labels">
          <span>${esc(left)}</span>
          ${right ? `<span class="hidden sm:inline">${esc(right)}</span>` : ""}
        </div>
        <div class="obs-ruler-ticks"></div>
      </div>`;
  }

  function noticeBoxHtml(eyebrow, title, body) {
    return `
      <div class="obs-frame rounded-2xl bg-[#0a1428] border border-[#dfb255]/35 p-5 sm:p-6 space-y-2.5" role="status" aria-live="polite">
        <span class="obs-eyebrow text-[#dfb255] block">${esc(eyebrow)}</span>
        <h3 class="text-lg font-semibold text-[#eaf0f8] font-display">${esc(title)}</h3>
        <p class="text-[13.5px] sm:text-sm text-[#b8c8df] leading-relaxed max-w-[66ch]">${body}</p>
      </div>`;
  }

  /* ===================================================================== *
   *  Exact parity with services/explain_service.py :: summarize_consensus  *
   * ===================================================================== */
  function summarizeConsensus(probMap, mode, thresholds, gbdtPriority) {
    const modeCfg = (thresholds && thresholds[mode]) || { ensemble: 0.5, models: {} };
    const ensTh = Number(modeCfg.ensemble ?? 0.5);
    const modelThs = modeCfg.models || {};
    const names = Object.keys(probMap);
    if (!names.length) {
      return {
        consensus_probability: 0,
        verdict: "false positive",
        threshold_used: ensTh,
        agreement_level: "unknown",
        agreement_code: "low",
        std_spread: 0,
        min_probability: 0,
        max_probability: 0,
        votes_confirmed: 0,
        total_models: 0,
        per_model: [],
      };
    }

    const memberProbs = (gbdtPriority || ["CatBoost", "XGBoost", "LightGBM"])
      .filter((m) => Object.prototype.hasOwnProperty.call(probMap, m))
      .map((m) => Number(probMap[m]));
    const allProbs = names.map((m) => Number(probMap[m]));
    const consArr = memberProbs.length ? memberProbs : allProbs;
    const consProb = consArr.reduce((a, b) => a + b, 0) / consArr.length;

    const meanAll = allProbs.reduce((a, b) => a + b, 0) / allProbs.length;
    const variance =
      allProbs.length > 1
        ? allProbs.reduce((acc, p) => acc + (p - meanAll) * (p - meanAll), 0) / allProbs.length
        : 0;
    const spread = Math.sqrt(variance);

    let votesConfirmed = 0;
    const perModel = names.map((m) => {
      const p = Number(probMap[m]);
      const th = Number(modelThs[m] ?? ensTh);
      const lbl = p >= th ? "confirmed" : "false positive";
      if (lbl === "confirmed") votesConfirmed += 1;
      return { model: m, probability: p, threshold: th, label: lbl };
    });

    let agreementLevel = "Rendah (Ketidaksepakatan Antar-Model)";
    let agreementCode = "low";
    if (spread <= 0.06) {
      agreementLevel = "Tinggi (Konsensus Kuat)";
      agreementCode = "high";
    } else if (spread <= 0.14) {
      agreementLevel = "Sedang (Variasi Minor)";
      agreementCode = "medium";
    }

    return {
      consensus_probability: consProb,
      verdict: consProb >= ensTh ? "confirmed" : "false positive",
      threshold_used: ensTh,
      agreement_level: agreementLevel,
      agreement_code: agreementCode,
      std_spread: spread,
      min_probability: Math.min(...allProbs),
      max_probability: Math.max(...allProbs),
      votes_confirmed: votesConfirmed,
      total_models: names.length,
      per_model: perModel,
    };
  }

  /* ===================================================================== *
   *  Astrophysical Plausibility Check (parity with scripts/physics.py)     *
   * ===================================================================== */
  function evaluatePhysicsWarnings(f) {
    const warns = [];
    const rp = f.planet_radius_rearth;
    const rs = f.stellar_radius_rsun;
    const depth = f.transit_depth_ppm;
    const period = f.orbital_period_days;
    const dur = f.transit_duration_hr;

    if (rp != null && rp > 25) {
      warns.push({
        code: "LARGE_RADIUS",
        message: `Radius planet (${rp.toFixed(1)} R⊕) melampaui batas wajar planet gas raksasa (~22 R⊕), sehingga kuat mengarah ke bintang pendamping atau eclipsing binary.`,
      });
    }
    if (depth != null && depth > 50000) {
      warns.push({
        code: "EXTREME_DEPTH",
        message: `Kedalaman transit (${Math.round(depth).toLocaleString("id-ID")} ppm) melebihi 5% cahaya bintang, yang khas terjadi pada gerhana bintang biner.`,
      });
    }
    if (rp != null && rs != null && rs > 0 && depth != null && depth > 0) {
      const k = rp / (rs * 109.076);
      const geomPpm = k * k * 1e6;
      if (geomPpm > 0) {
        const ratio = depth / geomPpm;
        if (ratio > 10 || ratio < 0.1) {
          warns.push({
            code: "DEPTH_RADIUS_MISMATCH",
            message: `Kedalaman teramati (${Math.round(depth)} ppm) menyimpang jauh dari perkiraan geometris (R_p/R_*)² ≈ ${Math.round(geomPpm)} ppm (indikasi kontaminasi cahaya/blending).`,
          });
        }
      }
    }
    if (period != null && period > 0 && dur != null && dur > period * 24 * 0.45) {
      warns.push({
        code: "LONG_DUTY_CYCLE",
        message: `Durasi transit (${dur.toFixed(2)} jam) mencakup >45% periode orbit (${period.toFixed(2)} hari), yang tidak lazim untuk transit planet terpisah.`,
      });
    }
    return warns;
  }

  /* ===================================================================== *
   *  Formula-safe CSV Export (parity with services/security_utils.py)      *
   * ===================================================================== */
  function sanitizeCsvCell(v) {
    let s = v == null ? "" : String(v);
    const trimmed = s.trimStart();
    const isNumeric = /^[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?$/.test(trimmed);
    if (!isNumeric && /^[=+\-@\t\r]/.test(trimmed)) {
      s = "'" + s;
    }
    if (/[",\r\n]/.test(s)) {
      return `"${s.replace(/"/g, '""')}"`;
    }
    return s;
  }

  function downloadCsvFile(filename, headers, rows) {
    const lines = [headers.map(sanitizeCsvCell).join(",")];
    rows.forEach((r) => lines.push(r.map(sanitizeCsvCell).join(",")));
    const blob = new Blob([lines.join("\r\n")], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  /* ===================================================================== *
   *  Namespace-aware Catalog Search (parity with catalog_service.py)       *
   * ===================================================================== */
  const PREFIX_PATTERNS = [
    ["TESS_TOI", /^(?:toi[\s\-_]+|toi(?=\d))/i],
    ["TESS_TIC", /^tic[\s\-_]*\d/i],
    ["K2_EPIC", /^epic[\s\-_]*\d/i],
    ["K2_NAME", /^k2[\s\-_]+\d/i],
    ["KEPLER_KIC", /^(?:kepid|kic)[\s\-_]*\d/i],
    ["KEPLER_KOI", /^(?:koi[\s\-_]*\d|k0*\d+(?:\.\d+)?$)/i],
    ["KEPLER_NAME", /^kepler[\s\-_]*\d/i],
  ];

  const NS_MISSION = {
    TESS_TOI: "TESS",
    TESS_TIC: "TESS",
    K2_EPIC: "K2",
    K2_NAME: "K2",
    KEPLER_KIC: "KEPLER",
    KEPLER_KOI: "KEPLER",
    KEPLER_NAME: "KEPLER",
  };

  function extractNamespace(raw) {
    const s = String(raw || "").trim();
    if (!s) return null;
    for (const [ns, pat] of PREFIX_PATTERNS) {
      if (pat.test(s)) return ns;
    }
    return null;
  }

  function normalizeIdToken(raw) {
    let s = String(raw || "").trim().toLowerCase();
    if (!s || s === "nan" || s === "none") return "";
    s = s.replace(/^(?:kepid|kic|tic|epic|toi)[\s\-_]*/, "");
    const mKoi = s.match(/^(?:koi[\s\-_]*|k)0*(\d+(?:\.\d+)?)$/);
    if (mKoi) return `k${mKoi[1]}`;
    return s.replace(/[\s\-_]+/g, "");
  }

  function tokenNamespace(col, tok, rowMission) {
    const tl = tok.trim().toLowerCase();
    if (!tl) return null;
    if (col === "cross" && tl.includes(":")) {
      const [pref, rest] = tl.split(":", 2);
      const m = pref.trim().toUpperCase();
      if (m === "TESS") return "TESS_TOI";
      if (m === "K2") return "K2_NAME";
      if (m === "KEPLER") return "KEPLER_KOI";
      return extractNamespace(rest);
    }
    const exp = extractNamespace(tl);
    if (exp) return exp;
    if (col === "stellar") {
      if (rowMission === "KEPLER") return "KEPLER_KIC";
      if (rowMission === "TESS") return "TESS_TIC";
      if (rowMission === "K2") return "K2_EPIC";
    }
    if (col === "uid") {
      if (rowMission === "TESS") return "TESS_TOI";
      if (rowMission === "K2") return "K2_NAME";
      if (rowMission === "KEPLER") return "KEPLER_KOI";
    }
    return null;
  }

  function nsCompatible(qNs, tNs, rowMission, col) {
    if (!qNs) return true;
    if (tNs === qNs) return true;
    const expMission = NS_MISSION[qNs];
    if (col === "cross" && tNs) return NS_MISSION[tNs] === expMission;
    if (qNs === "TESS_TOI" || qNs === "TESS_TIC" || qNs === "K2_EPIC" || qNs === "KEPLER_KIC") {
      return tNs === qNs;
    }
    return rowMission === expMission;
  }

  function editDistanceMax2(a, b) {
    const la = a.length;
    const lb = b.length;
    if (Math.abs(la - lb) > 2) return 3;
    let prev = new Array(lb + 1);
    let curr = new Array(lb + 1);
    for (let j = 0; j <= lb; j++) prev[j] = j;
    for (let i = 1; i <= la; i++) {
      curr[0] = i;
      let rowMin = i;
      for (let j = 1; j <= lb; j++) {
        const cost = a[i - 1] === b[j - 1] ? 0 : 1;
        const v = Math.min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost);
        curr[j] = v;
        if (v < rowMin) rowMin = v;
      }
      if (rowMin > 2) return 3;
      [prev, curr] = [curr, prev];
    }
    return prev[lb];
  }

  function buildCatalogSearchIndex(catalog) {
    if (catalog._searchIndex) return catalog._searchIndex;
    const exactMap = new Map();
    const rowMeta = catalog.rows.map((row, idx) => {
      const mission = catalog.missions[row[1]];
      const tokens = [];
      const addTok = (col, raw) => {
        if (!raw) return;
        const norm = normalizeIdToken(raw);
        if (!norm) return;
        const ns = tokenNamespace(col, raw, mission);
        tokens.push({ norm, ns, col, rawL: raw.toLowerCase() });
        let arr = exactMap.get(norm);
        if (!arr) {
          arr = [];
          exactMap.set(norm, arr);
        }
        arr.push({ idx, ns, col, mission });
      };
      addTok("uid", row[0]);
      if (row[3]) {
        row[3].split("|").forEach((a) => addTok("alt", a.trim()));
      }
      addTok("stellar", row[4]);
      addTok("group", row[5]);
      if (row[8]) {
        row[8].split("|").forEach((c) => {
          const part = c.includes(":") ? c.split(":", 2)[1] : c;
          addTok("cross", c.trim());
          if (part) addTok("cross", part.trim());
        });
      }
      return { idx, mission, tokens };
    });
    catalog._searchIndex = { exactMap, rowMeta };
    return catalog._searchIndex;
  }

  function searchCatalog(catalog, query, datasetKey, maxResults) {
    const qRaw = String(query || "").trim();
    if (!qRaw) return { indices: [], mode: "none" };
    const qNs = extractNamespace(qRaw);
    const qNorm = normalizeIdToken(qRaw);
    const qLow = qRaw.toLowerCase();
    const allowedMission = datasetKey && datasetKey !== "all" ? datasetKey.toUpperCase() : null;
    const { exactMap, rowMeta } = buildCatalogSearchIndex(catalog);
    const limit = maxResults || 12;

    const matchAllowed = (m) => !allowedMission || m === allowedMission;

    // 1. Exact normalized token match
    const exactHits = [];
    const seen = new Set();
    const candidates = exactMap.get(qNorm) || [];
    for (const c of candidates) {
      if (!matchAllowed(c.mission)) continue;
      if (!nsCompatible(qNs, c.ns, c.mission, c.col)) continue;
      if (!seen.has(c.idx)) {
        seen.add(c.idx);
        exactHits.push(c.idx);
        if (exactHits.length >= limit) break;
      }
    }
    if (exactHits.length) return { indices: exactHits, mode: "exact" };

    // 2. Prefix match (e.g. `TOI 700` -> `700.01`, `700.02`; `KOI 752` -> `k752.01`)
    const prefixHits = [];
    for (const rm of rowMeta) {
      if (!matchAllowed(rm.mission)) continue;
      let hit = false;
      for (const t of rm.tokens) {
        if (!nsCompatible(qNs, t.ns, rm.mission, t.col)) continue;
        if (t.norm.startsWith(qNorm) || (qNorm.length >= 3 && t.rawL.startsWith(qLow))) {
          hit = true;
          break;
        }
      }
      if (hit) {
        prefixHits.push(rm.idx);
        if (prefixHits.length >= limit) break;
      }
    }
    if (prefixHits.length) return { indices: prefixHits, mode: "prefix" };

    // 3. Substring match
    if (qNorm.length >= 3) {
      const subHits = [];
      for (const rm of rowMeta) {
        if (!matchAllowed(rm.mission)) continue;
        let hit = false;
        for (const t of rm.tokens) {
          if (!nsCompatible(qNs, t.ns, rm.mission, t.col)) continue;
          if (t.norm.includes(qNorm) || t.rawL.includes(qLow)) {
            hit = true;
            break;
          }
        }
        if (hit) {
          subHits.push(rm.idx);
          if (subHits.length >= limit) break;
        }
      }
      if (subHits.length) return { indices: subHits, mode: "substring" };
    }

    // 4. Typo-tolerant fuzzy match (edit distance <= 2)
    if (qNorm.length >= 4) {
      const scored = [];
      for (const rm of rowMeta) {
        if (!matchAllowed(rm.mission)) continue;
        let best = 3;
        for (const t of rm.tokens) {
          if (!nsCompatible(qNs, t.ns, rm.mission, t.col)) continue;
          const d = editDistanceMax2(qNorm, t.norm);
          if (d < best) best = d;
          if (best === 1) break;
        }
        if (best <= 2) scored.push([best, rm.idx]);
      }
      if (scored.length) {
        scored.sort((a, b) => a[0] - b[0]);
        return { indices: scored.slice(0, limit).map((x) => x[1]), mode: "fuzzy" };
      }
    }

    return { indices: [], mode: "none" };
  }

  function lookupPercentile(quantiles, datasetKey, featName, val) {
    const arr = (quantiles[datasetKey] || quantiles.all || {})[featName];
    if (!arr || !arr.length || val == null) return { pct: 50, median: null };
    const median = arr[50] ?? arr[Math.floor(arr.length / 2)];
    let lo = 0;
    let hi = arr.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (arr[mid] < val) lo = mid + 1;
      else hi = mid;
    }
    return { pct: lo, median };
  }

  function conceptSummaryText(concept, impact) {
    return impact >= 0
      ? `Nilai ${concept} mendorong skor ke arah kandidat planet terkonfirmasi.`
      : `Nilai ${concept} mendorong skor ke arah false positive (indikasi non-planet/gerhana).`;
  }

  function buildShapConceptsFromPairs(pairs, conceptNames) {
    if (!pairs || !pairs.length) return [];
    const maxAbs = Math.max(...pairs.map((p) => Math.abs(p[1])), 1e-6);
    return pairs.map(([cIdx, val]) => {
      const name = conceptNames[cIdx] || "Fitur Transit";
      return {
        concept: name,
        impact: val,
        direction: val >= 0 ? "confirmed" : "false_positive",
        bar_pct: Math.max(4, Math.min(100, Math.round((Math.abs(val) / maxAbs) * 100))),
        summary: conceptSummaryText(name, val),
      };
    });
  }

  /* ===================================================================== *
   *  Shared Manual Lab Results Renderer (mirrors templates/manual.html)    *
   * ===================================================================== */
  function renderManualPredictionSuite(consensus, ood, physicsWarnings, explanation, operatingMode, sourceBadge) {
    const isConf = consensus.verdict === "confirmed";
    const agreeCls =
      consensus.agreement_code === "high"
        ? "text-emerald-300"
        : consensus.agreement_code === "medium"
        ? "text-amber-300"
        : "text-red-300";
    const oodCls =
      ood.status === "in_distribution"
        ? "bg-[#58c295]/15 text-[#58c295]"
        : ood.status === "borderline"
        ? "bg-[#dfb255]/15 text-[#dfb255]"
        : "bg-[#e06f78]/15 text-[#e06f78]";

    const oodFlagsHtml =
      ood.flags && ood.flags.length
        ? `<ul class="space-y-1.5 text-xs text-[#f2dfb4] border-l-2 border-[#dfb255] pl-3.5 py-1 leading-relaxed">${ood.flags
            .map((fl) => `<li>${esc(fl)}</li>`)
            .join("")}</ul>`
        : "";

    const physHtml =
      physicsWarnings && physicsWarnings.length
        ? `<div class="space-y-2.5">${physicsWarnings
            .map(
              (pw) =>
                `<p class="text-xs text-amber-100 border-l-2 border-amber-400/75 pl-3.5 py-0.5 leading-relaxed"><strong class="font-mono text-amber-300">[${esc(
                  pw.code
                )}]</strong> ${esc(pw.message)}</p>`
            )
            .join("")}</div>`
        : `<p class="text-xs text-emerald-300/90 leading-relaxed">Parameter masukan konsisten dengan batas kewajaran fisika transit dasar.</p>`;

    const shapHtml =
      explanation && explanation.concepts && explanation.concepts.length
        ? `
          <div class="pt-8 border-t border-white/[0.06] space-y-6">
            <div class="flex flex-wrap items-end justify-between gap-3">
              <div>
                <h2 class="text-lg font-bold text-white font-display">Penjelasan Prediksi Lokal (Kontribusi SHAP)</h2>
                <p class="text-xs text-slate-400 mt-1">
                  Acuan: <strong class="text-sky-300 font-medium">${esc(explanation.model)}</strong> &middot; ${esc(explanation.method)}
                </p>
              </div>
              <div class="flex items-center gap-4 text-xs font-medium">
                <span class="text-[#58c295]">&#9632; Confirmed (+)</span>
                <span class="text-[#e06f78]">&#9632; False Positive (&minus;)</span>
              </div>
            </div>
            <div class="grid gap-x-8 gap-y-5 sm:grid-cols-2">
              ${explanation.concepts
                .map((item) => {
                  const pos = item.direction === "confirmed";
                  return `
                    <div class="space-y-1.5">
                      <div class="flex items-baseline justify-between gap-2 text-[13px]">
                        <span class="font-medium text-[#eaf0f8]">${esc(item.concept)}</span>
                        <span class="font-mono font-semibold ${pos ? "text-[#58c295]" : "text-[#e06f78]"}">
                          ${item.impact >= 0 ? "+" : ""}${Number(item.impact).toFixed(3)}
                        </span>
                      </div>
                      <div class="w-full h-1.5 bg-white/[0.07] rounded-full overflow-hidden">
                        <div class="h-full rounded-full ${pos ? "bg-[#58c295]" : "bg-[#e06f78]"}" style="width: ${item.bar_pct}%;"></div>
                      </div>
                      <p class="text-xs text-[#8ea5c4] leading-relaxed">${esc(item.summary || "")}</p>
                    </div>`;
                })
                .join("")}
            </div>
          </div>`
        : "";

    const rowsHtml = consensus.per_model
      .map((item) => {
        const conf = item.label === "confirmed";
        const pct = (item.probability * 100).toFixed(1);
        return `
          <tr class="hover:bg-white/[0.025] transition-colors">
            <td class="py-3.5 pr-4 font-medium text-[#eaf0f8]">${esc(item.model)}</td>
            <td class="py-3.5 px-3">
              <div class="flex items-center gap-3">
                <div class="w-24 sm:w-32 h-1.5 bg-white/[0.07] rounded-full overflow-hidden shrink-0">
                  <div class="h-full rounded-full ${conf ? "bg-[#58c295]" : "bg-[#e06f78]"}" style="width: ${pct}%;"></div>
                </div>
                <span class="font-mono text-[13px] text-[#eaf0f8]">${pct}%</span>
              </div>
            </td>
            <td class="py-3.5 px-3 text-right font-mono text-[#8ea5c4]">${item.threshold.toFixed(3)}</td>
            <td class="py-3.5 pl-3 text-right">
              <span class="px-2.5 py-0.5 rounded-full text-xs font-mono font-semibold ${
                conf ? "bg-[#58c295]/15 text-[#58c295]" : "bg-[#e06f78]/15 text-[#e06f78]"
              }">${esc(item.label)}</span>
            </td>
          </tr>`;
      })
      .join("");

    return `
      <section class="space-y-10 pt-4">
        ${rulerHtml("§ 02.1 | Hasil prediksi", sourceBadge || "Konsensus · OOD · SHAP")}
        <div class="rounded-2xl bg-[#0a1428] border border-[#94b8e8]/15 p-6 sm:p-7 grid gap-8 md:grid-cols-12">
          <div class="md:col-span-6 flex flex-col justify-between">
            <div>
              <div class="flex items-center justify-between gap-2">
                <span class="obs-eyebrow text-[#8ea5c4]">Konsensus Multi-Model</span>
                <span class="px-2.5 py-0.5 rounded-full text-xs font-semibold tracking-wide ${
                  isConf ? "bg-emerald-500/15 text-emerald-300" : "bg-red-500/15 text-red-300"
                }">${esc(consensus.verdict)}</span>
              </div>
              <div class="mt-4 flex items-baseline gap-2.5">
                <span class="text-4xl sm:text-[2.7rem] font-bold text-white font-mono num-tabular leading-none">
                  ${(consensus.consensus_probability * 100).toFixed(1)}%
                </span>
                <span class="text-xs text-slate-400">peluang planet terkonfirmasi</span>
              </div>
              <div class="w-full h-1.5 bg-white/[0.07] rounded-full mt-4 overflow-hidden">
                <div class="h-full rounded-full ${isConf ? "bg-emerald-400" : "bg-red-400"}" style="width: ${(
      consensus.consensus_probability * 100
    ).toFixed(1)}%;"></div>
              </div>
            </div>
            <div class="grid grid-cols-2 gap-x-4 gap-y-4 mt-6 pt-5 border-t border-white/[0.06] text-xs">
              <div>
                <span class="text-[#8ea5c4] block">Kesepakatan</span>
                <span class="font-semibold mt-0.5 block ${agreeCls}">${esc(consensus.agreement_level)}</span>
              </div>
              <div>
                <span class="text-[#8ea5c4] block">Sebaran &amp; Voting</span>
                <span class="font-mono text-[#eaf0f8] mt-0.5 block">&sigma;=${consensus.std_spread.toFixed(3)} &middot; ${
      consensus.votes_confirmed
    }/${consensus.total_models}</span>
              </div>
              <div>
                <span class="text-[#8ea5c4] block">Ambang (${esc(operatingMode)})</span>
                <span class="font-mono text-[#7db2f0] mt-0.5 block">t = ${consensus.threshold_used.toFixed(3)}</span>
              </div>
              <div>
                <span class="text-[#8ea5c4] block">Rentang Skor</span>
                <span class="font-mono text-[#b8c8df] mt-0.5 block">${(consensus.min_probability * 100).toFixed(1)}%&ndash;${(
      consensus.max_probability * 100
    ).toFixed(1)}%</span>
              </div>
            </div>
          </div>

          <div class="md:col-span-6 pt-7 border-t border-white/[0.06] md:pt-0 md:border-t-0 md:border-l md:pl-8 space-y-4">
            <div class="flex items-center justify-between gap-2">
              <span class="obs-eyebrow text-[#8ea5c4]">Audit Domain (OOD) &amp; Fisika</span>
              <span class="px-2.5 py-0.5 rounded-full text-xs font-mono font-semibold ${oodCls}">
                ${esc(ood.status)} (d=${Number(ood.distance).toFixed(2)})
              </span>
            </div>
            <p class="text-xs text-[#829ab8] leading-relaxed">
              Batas referensi distribusi latih NASA:
              <span class="font-mono text-[#b4c6de]">P95=${ood.p95_threshold}</span>,
              <span class="font-mono text-[#b4c6de]">P99=${ood.p99_threshold}</span>.
            </p>
            ${oodFlagsHtml}
            ${physHtml}
          </div>
        </div>

        ${shapHtml}

        <div class="pt-8 border-t border-white/[0.06] space-y-4">
          <h2 class="text-lg font-semibold text-[#eaf0f8] font-display">Perbandingan Probabilitas Antar-Model</h2>
          <div class="overflow-x-auto">
            <table class="w-full text-[13px] sm:text-sm text-left text-[#eaf0f8]">
              <thead class="text-xs uppercase tracking-[0.06em] text-[#8ea5c4] border-b border-white/[0.08]">
                <tr>
                  <th class="py-3 pr-4 font-semibold">Model</th>
                  <th class="py-3 px-3 font-semibold">Skor Probabilitas</th>
                  <th class="py-3 px-3 text-right font-semibold">Ambang</th>
                  <th class="py-3 pl-3 text-right font-semibold">Keputusan</th>
                </tr>
              </thead>
              <tbody class="divide-y divide-white/[0.06]">${rowsHtml}</tbody>
            </table>
          </div>
        </div>
      </section>`;
  }

  /* ===================================================================== *
   *  1. /manual STATIC CONTROLLER                                          *
   * ===================================================================== */
  function initStaticManual() {
    const manualForm = document.getElementById("manual-form");
    const stageHost = document.getElementById("manual-transit-instrument");
    if (!manualForm || !stageHost) return;

    const stageCol = stageHost.parentElement;
    let resultsMount = document.getElementById("static-manual-results");
    if (!resultsMount && stageCol) {
      resultsMount = document.createElement("div");
      resultsMount.id = "static-manual-results";
      stageCol.appendChild(resultsMount);
    }

    const params = new URLSearchParams(window.location.search);
    const linkedUid = params.get("target_uid") || "";

    // Helper: check if form values match a known feature dict within rounding tolerance
    const readInputsRaw = () => {
      const vals = {};
      document.querySelectorAll(".feature-input[data-feature-name]").forEach((inp) => {
        const k = inp.getAttribute("data-feature-name");
        const s = inp.value.trim();
        vals[k] = s === "" ? null : Number(s);
      });
      return vals;
    };

    const featuresMatch = (a, b, order) => {
      for (const f of order) {
        const va = a[f];
        const vb = b[f];
        if (va == null && vb == null) continue;
        if (va == null || vb == null) return false;
        if (!Number.isFinite(va) || !Number.isFinite(vb)) return false;
        const tol = Math.max(1e-3, Math.abs(vb) * 0.002);
        if (Math.abs(va - vb) > tol) return false;
      }
      return true;
    };

    const getSelectedModels = () =>
      Array.from(document.querySelectorAll("input[name='models']:checked")).map((b) => b.value);

    const getOperatingMode = () =>
      (document.querySelector("select[name='operating_mode']")?.value || "balanced").toLowerCase();

    // Preload small presets bundle silently
    const presetsPromise = fetchJson("/static/data/presets_static.json").catch(() => null);

    manualForm.addEventListener(
      "submit",
      async (ev) => {
        const selected = getSelectedModels();
        if (selected.length === 0) return; // let manual_page.js empty-model guard handle it
        ev.preventDefault();

        const mode = getOperatingMode();
        const formVals = readInputsRaw();
        const data = await presetsPromise;
        if (!data) {
          resultsMount.innerHTML = noticeBoxHtml(
            "Mode Statis",
            "Data pratinjau belum termuat",
            "Gagal memuat bundel data statis. Muat ulang halaman dan coba lagi."
          );
          return;
        }

        const order = data.feature_order;

        // 1) Check against the 4 known presets
        let matchedPreset = null;
        for (const p of Object.values(data.presets)) {
          if (featuresMatch(formVals, p.features, order)) {
            matchedPreset = p;
            break;
          }
        }

        if (matchedPreset) {
          const probMap = {};
          selected.forEach((m) => {
            if (matchedPreset.probs[m] !== undefined) probMap[m] = matchedPreset.probs[m];
          });
          const cons = summarizeConsensus(probMap, mode, data.thresholds, data.gbdt_priority);
          resultsMount.innerHTML = renderManualPredictionSuite(
            cons,
            matchedPreset.ood,
            matchedPreset.physics_warnings,
            matchedPreset.explanation,
            mode,
            `Pre-computed · ${matchedPreset.name}`
          );
          resultsMount.scrollIntoView({ behavior: "smooth", block: "start" });
          return;
        }

        // 2) Check against loaded catalog object (if navigated from /search or matches any NASA row)
        if (linkedUid || params.get("target_label")) {
          try {
            const cat = await fetchJson("/static/data/catalog_static.json");
            let row = null;
            const labelStem = (params.get("target_label") || "").split("(")[0].trim();
            if (linkedUid) {
              row = cat.rows.find((r) => r[0] === linkedUid) || null;
            }
            if (!row && labelStem) {
              row = cat.rows.find((r) => r[0] === labelStem) || null;
            }
            if (row) {
              const rowFeatObj = {};
              order.forEach((f, idx) => {
                rowFeatObj[f] = row[9][idx];
              });
              if (featuresMatch(formVals, rowFeatObj, order)) {
                const probMap = {};
                cat.models.forEach((m, idx) => {
                  if (selected.includes(m)) probMap[m] = row[10][idx];
                });
                const cons = summarizeConsensus(probMap, mode, cat.thresholds, cat.gbdt_priority);
                const ood = {
                  status: cat.ood_statuses[row[11]],
                  distance: row[12],
                  p95_threshold: cat.ood_p95,
                  p99_threshold: cat.ood_p99,
                  flags: row[13] || [],
                };
                const physWarns = evaluatePhysicsWarnings(rowFeatObj);
                const expl = {
                  model: "CatBoost",
                  method: "Exact TreeSHAP (log-odds · pre-computed)",
                  concepts: buildShapConceptsFromPairs(row[14], cat.concepts),
                };
                resultsMount.innerHTML = renderManualPredictionSuite(
                  cons,
                  ood,
                  physWarns,
                  expl,
                  mode,
                  `Arsip NASA · ${row[0]}`
                );
                resultsMount.scrollIntoView({ behavior: "smooth", block: "start" });
                return;
              }
            }
          } catch (_) {
            // Fall through to honest static notice
          }
        }

        // 3) Brand-new custom parameters -> honest, calm static-mode notice
        resultsMount.innerHTML = noticeBoxHtml(
          "Mode Pratinjau Statis · Input Kustom",
          "Layanan Inferensi Input Baru Sedang Tidak Dibuka",
          `Versi web ini berjalan secara statis tanpa server backend Python, sehingga klasifikasi 7 model &amp; SHAP untuk <strong>kombinasi parameter baru/kustom</strong> sedang tidak dibuka. <br class="hidden sm:inline" />Simulasi <strong>Orbit Semi 3D</strong> dan <strong>Kurva Cahaya Sintetis</strong> di atas tetap aktif 100% secara <em>real-time</em> untuk seluruh perubahan parameter Anda. Untuk melihat hasil prediksi 7 model + SHAP terverifikasi, pilih salah satu dari <strong>4 preset NASA</strong> di bilah atas atau muat salah satu dari <strong>19.073 objek katalog</strong> melalui halaman <a href="/search" class="text-[#dfb255] underline underline-offset-4 hover:text-[#ebc572]">Cari Target</a>.`
        );
        resultsMount.scrollIntoView({ behavior: "smooth", block: "nearest" });
      },
      true
    );
  }

  /* ===================================================================== *
   *  2. /search STATIC CONTROLLER (All 19,073 NASA objects client-side)    *
   * ===================================================================== */
  function initStaticSearch() {
    const queryInput = document.getElementById("query");
    const form = queryInput ? queryInput.closest("form") : null;
    if (!queryInput || !form) return;

    const pageContainer = form.closest("section")?.parentElement;
    if (!pageContainer) return;

    // Hide static empty-state prompt once results render
    const emptySection = Array.from(pageContainer.querySelectorAll("section")).find((s) =>
      s.textContent.includes("Penelusuran Arsip")
    );

    let mount = document.getElementById("static-search-results");
    if (!mount) {
      mount = document.createElement("div");
      mount.id = "static-search-results";
      if (emptySection) pageContainer.insertBefore(mount, emptySection);
      else pageContainer.appendChild(mount);
    }

    const dsSelect = document.getElementById("dataset_key");
    const modeSelect = document.getElementById("operating_mode");
    const getModels = () => {
      const checked = Array.from(form.querySelectorAll("input[name='models']:checked")).map((b) => b.value);
      return checked.length ? checked : Array.from(form.querySelectorAll("input[name='models']")).map((b) => b.value);
    };

    const runClientSearch = async (q, dkey, mode, selectedModels, pushUrl) => {
      const trimmed = String(q || "").trim();
      if (!trimmed) return;

      queryInput.value = trimmed;
      if (dsSelect && dkey) dsSelect.value = dkey;
      if (modeSelect && mode) modeSelect.value = mode;

      if (emptySection) emptySection.classList.add("hidden");
      mount.innerHTML = `<div class="mt-10 flex items-center gap-3 text-sm text-[#8ea5c4]"><span class="obs-spinner text-[#dfb255]"></span><span>Memuat indeks 19.073 objek NASA...</span></div>`;

      if (pushUrl) {
        const u = new URL(window.location.href);
        u.searchParams.set("q", trimmed);
        u.searchParams.set("dataset", dkey);
        u.searchParams.set("mode", mode);
        window.history.replaceState(null, "", u.pathname + u.search);
      }

      try {
        const cat = await fetchJson("/static/data/catalog_static.json");
        const { indices, mode: matchMode } = searchCatalog(cat, trimmed, dkey, 12);
        if (!indices.length) {
          mount.innerHTML = `
            <div class="mt-10 border-l-2 border-[#7db2f0] bg-[#0f2344]/60 pl-4 pr-4 py-3.5 rounded-r-lg text-sm text-[#dceafb]">
              Target <code class="font-mono text-white">${esc(trimmed)}</code> tidak ditemukan pada cakupan katalog yang dipilih. Coba pilih <strong>All Missions Unified</strong> atau nama seperti <code class="font-mono">Kepler-22 b</code>, <code class="font-mono">TOI 700</code>, <code class="font-mono">KOI 752</code>, atau <code class="font-mono">K2-18 b</code>.
            </div>`;
          return;
        }

        const spotRow = cat.rows[indices[0]];
        const mission = cat.missions[spotRow[1]];
        const disp = cat.dispositions[spotRow[2]];
        const altList = spotRow[3] ? spotRow[3].split("|").map((s) => s.trim()).filter(Boolean) : [];
        const crossList = spotRow[8]
          ? spotRow[8]
              .split("|")
              .map((s) => s.trim())
              .filter(Boolean)
              .map((pair) => {
                const [cm, cid] = pair.includes(":") ? pair.split(":", 2) : ["NASA", pair];
                return { mission: cm, id: cid };
              })
          : [];

        const featObj = {};
        const missingList = [];
        const manualUrl = new URL("/manual", window.location.origin);
        manualUrl.searchParams.set("dataset", dkey);
        manualUrl.searchParams.set("mode", mode);
        manualUrl.searchParams.set("target_uid", spotRow[0]);
        manualUrl.searchParams.set(
          "target_label",
          spotRow[0] + (altList.length ? ` (${altList[0]})` : "")
        );
        selectedModels.forEach((m) => manualUrl.searchParams.append("models", m));

        cat.feature_order.forEach((fname, i) => {
          const val = spotRow[9][i];
          featObj[fname] = val;
          if (val == null) missingList.push(fname);
          else manualUrl.searchParams.set(`feature_${fname}`, String(val));
        });
        if (missingList.length) {
          manualUrl.searchParams.set("missing_features", missingList.join(","));
        }

        const probMap = {};
        cat.models.forEach((m, i) => {
          if (selectedModels.includes(m)) probMap[m] = spotRow[10][i];
        });
        const cons = summarizeConsensus(probMap, mode, cat.thresholds, cat.gbdt_priority);
        const oodStatus = cat.ood_statuses[spotRow[11]];
        const oodFlags = spotRow[13] || [];
        const physWarns = evaluatePhysicsWarnings(featObj);
        const shapConcepts = buildShapConceptsFromPairs(spotRow[14], cat.concepts);

        const dispCls =
          disp === "CONFIRMED"
            ? "bg-emerald-500/15 text-emerald-300"
            : disp === "CANDIDATE"
            ? "bg-amber-500/15 text-amber-300"
            : "bg-red-500/15 text-red-300";
        const isConf = cons.verdict === "confirmed";

        const featGroupsHtml = FEATURE_GROUPS.map(([gTitle, gCol, gKeys]) => {
          const cards = gKeys
            .map((key) => {
              const [fTitle, fUnit] = FEATURE_META[key] || [key, ""];
              const val = featObj[key];
              const isMissing = val == null;
              const { pct, median } = isMissing
                ? { pct: 0, median: null }
                : lookupPercentile(cat.quantiles, dkey, key, val);
              return `
                <div class="space-y-1.5">
                  <div class="flex justify-between items-baseline text-xs gap-2">
                    <span class="font-medium text-slate-200" title="${esc(key)}">${esc(fTitle)}</span>
                    <span class="font-mono text-white font-semibold shrink-0">
                      ${
                        isMissing
                          ? `<em class="text-[#dfb255] font-normal">NaN (imputed)</em>`
                          : `${esc(fmtCompact(val))}<span class="obs-unit">${esc(fUnit)}</span>`
                      }
                    </span>
                  </div>
                  ${
                    !isMissing
                      ? `<div class="w-full h-1.5 bg-slate-800/90 rounded-full overflow-hidden">
                           <div class="h-full bg-[#7db2f0] rounded-full" style="width: ${pct}%;"></div>
                         </div>
                         <div class="flex justify-between text-xs font-mono text-[#8ea5c4]">
                           <span>P${pct}%</span>
                           <span>Median ${esc(fmtCompact(median))}</span>
                         </div>`
                      : ""
                  }
                </div>`;
            })
            .join("");
          return `<div class="space-y-4"><h4 class="obs-eyebrow ${gCol}">${esc(gTitle)}</h4><div class="grid gap-x-8 gap-y-5 sm:grid-cols-2">${cards}</div></div>`;
        }).join("");

        const otherMatchesHtml =
          indices.length > 1
            ? `
              <section class="mt-16 space-y-4">
                ${rulerHtml("§ 04.2 | Kecocokan lain", `${indices.length} target`)}
                <h3 class="text-lg font-bold text-white font-display">Kecocokan Lainnya (${indices.length} target ditemukan)</h3>
                <div class="overflow-x-auto">
                  <table class="w-full text-xs sm:text-sm text-left text-slate-200">
                    <thead class="text-xs uppercase tracking-[0.06em] text-[#8ea5c4] border-b border-[#94b8e8]/15">
                      <tr>
                        <th class="px-3 py-3 font-medium">Target ID</th>
                        <th class="px-3 py-3 font-medium">Misi</th>
                        <th class="px-3 py-3 font-medium">Status NASA</th>
                        <th class="px-3 py-3 font-medium text-right">Konsensus</th>
                        <th class="px-3 py-3 font-medium text-right">Aksi</th>
                      </tr>
                    </thead>
                    <tbody class="divide-y divide-[#94b8e8]/10">
                      ${indices
                        .map((idx) => {
                          const r = cat.rows[idx];
                          const pm = {};
                          cat.models.forEach((m, j) => {
                            if (selectedModels.includes(m)) pm[m] = r[10][j];
                          });
                          const rc = summarizeConsensus(pm, mode, cat.thresholds, cat.gbdt_priority);
                          const rAlt = r[3] ? r[3].split("|")[0].trim() : "";
                          return `
                            <tr class="hover:bg-white/[0.025]">
                              <td class="px-3 py-3 font-mono font-semibold text-[#eaf0f8]">${esc(r[0])}${
                            rAlt ? ` <span class="text-xs font-sans font-normal text-[#8ea5c4] ml-1">${esc(rAlt)}</span>` : ""
                          }</td>
                              <td class="px-3 py-3 font-mono text-xs text-[#7db2f0]">${esc(cat.missions[r[1]])}</td>
                              <td class="px-3 py-3 font-mono text-xs text-[#b8c8df]">${esc(cat.dispositions[r[2]])}</td>
                              <td class="px-3 py-3 font-mono text-right font-semibold ${
                                rc.verdict === "confirmed" ? "text-[#58c295]" : "text-[#e06f78]"
                              }">${(rc.consensus_probability * 100).toFixed(1)}%</td>
                              <td class="px-3 py-3 text-right">
                                <a href="/search?q=${encodeURIComponent(r[0])}&dataset=${encodeURIComponent(dkey)}&mode=${encodeURIComponent(mode)}"
                                   data-static-search-pick="${esc(r[0])}"
                                   class="text-xs font-medium text-[#dfb255] hover:text-[#ebc572]">Lihat &rarr;</a>
                              </td>
                            </tr>`;
                        })
                        .join("")}
                    </tbody>
                  </table>
                </div>
              </section>`
            : "";

        mount.innerHTML = `
          <div class="mt-14">${rulerHtml("§ 04.1 | Dosir kandidat", `${mission} · ${spotRow[0]}`)}</div>
          <article class="space-y-10">
            <div class="flex flex-col lg:flex-row lg:items-start lg:justify-between gap-8 pb-8 border-b border-slate-800/80">
              <div class="space-y-3">
                <div class="flex flex-wrap items-center gap-3 text-xs font-mono">
                  <span class="px-2.5 py-0.5 rounded-full font-semibold bg-sky-500/15 text-sky-300">${esc(mission)}</span>
                  <span class="px-2.5 py-0.5 rounded-full font-semibold ${dispCls}">NASA: ${esc(disp)}</span>
                  <span class="text-slate-400">Match: ${esc(matchMode)}</span>
                </div>
                <h2 class="text-3xl sm:text-4xl font-bold text-white font-display-hero pt-1">
                  ${esc(spotRow[0])}
                  ${altList.length ? `<span class="text-lg sm:text-xl font-normal text-sky-300/90 ml-2">${esc(altList[0])}</span>` : ""}
                </h2>
                <div class="flex flex-wrap gap-x-5 gap-y-1 text-xs font-mono text-slate-400">
                  <span>Host <strong class="text-slate-200 font-medium">${esc(spotRow[4] || "-")}</strong></span>
                  <span>Group <strong class="text-slate-200 font-medium">${esc(spotRow[5] || "-")}</strong></span>
                  ${
                    spotRow[6] != null && spotRow[7] != null
                      ? `<span>RA/Dec <strong class="text-slate-200 font-medium">${spotRow[6]}&deg;, ${spotRow[7]}&deg;</strong></span>`
                      : ""
                  }
                </div>
                ${altList.length > 1 ? `<p class="text-xs text-slate-400">Alias: ${esc(altList.join(" · "))}</p>` : ""}
                ${
                  crossList.length
                    ? `<div class="pt-1.5 flex flex-wrap items-center gap-x-3 gap-y-1.5 text-xs">
                         <span class="text-amber-300 font-medium">Diamati pula oleh misi lain pada bintang yang sama:</span>
                         ${crossList
                           .map(
                             (cl) =>
                               `<a href="/search?q=${encodeURIComponent(cl.id)}&dataset=all&mode=${encodeURIComponent(mode)}"
                                   data-static-search-pick="${esc(cl.id)}"
                                   class="font-mono text-amber-200 hover:text-amber-100 underline decoration-amber-400/50 underline-offset-4 transition">${esc(
                                     cl.mission
                                   )}: ${esc(cl.id)} &rarr;</a>`
                           )
                           .join("")}
                       </div>`
                    : ""
                }
                <div class="pt-3">
                  <a href="${esc(manualUrl.pathname + manualUrl.search)}" class="obs-btn-secondary rounded-lg px-4 py-2.5 text-xs">
                    <span>Muat &amp; Eksperimen Parameter di Manual Lab</span>
                    <span aria-hidden="true" class="text-[#dfb255]">&rarr;</span>
                  </a>
                </div>
              </div>

              <div class="pt-7 border-t border-slate-800/80 lg:pt-0 lg:border-t-0 lg:border-l lg:pl-8 sm:min-w-[260px] space-y-2.5">
                <span class="obs-eyebrow text-slate-400">Konsensus ExoPlanTropy</span>
                <div class="flex items-baseline gap-3">
                  <span class="text-4xl font-bold text-white font-mono num-tabular leading-none">${(cons.consensus_probability * 100).toFixed(1)}%</span>
                  <span class="px-2.5 py-0.5 rounded-full text-xs font-semibold tracking-wide ${
                    isConf ? "bg-[#58c295]/15 text-[#58c295]" : "bg-[#e06f78]/15 text-[#e06f78]"
                  }">${esc(cons.verdict)}</span>
                </div>
                <div class="w-full h-1.5 bg-slate-800 rounded-full overflow-hidden">
                  <div class="h-full rounded-full ${isConf ? "bg-emerald-400" : "bg-red-400"}" style="width: ${(cons.consensus_probability * 100).toFixed(1)}%;"></div>
                </div>
                <p class="text-xs text-slate-300 pt-1">
                  ${esc(cons.agreement_level)} <span class="font-mono text-slate-400">(&sigma;=${cons.std_spread.toFixed(3)})</span>
                </p>
                <p class="text-xs font-mono text-slate-400">
                  Voting ${cons.votes_confirmed}/${cons.total_models} &middot; OOD <strong class="text-slate-200">${esc(oodStatus)}</strong>
                </p>
              </div>
            </div>

            ${
              oodFlags.length || physWarns.length
                ? `<div class="space-y-2">
                    ${oodFlags
                      .map(
                        (fl) =>
                          `<p class="text-xs text-[#f2dfb4] border-l-2 border-[#dfb255] pl-4 py-1 leading-relaxed"><strong class="font-mono text-[#dfb255]">[OOD]</strong> ${esc(fl)}</p>`
                      )
                      .join("")}
                    ${physWarns
                      .map(
                        (pw) =>
                          `<p class="text-xs text-[#f9dfe2] border-l-2 border-[#e06f78] pl-4 py-1 leading-relaxed"><strong class="font-mono text-[#e06f78]">[${esc(
                            pw.code
                          )}]</strong> ${esc(pw.message)}</p>`
                      )
                      .join("")}
                  </div>`
                : ""
            }

            <div id="search-transit-instrument"></div>

            <div class="pt-10 border-t border-slate-800/80 grid gap-12 lg:grid-cols-12">
              <div class="lg:col-span-7 space-y-9">
                <h3 class="obs-eyebrow text-sky-400 font-semibold">Profil 10 Parameter &amp; Posisi Persentil Katalog</h3>
                ${featGroupsHtml}
              </div>

              <div class="lg:col-span-5 pt-10 border-t border-slate-800/75 lg:pt-0 lg:border-t-0 lg:border-l lg:pl-10 space-y-10">
                <div class="space-y-4">
                  <div>
                    <h3 class="obs-eyebrow text-sky-400 font-semibold">Alasan Prediksi (SHAP Lokal)</h3>
                    <p class="text-xs text-slate-400 mt-1">CatBoost &middot; Exact TreeSHAP (log-odds · pre-computed)</p>
                  </div>
                  <div class="space-y-3.5">
                    ${shapConcepts
                      .map(
                        (item) => `
                        <div class="space-y-1.5">
                          <div class="flex justify-between text-xs gap-2">
                            <span class="text-slate-200">${esc(item.concept)}</span>
                            <span class="font-mono font-semibold ${item.direction === "confirmed" ? "text-emerald-300" : "text-red-300"}">
                              ${item.impact >= 0 ? "+" : ""}${Number(item.impact).toFixed(3)}
                            </span>
                          </div>
                          <div class="w-full h-1.5 bg-slate-800/90 rounded-full overflow-hidden">
                            <div class="h-full rounded-full ${item.direction === "confirmed" ? "bg-emerald-400" : "bg-red-400"}" style="width: ${item.bar_pct}%;"></div>
                          </div>
                        </div>`
                      )
                      .join("")}
                  </div>
                </div>

                <div class="pt-8 border-t border-slate-800/75 space-y-4">
                  <h3 class="obs-eyebrow text-sky-400 font-semibold">Skor Per Model</h3>
                  <div class="space-y-3 text-xs">
                    ${cons.per_model
                      .map(
                        (pm) => `
                        <div class="flex items-center justify-between gap-3">
                          <span class="text-slate-200 w-36 truncate">${esc(pm.model)}</span>
                          <div class="flex-1 h-1.5 bg-slate-800 rounded-full overflow-hidden">
                            <div class="h-full rounded-full ${pm.label === "confirmed" ? "bg-emerald-400" : "bg-red-400"}" style="width: ${(pm.probability * 100).toFixed(1)}%;"></div>
                          </div>
                          <span class="font-mono text-white w-12 text-right">${(pm.probability * 100).toFixed(1)}%</span>
                        </div>`
                      )
                      .join("")}
                  </div>
                </div>
              </div>
            </div>
          </article>
          ${otherMatchesHtml}
        `;

        // Mount live Semi-3D Transit Observatory inside spotlight!
        if (activeSearchInstrument && typeof activeSearchInstrument.destroy === "function") {
          activeSearchInstrument.destroy();
          activeSearchInstrument = null;
        }
        const instRoot = document.getElementById("search-transit-instrument");
        if (instRoot && window.ExoTransitInstrument) {
          const cleanFeatures = {};
          cat.feature_order.forEach((f) => {
            if (featObj[f] != null) cleanFeatures[f] = featObj[f];
          });
          activeSearchInstrument = window.ExoTransitInstrument.mount(instRoot, cleanFeatures, {
            title: `Profil Fisik Orbit & Kurva Cahaya Sintetis | ${spotRow[0]}${altList.length ? ` (${altList[0]})` : ""}`,
            compact: true,
          });
        }

        // Bind quick in-page clicks for cross-links & additional matches
        mount.querySelectorAll("[data-static-search-pick]").forEach((a) => {
          a.addEventListener("click", (e) => {
            e.preventDefault();
            const targetQ = a.getAttribute("data-static-search-pick");
            runClientSearch(targetQ, "all", mode, getModels(), true);
            window.scrollTo({ top: 0, behavior: "smooth" });
          });
        });
      } catch (err) {
        mount.innerHTML = noticeBoxHtml("Kesalahan Memuat Katalog", "Gagal memuat data katalog statis", esc(err.message));
      }
    };

    form.addEventListener(
      "submit",
      (ev) => {
        ev.preventDefault();
        runClientSearch(queryInput.value, dsSelect?.value || "all", modeSelect?.value || "balanced", getModels(), true);
      },
      true
    );

    // Intercept quick sample links on /search so they don't do a full page reload
    form.querySelectorAll("a[href*='/search']").forEach((a) => {
      a.addEventListener("click", (ev) => {
        const u = new URL(a.href, window.location.origin);
        const sq = u.searchParams.get("q");
        if (!sq) return;
        ev.preventDefault();
        runClientSearch(sq, u.searchParams.get("dataset") || "all", modeSelect?.value || "balanced", getModels(), true);
      });
    });

    // Auto-run search if URL has ?q=... (e.g. from Home hero query bar!)
    const urlParams = new URLSearchParams(window.location.search);
    const initialQ = urlParams.get("q");
    if (initialQ) {
      runClientSearch(
        initialQ,
        urlParams.get("dataset") || "all",
        urlParams.get("mode") || "balanced",
        getModels(),
        false
      );
    }
  }

  /* ===================================================================== *
   *  3. /batch STATIC CONTROLLER (Bundled NASA catalogs + CSV disabled)    *
   * ===================================================================== */
  function initStaticBatch() {
    const fileInput = document.getElementById("data_file");
    const form = fileInput ? fileInput.closest("form") : null;
    if (!fileInput || !form) return;

    // 1. Honor ?dataset=kepler|tess|k2|all from Home Tufte Spectrum Bar links
    const dsSelect = document.getElementById("dataset_key");
    const urlDs = new URLSearchParams(window.location.search).get("dataset");
    if (dsSelect && urlDs && Array.from(dsSelect.options).some((o) => o.value === urlDs)) {
      dsSelect.value = urlDs;
    }

    // 2. Gracefully mark CSV upload as unavailable in static mode
    const uploadRadio = form.querySelector("input[name='data_source'][value='upload']");
    const bundledRadio = form.querySelector("input[name='data_source'][value='bundled']");
    if (bundledRadio) bundledRadio.checked = true;
    if (uploadRadio) {
      uploadRadio.disabled = true;
      const lbl = uploadRadio.closest("label");
      if (lbl) {
        lbl.classList.add("opacity-50", "cursor-not-allowed");
        lbl.title = "Layanan unggah CSV baru tidak dibuka pada mode statis";
      }
    }
    fileInput.disabled = true;
    const dropzone = form.querySelector("[data-dropzone]");
    if (dropzone) {
      dropzone.classList.remove("cursor-pointer");
      dropzone.classList.add("opacity-75", "cursor-not-allowed");
      dropzone.style.borderColor = "rgba(223, 178, 85, 0.35)";
      dropzone.innerHTML = `
        <div class="space-y-1.5 py-1">
          <span class="obs-eyebrow text-[#dfb255] block">Mode Statis · Unggah CSV Tidak Aktif</span>
          <p class="text-xs sm:text-[13px] text-[#b8c8df] max-w-xl mx-auto leading-relaxed">
            Layanan inferensi berkas CSV baru sedang tidak dibuka pada deployment statis (Vercel). Seluruh <strong class="text-[#eaf0f8] font-medium">katalog NASA bawaan</strong> (All, Kepler, K2, TESS &amp; filter <code class="text-sky-300">CANDIDATE</code>) tetap dapat dijalankan dan diekspor ke CSV secara penuh.
          </p>
        </div>`;
    }
    const depthSel = document.getElementById("depth_unit_mode");
    if (depthSel) {
      depthSel.disabled = true;
      depthSel.classList.add("opacity-50", "cursor-not-allowed");
    }

    const pageContainer = form.closest("section")?.parentElement;
    const emptyGuide = Array.from(pageContainer.querySelectorAll("section")).find((s) =>
      s.textContent.includes("Belum ada hasil batch")
    );
    const guideRuler = emptyGuide?.previousElementSibling?.querySelector(".obs-ruler")
      ? emptyGuide.previousElementSibling
      : null;

    let resultsMount = document.getElementById("static-batch-results");
    if (!resultsMount) {
      resultsMount = document.createElement("div");
      resultsMount.id = "static-batch-results";
      const anchor = guideRuler || emptyGuide;
      if (anchor) pageContainer.insertBefore(resultsMount, anchor);
      else pageContainer.appendChild(resultsMount);
    }

    let lastExportPayload = null;

    form.addEventListener(
      "submit",
      async (ev) => {
        ev.preventDefault();
        const dkey = dsSelect?.value || "all";
        const mode = document.getElementById("operating_mode")?.value || "balanced";
        const topKRaw = Number(document.getElementById("top_k")?.value || 15);
        const topK = topKRaw > 0 ? Math.min(250, topKRaw) : 250;
        const candOnly = Boolean(form.querySelector("input[name='candidates_only']")?.checked);
        const checkedModels = Array.from(form.querySelectorAll("input[name='models']:checked")).map((b) => b.value);
        const selectedModels = checkedModels.length
          ? checkedModels
          : Array.from(form.querySelectorAll("input[name='models']")).map((b) => b.value);

        if (emptyGuide) emptyGuide.classList.add("hidden");
        if (guideRuler) guideRuler.classList.add("hidden");
        resultsMount.innerHTML = `<div class="mt-10 flex items-center gap-3 text-sm text-[#8ea5c4]"><span class="obs-spinner text-[#dfb255]"></span><span>Memuat hasil pre-computed katalog NASA...</span></div>`;

        try {
          const batch = await fetchJson("/static/data/batch_static.json");
          const bucketKey = `${dkey}_${candOnly ? "cand" : "all"}`;
          const bucket = batch.datasets[bucketKey];
          if (!bucket) throw new Error("Cakupan katalog tidak ditemukan.");

          const modelIndices = selectedModels
            .map((m) => [m, batch.models.indexOf(m)])
            .filter(([, idx]) => idx >= 0);

          const computed = bucket.rows.map((r) => {
            const probMap = {};
            modelIndices.forEach(([m, idx]) => {
              probMap[m] = r[7][idx];
            });
            const cons = summarizeConsensus(probMap, mode, batch.thresholds, batch.gbdt_priority);
            return {
              unified_id: r[0],
              mission: r[1],
              disposition: r[2],
              star_group_id: r[3],
              ood_status: r[4],
              ood_distance: r[5],
              ood_flags: r[6],
              consensus_probability: cons.consensus_probability,
              consensus_label: cons.verdict,
              std_spread: cons.std_spread,
              agreement: cons.agreement_code,
              votes_confirmed: cons.votes_confirmed,
              total_models: cons.total_models,
              per_model: cons.per_model,
            };
          });

          computed.sort((a, b) => b.consensus_probability - a.consensus_probability);
          computed.forEach((row, i) => {
            row.rank = i + 1;
          });

          // If all 7 models are selected, use exact full-dataset totals; otherwise show top-250 subset totals
          const allModelsSelected = selectedModels.length === batch.models.length;
          const fullTotals = bucket.mode_totals[mode];
          const stats = allModelsSelected
            ? {
                total: fullTotals.total,
                confirmed: fullTotals.confirmed,
                fp: fullTotals.fp,
                disagreement: fullTotals.disagreement,
                ood: fullTotals.ood,
              }
            : {
                total: computed.length,
                confirmed: computed.filter((r) => r.consensus_label === "confirmed").length,
                fp: computed.filter((r) => r.consensus_label !== "confirmed").length,
                disagreement: computed.filter((r) => r.agreement === "low").length,
                ood: computed.filter((r) => r.ood_status === "ood").length,
              };

          const displayRows = computed.slice(0, topK);
          const thUsed = batch.thresholds[mode]?.ensemble ?? 0.5;
          lastExportPayload = { dkey, candOnly, mode, rows: computed, models: selectedModels };

          const tbodyHtml = displayRows
            .map((row) => {
              const isConf = row.consensus_label === "confirmed";
              const agCls =
                row.agreement === "high"
                  ? "text-emerald-300"
                  : row.agreement === "medium"
                  ? "text-amber-300"
                  : "text-red-300";
              const oodCls =
                row.ood_status === "in_distribution"
                  ? "text-emerald-300"
                  : row.ood_status === "borderline"
                  ? "text-amber-300"
                  : "text-purple-300";
              const detailId = `static-batch-det-${row.rank}`;
              const searchKey = `${row.unified_id} ${row.mission} ${row.disposition} ${row.star_group_id}`.toLowerCase();
              return `
                <tr class="batch-row hover:bg-white/[0.025] transition-colors"
                    data-sort-row
                    data-val-rank="${row.rank}"
                    data-val-id="${esc(row.unified_id)}"
                    data-val-mission="${esc(row.mission)}"
                    data-val-nasa="${esc(row.disposition)}"
                    data-val-prob="${row.consensus_probability.toFixed(6)}"
                    data-val-verdict="${esc(row.consensus_label)}"
                    data-val-spread="${row.std_spread.toFixed(6)}"
                    data-val-votes="${row.votes_confirmed}"
                    data-val-ood="${row.ood_distance.toFixed(4)}"
                    data-search="${esc(searchKey)}"
                    data-agreement="${esc(row.agreement)}"
                    data-ood="${esc(row.ood_status)}"
                    data-detail-row="${detailId}">
                  <td class="px-3 py-3 font-mono text-xs text-[#8ea5c4]">#${row.rank}</td>
                  <td class="px-3 py-3 font-mono font-semibold text-[#eaf0f8]">
                    <a href="/search?q=${encodeURIComponent(row.unified_id)}&dataset=all&mode=${encodeURIComponent(
                mode
              )}" class="hover:text-[#dfb255] transition-colors">${esc(row.unified_id)}</a>
                  </td>
                  <td class="px-3 py-3 font-mono text-xs text-[#7db2f0]">${esc(row.mission)}</td>
                  <td class="px-3 py-3 font-mono text-xs text-[#b8c8df]">${esc(row.disposition)}</td>
                  <td class="px-3 py-3 font-mono font-semibold ${isConf ? "text-[#58c295]" : "text-[#e06f78]"}">
                    ${(row.consensus_probability * 100).toFixed(1)}%
                  </td>
                  <td class="px-3 py-3">
                    <span class="px-2 py-0.5 rounded-full text-xs font-mono font-semibold ${
                      isConf ? "bg-[#58c295]/15 text-[#58c295]" : "bg-[#e06f78]/15 text-[#e06f78]"
                    }">${esc(row.consensus_label)}</span>
                  </td>
                  <td class="px-3 py-3 font-mono text-xs ${agCls}">${esc(row.agreement)} (&sigma;=${row.std_spread.toFixed(
                3
              )})</td>
                  <td class="px-3 py-3 font-mono text-xs text-[#b8c8df]">${row.votes_confirmed}/${row.total_models}</td>
                  <td class="px-3 py-3 font-mono text-xs ${oodCls}">${esc(row.ood_status)}</td>
                  <td class="px-3 py-3 text-right">
                    <button type="button" data-toggle-detail="${detailId}" class="text-xs font-medium text-[#7db2f0] hover:text-[#dfb255]">Rincian</button>
                  </td>
                </tr>
                <tr id="${detailId}" class="hidden bg-[#040812]/80">
                  <td colspan="10" class="px-4 py-3.5">
                    <div class="flex flex-wrap items-center gap-x-5 gap-y-2 text-xs">
                      <span class="obs-eyebrow text-slate-400">Perbandingan Probabilitas</span>
                      ${row.per_model
                        .map(
                          (pm) =>
                            `<span class="font-mono text-[#b8c8df]">${esc(pm.model)}: <strong class="${
                              pm.label === "confirmed" ? "text-[#58c295]" : "text-[#e06f78]"
                            }">${(pm.probability * 100).toFixed(1)}%</strong></span>`
                        )
                        .join("")}
                      ${
                        row.ood_flags
                          ? `<span class="w-full text-xs text-purple-300 pt-1">Catatan OOD: ${esc(row.ood_flags)}</span>`
                          : ""
                      }
                    </div>
                  </td>
                </tr>`;
            })
            .join("");

          resultsMount.innerHTML = `
            <section class="mt-14" aria-label="Ringkasan hasil batch">
              ${rulerHtml("§ 03.1 | Ringkasan hasil", `Ambang ${thUsed.toFixed(3)}`)}
              <div class="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-x-8 gap-y-6">
                <div>
                  <span class="block obs-eyebrow text-[#8ea5c4]">Total Dinilai</span>
                  <p class="text-2xl sm:text-3xl font-bold text-[#eaf0f8] font-mono num-tabular mt-1.5">${fmtInt(stats.total)}</p>
                </div>
                <div>
                  <span class="block obs-eyebrow text-[#58c295]">Prediksi Confirmed</span>
                  <p class="text-2xl sm:text-3xl font-bold text-[#58c295] font-mono num-tabular mt-1.5">${fmtInt(stats.confirmed)}</p>
                </div>
                <div>
                  <span class="block obs-eyebrow text-[#e06f78]">Prediksi False Pos.</span>
                  <p class="text-2xl sm:text-3xl font-bold text-[#e06f78] font-mono num-tabular mt-1.5">${fmtInt(stats.fp)}</p>
                </div>
                <div>
                  <span class="block obs-eyebrow text-[#dfb255]">Disagreement (&sigma;&gt;0.14)</span>
                  <p class="text-2xl sm:text-3xl font-bold text-[#dfb255] font-mono num-tabular mt-1.5">${fmtInt(stats.disagreement)}</p>
                </div>
                <div>
                  <span class="block obs-eyebrow text-[#dfb255]">Peringatan OOD</span>
                  <p class="text-2xl sm:text-3xl font-bold text-[#dfb255] font-mono num-tabular mt-1.5">${fmtInt(stats.ood)}</p>
                </div>
              </div>
              ${
                !allModelsSelected
                  ? `<p class="text-xs text-[#8ea5c4] mt-4">Catatan mode statis: karena subset model (${selectedModels.length}/${batch.models.length}) dipilih, ringkasan dihitung atas 250 kandidat teratas yang telah di-precompute.</p>`
                  : ""
              }
            </section>

            <section class="mt-14 space-y-5">
              ${rulerHtml("§ 03.2 | Peringkat konsensus", "Multi-model · OOD · Pre-computed")}
              <div class="flex flex-col lg:flex-row lg:items-end lg:justify-between gap-4">
                <div>
                  <h2 class="text-xl font-bold text-white font-display">Peringkat Konsensus Multi-Model</h2>
                  <p class="text-xs text-slate-400 mt-1.5 leading-relaxed">
                    Menampilkan <span id="static-batch-visible-count" class="font-mono text-sky-300">${displayRows.length}</span> dari ${displayRows.length} peringkat teratas
                    (ambang <span class="font-mono text-slate-300">t=${thUsed.toFixed(3)}</span>). Klik header kolom untuk mengurutkan atau klik ID target untuk dosir lengkap.
                  </p>
                </div>
                <div class="flex flex-wrap items-center gap-2.5">
                  <input id="static-batch-filter" type="search" placeholder="Saring ID / misi..." class="obs-input rounded-lg px-3 py-2 text-xs w-44" />
                  <select id="static-batch-agree" class="obs-input rounded-lg px-3 py-2 text-xs">
                    <option value="">Semua kesepakatan</option>
                    <option value="high">High</option>
                    <option value="medium">Medium</option>
                    <option value="low">Low</option>
                  </select>
                  <select id="static-batch-ood" class="obs-input rounded-lg px-3 py-2 text-xs">
                    <option value="">Semua OOD</option>
                    <option value="in_distribution">In-distribution</option>
                    <option value="borderline">Borderline</option>
                    <option value="ood">OOD</option>
                  </select>
                  <button id="static-batch-download" type="button" class="obs-btn-secondary rounded-lg px-4 py-2 text-xs border-[#58c295]/50 text-[#58c295] hover:text-[#eef3fa]">
                    Unduh CSV (Top 250)
                  </button>
                </div>
              </div>

              <div class="overflow-x-auto border-y border-[#94b8e8]/15">
                <table id="static-batch-table" class="w-full text-xs sm:text-sm text-left text-[#eaf0f8]">
                  <thead class="text-xs uppercase tracking-[0.06em] text-[#8ea5c4] border-b border-[#94b8e8]/15">
                    <tr>
                      <th class="px-3 py-3 font-medium obs-sortable" data-sort-key="rank" data-sort-type="num">Rank</th>
                      <th class="px-3 py-3 font-medium obs-sortable" data-sort-key="id" data-sort-type="str">Target ID</th>
                      <th class="px-3 py-3 font-medium obs-sortable" data-sort-key="mission" data-sort-type="str">Misi</th>
                      <th class="px-3 py-3 font-medium obs-sortable" data-sort-key="nasa" data-sort-type="str">NASA</th>
                      <th class="px-3 py-3 font-medium obs-sortable" data-sort-key="prob" data-sort-type="num">Konsensus</th>
                      <th class="px-3 py-3 font-medium obs-sortable" data-sort-key="verdict" data-sort-type="str">Keputusan</th>
                      <th class="px-3 py-3 font-medium obs-sortable" data-sort-key="spread" data-sort-type="num">Kesepakatan</th>
                      <th class="px-3 py-3 font-medium obs-sortable" data-sort-key="votes" data-sort-type="num">Vote</th>
                      <th class="px-3 py-3 font-medium obs-sortable" data-sort-key="ood" data-sort-type="num">OOD</th>
                      <th class="px-3 py-3 font-medium text-right">Detail</th>
                    </tr>
                  </thead>
                  <tbody class="divide-y divide-[#94b8e8]/10">${tbodyHtml}</tbody>
                </table>
              </div>
            </section>
          `;

          // Wire sortable column headers (preserving paired detail rows)
          const tbl = document.getElementById("static-batch-table");
          if (tbl) {
            const tbody = tbl.querySelector("tbody");
            const ths = Array.from(tbl.querySelectorAll("th.obs-sortable"));
            ths.forEach((th) => {
              th.addEventListener("click", () => {
                const key = th.getAttribute("data-sort-key");
                const type = th.getAttribute("data-sort-type") || "num";
                const nextDir = th.getAttribute("data-sort-dir") === "asc" ? "desc" : "asc";
                ths.forEach((h) => h.removeAttribute("data-sort-dir"));
                th.setAttribute("data-sort-dir", nextDir);
                const sortRows = Array.from(tbody.querySelectorAll("tr[data-sort-row]"));
                sortRows.sort((a, b) => {
                  const ra = a.getAttribute(`data-val-${key}`) || "";
                  const rb = b.getAttribute(`data-val-${key}`) || "";
                  if (type === "num") {
                    const na = Number.parseFloat(ra);
                    const nb = Number.parseFloat(rb);
                    const va = Number.isFinite(na) ? na : -Infinity;
                    const vb = Number.isFinite(nb) ? nb : -Infinity;
                    return nextDir === "asc" ? va - vb : vb - va;
                  }
                  return nextDir === "asc" ? ra.localeCompare(rb) : rb.localeCompare(ra);
                });
                const frag = document.createDocumentFragment();
                sortRows.forEach((r) => {
                  frag.appendChild(r);
                  const detId = r.getAttribute("data-detail-row");
                  if (detId) {
                    const detEl = document.getElementById(detId);
                    if (detEl) frag.appendChild(detEl);
                  }
                });
                tbody.appendChild(frag);
              });
            });
          }

          // Wire filter, row detail expanders, and CSV download
          resultsMount.querySelectorAll("[data-toggle-detail]").forEach((btn) => {
            btn.addEventListener("click", () => {
              const det = document.getElementById(btn.getAttribute("data-toggle-detail"));
              if (det) det.classList.toggle("hidden");
            });
          });

          const fText = document.getElementById("static-batch-filter");
          const fAgree = document.getElementById("static-batch-agree");
          const fOod = document.getElementById("static-batch-ood");
          const visCount = document.getElementById("static-batch-visible-count");
          const trs = Array.from(resultsMount.querySelectorAll(".batch-row"));
          const applyF = () => {
            const q = (fText?.value || "").trim().toLowerCase();
            const ag = fAgree?.value || "";
            const od = fOod?.value || "";
            let n = 0;
            trs.forEach((tr) => {
              const ok =
                (!q || (tr.dataset.search || "").includes(q)) &&
                (!ag || tr.dataset.agreement === ag) &&
                (!od || tr.dataset.ood === od);
              tr.style.display = ok ? "" : "none";
              if (!ok) document.getElementById(tr.dataset.detailRow)?.classList.add("hidden");
              if (ok) n += 1;
            });
            if (visCount) visCount.textContent = String(n);
          };
          fText?.addEventListener("input", applyF);
          fAgree?.addEventListener("change", applyF);
          fOod?.addEventListener("change", applyF);

          document.getElementById("static-batch-download")?.addEventListener("click", () => {
            if (!lastExportPayload) return;
            const { dkey: dk, candOnly: co, mode: md, rows, models } = lastExportPayload;
            const headers = [
              "rank",
              "unified_id",
              "mission",
              "disposition",
              "star_group_id",
              "consensus_probability",
              "consensus_label",
              "std_spread",
              "agreement",
              "votes_confirmed",
              "ood_status",
              "ood_distance",
              ...models.map((m) => `prob_${m}`),
            ];
            const csvRows = rows.map((r) => [
              r.rank,
              r.unified_id,
              r.mission,
              r.disposition,
              r.star_group_id,
              r.consensus_probability.toFixed(4),
              r.consensus_label,
              r.std_spread.toFixed(4),
              r.agreement,
              `${r.votes_confirmed}/${r.total_models}`,
              r.ood_status,
              r.ood_distance,
              ...r.per_model.map((pm) => pm.probability.toFixed(4)),
            ]);
            downloadCsvFile(`exoplantropy_${dk}${co ? "_candidates" : ""}_${md}_top250.csv`, headers, csvRows);
          });

          resultsMount.scrollIntoView({ behavior: "smooth", block: "start" });
        } catch (err) {
          resultsMount.innerHTML = noticeBoxHtml("Gagal Memuat Batch", "Data pre-computed tidak tersedia", esc(err.message));
        }
      },
      true
    );
  }

  /* ===================================================================== *
   *  4. /project STATIC CONTROLLER (Retraining sandbox disabled notice)    *
   * ===================================================================== */
  function initStaticProject() {
    const algoSel = document.getElementById("retrain_algo");
    const form = algoSel ? algoSel.closest("form") : null;
    if (!form) return;

    const panel = form.closest(".obs-panel");
    if (panel) {
      const existingNotice = panel.querySelector(".border-l-2");
      const noticeHtml = `
        <strong class="obs-eyebrow text-[#dfb255] block mb-1">Mode Pratinjau Statis · Pelatihan Ulang Tidak Dibuka</strong>
        Layanan pelatihan ulang model kustom memerlukan server backend Python sehingga sedang tidak dibuka pada deployment statis (Vercel). Seluruh tabel benchmark, penjelajah <em class="text-[#eaf0f8]">Feature Importance</em> 7 algoritma, <em class="text-[#eaf0f8]">Confusion Matrix</em>, dan grafik evaluasi di atas tetap aktif sepenuhnya.`;
      if (existingNotice) {
        existingNotice.innerHTML = noticeHtml;
      }
    }

    const submitBtn = form.querySelector("button[type='submit']");
    if (submitBtn) {
      submitBtn.disabled = true;
      submitBtn.textContent = "Pelatihan Ulang Tidak Aktif (Mode Statis)";
      submitBtn.classList.add("opacity-50", "cursor-not-allowed");
    }
    form.addEventListener("submit", (ev) => ev.preventDefault(), true);
  }

  document.addEventListener("DOMContentLoaded", () => {
    const p = window.location.pathname.replace(/\/+$/, "") || "/";
    if (p === "/manual" || p === "/manual.html") initStaticManual();
    else if (p === "/search" || p === "/search.html") initStaticSearch();
    else if (p === "/batch" || p === "/batch.html") initStaticBatch();
    else if (p === "/project" || p === "/project.html") initStaticProject();
  });
})();
