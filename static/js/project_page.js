/**
 * Exoplantropy-v2 — Models & Evaluation Page Controller
 * Drives interactive 7-model feature importance tabs, confusion matrix switcher,
 * and dynamic hyperparameter field visibility in the Custom Retraining Lab.
 */
(function () {
  "use strict";

  const PHYSICS_SET = new Set([
    "duration_to_tmax_ratio",
    "log_depth_consistency",
    "transit_duty_cycle",
    "radius_ratio_rp_rs",
    "log_teq_consistency",
    "log10_stellar_density_solar",
    "log10_a_over_rs",
    "log10_stellar_luminosity",
    "log10_orbital_period",
    "log10_transit_duration",
    "log10_transit_depth_ppm",
    "log10_planet_radius",
    "log10_equilibrium_temp",
    "log10_insolation_flux",
    "log10_stellar_radius",
  ]);

  function initFeatureImportanceExplorer() {
    const dataEl = document.getElementById("project-fi-json");
    const container = document.getElementById("fi-bars-container");
    const tabs = Array.from(document.querySelectorAll("[data-fi-tab]"));
    if (!dataEl || !container || !tabs.length) return;

    const fiData = JSON.parse(dataEl.textContent || "{}");

    const renderModel = (slug) => {
      const items = fiData[slug] || [];
      container.innerHTML = "";
      if (!items.length) {
        container.innerHTML = '<p class="text-xs text-slate-400">Data feature importance belum tersedia untuk model ini.</p>';
        return;
      }

      items.forEach((item, idx) => {
        const isPhys = PHYSICS_SET.has(item.feature);
        const row = document.createElement("div");
        row.className = "space-y-1";

        const header = document.createElement("div");
        header.className = "flex items-center justify-between gap-2 text-xs";

        const left = document.createElement("div");
        left.className = "flex items-center gap-2 min-w-0";

        const rank = document.createElement("span");
        rank.className = "font-mono text-[10.5px] text-slate-400 w-5";
        rank.textContent = `#${idx + 1}`;
        left.appendChild(rank);

        const fname = document.createElement("code");
        fname.className = "text-slate-200 truncate";
        fname.textContent = item.feature;
        left.appendChild(fname);

        if (isPhys) {
          const badge = document.createElement("span");
          badge.className = "px-1.5 py-0.5 rounded text-[9px] font-mono uppercase bg-sky-500/15 text-sky-300 border border-sky-400/30 shrink-0";
          badge.textContent = "Physics";
          left.appendChild(badge);
        }

        const valEl = document.createElement("span");
        valEl.className = "font-mono text-slate-300 shrink-0";
        valEl.textContent =
          item.signed_coef !== null && item.signed_coef !== undefined
            ? `${item.signed_coef >= 0 ? "+" : ""}${item.signed_coef.toFixed(4)}`
            : item.value.toFixed(4);

        header.appendChild(left);
        header.appendChild(valEl);

        const track = document.createElement("div");
        track.className = "w-full h-2 bg-slate-800/90 rounded-full overflow-hidden";
        const bar = document.createElement("div");
        bar.className = isPhys
          ? "h-full rounded-full bg-gradient-to-r from-sky-500 to-cyan-300"
          : "h-full rounded-full bg-gradient-to-r from-indigo-500 to-slate-300";
        bar.style.width = `${Math.max(2, item.pct)}%`;
        track.appendChild(bar);

        row.appendChild(header);
        row.appendChild(track);
        container.appendChild(row);
      });
    };

    tabs.forEach((btn) => {
      btn.addEventListener("click", () => {
        const slug = btn.getAttribute("data-fi-tab");
        tabs.forEach((t) => {
          t.className = "px-3 py-1.5 rounded-lg text-xs font-medium bg-slate-900 text-slate-300 border border-slate-700/80 hover:text-white transition";
        });
        btn.className = "px-3 py-1.5 rounded-lg text-xs font-semibold bg-sky-500/20 text-sky-200 border border-sky-400/50 transition";
        renderModel(slug);
      });
    });

    // Activate first available tab
    const firstSlug = tabs[0].getAttribute("data-fi-tab");
    renderModel(firstSlug);
  }

  function initConfusionMatrixTabs() {
    const tabs = Array.from(document.querySelectorAll("[data-cm-tab]"));
    const img = document.getElementById("cm-active-img");
    const caption = document.getElementById("cm-active-caption");
    if (!tabs.length || !img) return;

    tabs.forEach((btn) => {
      btn.addEventListener("click", () => {
        const src = btn.getAttribute("data-cm-src");
        const label = btn.getAttribute("data-cm-label");
        if (src) img.src = src;
        if (caption && label) caption.textContent = label;
        tabs.forEach((t) => {
          t.className = "px-3 py-1.5 rounded-lg text-xs font-medium bg-slate-900 text-slate-300 border border-slate-700/80 hover:text-white transition";
        });
        btn.className = "px-3 py-1.5 rounded-lg text-xs font-semibold bg-sky-500/20 text-sky-200 border border-sky-400/50 transition";
      });
    });
  }

  function initRetrainAlgoFields() {
    const sel = document.getElementById("retrain_algo");
    if (!sel) return;
    const groups = {
      "Random Forest": document.getElementById("params-rf"),
      "Gradient Boosting": document.getElementById("params-gbm"),
      "MLP": document.getElementById("params-mlp"),
    };

    const sync = () => {
      const val = sel.value;
      Object.entries(groups).forEach(([k, el]) => {
        if (!el) return;
        const active = k === val;
        el.classList.toggle("hidden", !active);
        el.querySelectorAll("input, select").forEach((inp) => {
          inp.disabled = !active;
        });
      });
    };

    sel.addEventListener("change", sync);
    sync();
  }

  document.addEventListener("DOMContentLoaded", () => {
    initFeatureImportanceExplorer();
    initConfusionMatrixTabs();
    initRetrainAlgoFields();
  });
})();
