/**
 * Exoplantropy-v2 | Models & Evaluation Page Controller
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
        rank.className = "font-mono text-xs text-[#8ea5c4] w-6 shrink-0";
        rank.textContent = `#${idx + 1}`;
        left.appendChild(rank);

        const fname = document.createElement("code");
        fname.className = "text-[#eaf0f8] truncate";
        fname.textContent = item.feature;
        left.appendChild(fname);

        if (isPhys) {
          const badge = document.createElement("span");
          badge.className = "px-1.5 py-0.5 rounded text-xs font-medium bg-[#dfb255]/15 text-[#dfb255] border border-[#dfb255]/35 shrink-0";
          badge.textContent = "Fisika";
          left.appendChild(badge);
        }

        const valEl = document.createElement("span");
        valEl.className = "font-mono text-[#b4c6de] shrink-0";
        valEl.textContent =
          item.signed_coef !== null && item.signed_coef !== undefined
            ? `${item.signed_coef >= 0 ? "+" : ""}${item.signed_coef.toFixed(4)}`
            : item.value.toFixed(4);

        header.appendChild(left);
        header.appendChild(valEl);

        const track = document.createElement("div");
        track.className = "w-full h-2 bg-[#040812] rounded-full overflow-hidden";
        const bar = document.createElement("div");
        bar.className = isPhys
          ? "h-full rounded-full bg-[#dfb255]"
          : "h-full rounded-full bg-[#7db2f0]";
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
          t.className = "obs-tab-pill px-3 py-1.5 rounded-lg text-xs font-medium bg-[#0a1428] text-[#b4c6de] border border-[#94b8e8]/20 hover:text-[#eef3fa] transition-colors";
        });
        btn.className = "obs-tab-pill px-3 py-1.5 rounded-lg text-xs font-semibold bg-[#15284c] text-[#dfb255] border border-[#dfb255]/55 transition-colors";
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
          t.className = "obs-tab-pill px-3 py-1.5 rounded-lg text-xs font-medium bg-[#0a1428] text-[#b4c6de] border border-[#94b8e8]/20 hover:text-[#eef3fa] transition-colors";
        });
        btn.className = "obs-tab-pill px-3 py-1.5 rounded-lg text-xs font-semibold bg-[#15284c] text-[#dfb255] border border-[#dfb255]/55 transition-colors";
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
