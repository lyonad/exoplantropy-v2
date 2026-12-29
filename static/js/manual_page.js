/**
 * Exoplantropy-v2 — Manual Lab Page Controller
 * Connects the slim NASA presets, live two-way parameter sliders & numeric inputs,
 * collapsible observatory parameter console, and deep-link query parameters
 * directly to the semi-3D ExoTransitInstrument at 60 FPS.
 */
(function () {
  "use strict";

  // Physically meaningful slider domains (log-scaled for wide dynamic ranges)
  const SLIDER_SPECS = {
    orbital_period_days: { min: 0.25, max: 500, log: true, decimals: 3 },
    transit_duration_hr: { min: 0.3, max: 18, log: true, decimals: 2 },
    transit_depth_ppm: { min: 20, max: 250000, log: true, decimals: 1 },
    planet_radius_rearth: { min: 0.3, max: 60, log: true, decimals: 2 },
    equilibrium_temp_k: { min: 120, max: 3200, log: true, decimals: 0 },
    insolation_flux_earth: { min: 0.05, max: 10000, log: true, decimals: 2 },
    stellar_teff_k: { min: 2600, max: 12000, log: false, decimals: 0 },
    stellar_radius_rsun: { min: 0.15, max: 6.0, log: true, decimals: 3 },
    stellar_logg_cgs: { min: 2.5, max: 5.2, log: false, decimals: 3 },
    magnitude: { min: 6.0, max: 18.0, log: false, decimals: 2 },
  };

  function clamp(v, lo, hi) {
    return Math.min(hi, Math.max(lo, v));
  }

  function valueToSlider(val, spec) {
    const v = clamp(Number.isFinite(val) ? val : spec.min, spec.min, spec.max);
    const t = spec.log
      ? (Math.log(v) - Math.log(spec.min)) / (Math.log(spec.max) - Math.log(spec.min))
      : (v - spec.min) / (spec.max - spec.min);
    return Math.round(clamp(t, 0, 1) * 1000);
  }

  function sliderToValue(pos, spec) {
    const t = clamp(Number(pos) / 1000, 0, 1);
    const raw = spec.log
      ? Math.exp(Math.log(spec.min) + t * (Math.log(spec.max) - Math.log(spec.min)))
      : spec.min + t * (spec.max - spec.min);
    return Number(raw.toFixed(spec.decimals));
  }

  document.addEventListener("DOMContentLoaded", () => {
    const root = document.getElementById("manual-transit-instrument");
    const presetsEl = document.getElementById("manual-presets-json");
    const defaultsEl = document.getElementById("manual-defaults-json");
    if (!root || !window.ExoTransitInstrument) return;

    const presets = presetsEl ? JSON.parse(presetsEl.textContent || "[]") : [];
    const defaults = defaultsEl ? JSON.parse(defaultsEl.textContent || "{}") : {};
    const inputs = Array.from(document.querySelectorAll(".feature-input[data-feature-name]"));
    const inputByName = new Map();
    const sliderByName = new Map();

    inputs.forEach((inp) => {
      const key = inp.getAttribute("data-feature-name");
      if (key) inputByName.set(key, inp);
    });
    document.querySelectorAll("[data-slider-for]").forEach((sl) => {
      const key = sl.getAttribute("data-slider-for");
      if (key) sliderByName.set(key, sl);
    });

    const syncSliderFromInput = (key) => {
      const inp = inputByName.get(key);
      const sl = sliderByName.get(key);
      const spec = SLIDER_SPECS[key];
      if (!inp || !sl || !spec) return;
      const v = Number(inp.value);
      if (Number.isFinite(v)) sl.value = String(valueToSlider(v, spec));
    };

    const syncAllSliders = () => {
      sliderByName.forEach((_, key) => syncSliderFromInput(key));
    };

    const readFormFeatures = () => {
      const out = {};
      inputs.forEach((inp) => {
        const key = inp.getAttribute("data-feature-name");
        if (key && inp.value.trim() !== "") {
          out[key] = Number(inp.value);
        }
      });
      return out;
    };

    // Deep-link hydration banner from /search
    const urlParams = new URLSearchParams(window.location.search);
    const loadedTarget = urlParams.get("target_label");
    if (loadedTarget) {
      const banner = document.getElementById("loaded-target-banner");
      const bannerName = document.getElementById("loaded-target-name");
      if (banner && bannerName) {
        bannerName.textContent = loadedTarget;
        banner.classList.remove("hidden");
      }
    }

    syncAllSliders();

    const instrument = window.ExoTransitInstrument.mount(root, readFormFeatures(), {
      defaults,
      title: loadedTarget
        ? `Orbit Semi 3D & Kurva Cahaya — ${loadedTarget}`
        : "Orbit Semi 3D & Kurva Cahaya Sintetis",
    });

    // Live instant updates with minimal throttle so sliders feel fluid
    let timer = null;
    const scheduleUpdate = (immediate) => {
      if (timer) window.clearTimeout(timer);
      if (immediate) {
        instrument && instrument.updateParameters(readFormFeatures());
        return;
      }
      timer = window.setTimeout(() => {
        instrument && instrument.updateParameters(readFormFeatures());
      }, 16);
    };

    const presetButtons = Array.from(document.querySelectorAll(".preset-btn[data-preset-id]"));
    const clearActivePreset = () => {
      presetButtons.forEach((b) => b.classList.remove("is-active"));
    };

    inputs.forEach((inp) => {
      const key = inp.getAttribute("data-feature-name");
      inp.addEventListener("input", () => {
        clearActivePreset();
        if (key) syncSliderFromInput(key);
        scheduleUpdate(false);
      });
      inp.addEventListener("change", () => {
        if (key) syncSliderFromInput(key);
        scheduleUpdate(true);
      });
    });

    sliderByName.forEach((sl, key) => {
      const spec = SLIDER_SPECS[key];
      const inp = inputByName.get(key);
      if (!spec || !inp) return;
      sl.addEventListener("input", () => {
        clearActivePreset();
        inp.value = String(sliderToValue(sl.value, spec));
        scheduleUpdate(true);
      });
    });

    // Slim NASA Presets Strip
    presetButtons.forEach((btn) => {
      btn.addEventListener("click", () => {
        const id = btn.getAttribute("data-preset-id");
        const preset = presets.find((p) => p.id === id);
        if (!preset || !preset.values) return;

        inputs.forEach((inp) => {
          const fname = inp.getAttribute("data-feature-name");
          if (fname && preset.values[fname] !== undefined) {
            inp.value = preset.values[fname];
          }
        });

        clearActivePreset();
        btn.classList.add("is-active");
        syncAllSliders();
        scheduleUpdate(true);
      });
    });

    // Reset to catalog medians
    const resetBtn = document.getElementById("reset-medians-btn");
    if (resetBtn) {
      resetBtn.addEventListener("click", () => {
        inputs.forEach((inp) => {
          const med = inp.getAttribute("data-median");
          if (med !== null) inp.value = med;
        });
        clearActivePreset();
        syncAllSliders();
        scheduleUpdate(true);
      });
    }

    // Select / deselect all models + live counter badge
    const toggleAllBtn = document.getElementById("toggle-all-models-btn");
    const countBadge = document.getElementById("selected-models-count");
    const modelBoxes = Array.from(document.querySelectorAll("input[name='models']"));

    const syncModelCount = () => {
      const n = modelBoxes.filter((b) => b.checked).length;
      if (countBadge) countBadge.textContent = `${n}/${modelBoxes.length}`;
      if (toggleAllBtn) toggleAllBtn.textContent = n === modelBoxes.length ? "Kosongkan" : "Pilih Semua";
    };
    modelBoxes.forEach((b) => b.addEventListener("change", syncModelCount));
    if (toggleAllBtn) {
      toggleAllBtn.addEventListener("click", () => {
        const allChecked = modelBoxes.every((b) => b.checked);
        modelBoxes.forEach((b) => { b.checked = !allChecked; });
        syncModelCount();
      });
    }
    syncModelCount();

    // Collapsible Observatory Parameter Console (Desktop rail toggle + Mobile slide-over)
    const panel = document.getElementById("param-console");
    const backdrop = document.getElementById("param-backdrop");
    const toggleBtn = document.getElementById("toggle-param-panel");
    const toggleLabel = document.getElementById("toggle-param-label");
    const closeBtn = document.getElementById("close-param-panel");

    if (panel && toggleBtn) {
      const xlQuery = window.matchMedia("(min-width: 1280px)");
      let open = xlQuery.matches;
      // Remove responsive SSR display helper so JS controls open/close unambiguously
      panel.classList.remove("xl:flex");

      const applyPanelState = () => {
        const isDesktop = xlQuery.matches;
        panel.classList.toggle("hidden", !open);
        panel.classList.toggle("flex", open);
        if (isDesktop) {
          backdrop?.classList.add("hidden");
          document.body.classList.remove("overflow-hidden");
        } else {
          backdrop?.classList.toggle("hidden", !open);
          document.body.classList.toggle("overflow-hidden", open);
        }
        toggleBtn.setAttribute("aria-expanded", String(open));
        if (toggleLabel) {
          toggleLabel.textContent = open ? "Sembunyikan Parameter" : "Parameter";
        }
      };

      toggleBtn.addEventListener("click", () => {
        open = !open;
        applyPanelState();
      });

      closeBtn?.addEventListener("click", () => {
        open = false;
        applyPanelState();
      });

      backdrop?.addEventListener("click", () => {
        open = false;
        applyPanelState();
      });

      document.addEventListener("keydown", (ev) => {
        if (ev.key === "Escape" && open && !xlQuery.matches) {
          open = false;
          applyPanelState();
        }
      });

      xlQuery.addEventListener("change", (ev) => {
        open = ev.matches;
        applyPanelState();
      });

      applyPanelState();
    }
  });
})();
