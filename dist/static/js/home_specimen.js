/**
 * ExoPlanTropy v2 | Home Hero Live Observatory Specimen
 * Renders an authentic, real-time semi-3D transit + synchronized phase-folded
 * light curve directly on the landing page using actual NASA target parameters.
 */
(function () {
  "use strict";

  document.addEventListener("DOMContentLoaded", () => {
    const stageCanvas = document.getElementById("hero-stage-canvas");
    const curveCanvas = document.getElementById("hero-curve-canvas");
    const presetsEl = document.getElementById("hero-presets-json");
    if (!stageCanvas || !curveCanvas || !presetsEl || !window.ExoTransitPhysics || !window.ExoTransitScene) {
      return;
    }

    const presets = JSON.parse(presetsEl.textContent || "[]");
    if (!presets.length) return;

    const buttons = Array.from(document.querySelectorAll("[data-hero-preset]"));
    const viewfinder = document.getElementById("hero-viewfinder");
    let glow = 0;
    let scrubbing = false;
    const readoutName = document.getElementById("hero-specimen-name");
    const readoutMeta = document.getElementById("hero-specimen-meta");
    const readoutFlux = document.getElementById("hero-specimen-flux");
    const readoutShape = document.getElementById("hero-specimen-shape");
    const openLabLink = document.getElementById("hero-open-lab-link");

    const reduced =
      typeof window.matchMedia === "function" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    const scene = window.ExoTransitScene.create(stageCanvas);
    let model = null;
    let curvePts = [];
    let phase = -0.008;
    let clock = 0;
    let lastTs = null;
    let visible = true;

    function getHeroWindow(m) {
      // Frame transit cleanly (~38% of curve width) so narrow long-period planets like Kepler-22 b
      // display wide U-curves and uncrowded T1 / T0 / T4 markers.
      return Math.min(0.45, Math.max(m.durationFraction * 2.2, 0.0012));
    }

    function buildCurve(m) {
      const hw = getHeroWindow(m);
      const n = 240;
      const pts = [];
      for (let i = 0; i <= n; i++) {
        const ph = -hw + (2 * hw * i) / n;
        pts.push({ ph, fl: m.fluxAtPhase(ph) });
      }
      return pts;
    }

    function updateDeepLink(preset) {
      if (!openLabLink || !preset || !preset.values) return;
      const params = new URLSearchParams();
      params.set("dataset", "all");
      params.set("target_label", preset.name);
      Object.entries(preset.values).forEach(([k, v]) => {
        params.set(`feature_${k}`, String(v));
      });
      openLabLink.setAttribute("href", `/manual?${params.toString()}`);
    }

    function selectPreset(id) {
      const preset = presets.find((p) => p.id === id) || presets[0];
      model = window.ExoTransitPhysics.buildTransitModel(preset.values, {});
      scene.setModel(model);
      curvePts = buildCurve(model);
      phase = -model.durationFraction * 0.42;

      buttons.forEach((b) => {
        const active = b.getAttribute("data-hero-preset") === preset.id;
        b.classList.toggle("is-active", active);
        b.setAttribute("aria-pressed", String(active));
      });

      if (readoutName) readoutName.textContent = preset.name;
      if (readoutMeta) {
        const depthStr =
          model.depthPpm >= 10000
            ? `${(model.depthPpm / 10000).toFixed(1)}%`
            : `${Math.round(model.depthPpm).toLocaleString("id-ID")} ppm`;
        readoutMeta.textContent = `P ${model.periodDays.toFixed(model.periodDays >= 10 ? 1 : 2)} hari · δ ${depthStr} · ${model.starStyle.spectral.split(" ")[0]} ${Math.round(model.stTeff)} K`;
      }
      if (readoutShape) {
        const isFP =
          (preset.tag && preset.tag.toLowerCase().includes("false")) ||
          model.planetR > 22 ||
          model.depthPpm > 50000;
        if (isFP) {
          readoutShape.textContent = "False Positive · Gerhana V Menyerempet";
          readoutShape.style.color = "#e06f78";
        } else {
          readoutShape.textContent = "Planet Terkonfirmasi · Profil Transit U";
          readoutShape.style.color = "#58c295";
        }
      }
      updateDeepLink(preset);
      drawCurve();
    }

    function resizeAll() {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const sw = stageCanvas.clientWidth || 560;
      const sh = stageCanvas.clientHeight || 340;
      scene.resize(sw, sh, dpr, { top: 44, bottom: 26 });

      const cw = curveCanvas.clientWidth || 560;
      const ch = curveCanvas.clientHeight || 110;
      const W = Math.round(cw * dpr);
      const H = Math.round(ch * dpr);
      if (curveCanvas.width !== W || curveCanvas.height !== H) {
        curveCanvas.width = W;
        curveCanvas.height = H;
      }
      drawCurve();
    }

    function drawCurve() {
      if (!model || !curvePts.length) return;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = curveCanvas.width / dpr;
      const h = curveCanvas.height / dpr;
      const ctx = curveCanvas.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      // Architectural abyssal blue curve bed
      ctx.fillStyle = "#050b17";
      ctx.fillRect(0, 0, w, h);

      const padL = 16;
      const padR = 16;
      const padT = 18;
      const padB = 20;
      const pw = Math.max(40, w - padL - padR);
      const phH = Math.max(30, h - padT - padB);
      const hw = getHeroWindow(model);
      const minFlux = Math.min(...curvePts.map((p) => p.fl));
      const drop = Math.max(1 - minFlux, 1e-5);
      const yTop = 1 + drop * 0.16;
      const yBot = minFlux - drop * 0.18;

      const xOf = (ph) => padL + ((ph + hw) / (2 * hw)) * pw;
      const yOf = (fl) => padT + ((yTop - fl) / (yTop - yBot)) * phH;

      // Subtle T1..T4 transit corridor tint
      const xT1 = xOf(model.t1Phase);
      const xT4 = xOf(model.t4Phase);
      ctx.fillStyle = "rgba(125, 178, 240, 0.065)";
      ctx.fillRect(xT1, padT, Math.max(1, xT4 - xT1), phH);

      // Baseline reference rule (F = 1.0)
      const y1 = yOf(1.0);
      ctx.strokeStyle = "rgba(148, 184, 232, 0.16)";
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 4]);
      ctx.beginPath();
      ctx.moveTo(padL, y1);
      ctx.lineTo(w - padR, y1);
      ctx.stroke();
      ctx.setLineDash([]);

      // Soft vertical area fill under transit curve
      const grad = ctx.createLinearGradient(0, padT, 0, padT + phH);
      grad.addColorStop(0, "rgba(125, 178, 240, 0.18)");
      grad.addColorStop(1, "rgba(125, 178, 240, 0.0)");
      ctx.beginPath();
      curvePts.forEach((pt, i) => {
        const x = xOf(pt.ph);
        const y = yOf(pt.fl);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.lineTo(xOf(curvePts[curvePts.length - 1].ph), padT + phH);
      ctx.lineTo(xOf(curvePts[0].ph), padT + phH);
      ctx.closePath();
      ctx.fillStyle = grad;
      ctx.fill();

      // Crisp photometric model line
      ctx.beginPath();
      curvePts.forEach((pt, i) => {
        const x = xOf(pt.ph);
        const y = yOf(pt.fl);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.strokeStyle = "#7db2f0";
      ctx.lineWidth = 1.85;
      ctx.stroke();

      // Active phase marker synced with planet above
      if (Math.abs(phase) <= hw) {
        const flNow = model.fluxAtPhase(phase);
        const mx = xOf(phase);
        const my = yOf(flNow);
        ctx.strokeStyle = "rgba(223, 178, 85, 0.45)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(mx, padT);
        ctx.lineTo(mx, padT + phH);
        ctx.stroke();

        ctx.fillStyle = "#dfb255";
        ctx.beginPath();
        ctx.arc(mx, my, 4, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = "#040812";
        ctx.lineWidth = 1.5;
        ctx.stroke();
      }

      // Quiet T1 / T0 / T4 axis ticks (crisp monospace, readable contrast)
      ctx.fillStyle = "rgba(158, 178, 206, 0.92)";
      ctx.font = '11px ui-monospace, SFMono-Regular, Consolas, Menlo, monospace';
      ctx.textAlign = "center";
      ctx.fillText("T1", xT1, h - 5);
      ctx.fillText("T0", xOf(0), h - 5);
      ctx.fillText("T4", xT4, h - 5);
    }

    function tick(ts) {
      if (lastTs === null) lastTs = ts;
      const dt = Math.min(0.05, (ts - lastTs) / 1000);
      lastTs = ts;
      // Ease the star halo toward a calm boost while the light curve is being scrubbed
      glow += ((scrubbing ? 1 : 0) - glow) * Math.min(1, dt * 5.5);

      if (visible && model) {
        clock += dt;
        if (!reduced) {
          // Gentle, calm transit sweep around [-hw, +hw] so visitors immediately see ingress->egress
          const hw = getHeroWindow(model);
          const speed = Math.max(hw * 0.28, 0.00025);
          phase += dt * speed;
          if (phase > hw) phase = -hw;
        }
        const fl = model.fluxAtPhase(phase);
        const dim = 1 - (1 - fl) * 0.55;
        scene.render({
          phase,
          flux: fl,
          dim,
          tiltDeg: 7,
          scaleBlend: 1,
          glowBoost: reduced ? 0 : glow,
          time: clock,
          animate: !reduced,
        });
        drawCurve();
        if (readoutFlux) {
          const ppmDrop = Math.round((1 - fl) * 1e6);
          readoutFlux.textContent = ppmDrop > 0 ? `F ${fl.toFixed(5)} (−${ppmDrop.toLocaleString("id-ID")} ppm)` : `F ${fl.toFixed(5)} · Di luar transit`;
        }
      }
      window.requestAnimationFrame(tick);
    }

    // Subtle cursor parallax on the hero observatory window
    stageCanvas.addEventListener("pointermove", (ev) => {
      const rect = stageCanvas.getBoundingClientRect();
      const nx = ((ev.clientX - rect.left) / Math.max(rect.width, 1)) * 2 - 1;
      const ny = ((ev.clientY - rect.top) / Math.max(rect.height, 1)) * 2 - 1;
      scene.setParallax(nx * 0.65, ny * 0.65);
    });
    stageCanvas.addEventListener("pointerleave", () => scene.setParallax(0, 0));

    // Allow clicking/scrubbing the mini light curve directly on the hero!
    const scrubFromCurve = (ev) => {
      if (!model) return;
      const rect = curveCanvas.getBoundingClientRect();
      const padL = 16;
      const padR = 16;
      const hw = getHeroWindow(model);
      const t = Math.min(1, Math.max(0, (ev.clientX - rect.left - padL) / Math.max(1, rect.width - padL - padR)));
      phase = -hw + 2 * hw * t;
    };
    let dragging = false;
    curveCanvas.addEventListener("pointerdown", (ev) => {
      dragging = true;
      scrubbing = true;
      if (viewfinder) viewfinder.classList.add("is-scrubbing");
      scrubFromCurve(ev);
    });
    window.addEventListener("pointermove", (ev) => {
      if (dragging) scrubFromCurve(ev);
    });
    const endScrub = () => {
      dragging = false;
      scrubbing = false;
      if (viewfinder) viewfinder.classList.remove("is-scrubbing");
    };
    window.addEventListener("pointerup", endScrub);
    window.addEventListener("pointercancel", endScrub);

    buttons.forEach((btn) => {
      btn.addEventListener("click", () => {
        selectPreset(btn.getAttribute("data-hero-preset"));
      });
    });

    if ("IntersectionObserver" in window) {
      const io = new IntersectionObserver((entries) => {
        visible = entries[0]?.isIntersecting ?? true;
      });
      io.observe(stageCanvas);
    }

    if ("ResizeObserver" in window) {
      new ResizeObserver(resizeAll).observe(stageCanvas);
    }
    window.addEventListener("resize", resizeAll);

    selectPreset("kepler_22b");
    resizeAll();
    window.requestAnimationFrame(tick);
  });
})();
