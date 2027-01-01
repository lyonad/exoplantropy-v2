/**
 * Exoplantropy-v2 | Interactive Observatory Transit Instrument (Semi-3D Stage)
 *
 * One vertical rhythm, one source of truth for the orbital phase:
 *   1) Semi-3D stage  (ExoTransitScene: living star, lit planet, occluded 3D orbit)
 *   2) Wide synthetic phase-folded light curve (full width, glowing model line,
 *      ingress / totality / egress zones that light up with the planet)
 *   3) One playback dock (time controls | display controls) with a phase scrubber
 *
 * Phase can be driven from: the dock slider, dragging the planet on the stage,
 * hovering / dragging / using arrow keys on the light curve, or autoplay.
 * Everything redraws together on the very next animation frame.
 */
(function (global) {
  "use strict";

  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

  function formatCompact(num, digits) {
    if (!Number.isFinite(num)) return "-";
    if (Math.abs(num) >= 10000) return Math.round(num).toLocaleString("id-ID");
    return num.toFixed(digits !== undefined ? digits : 2);
  }

  const SEG_ON = "px-3 py-1.5 rounded-md text-xs font-semibold bg-[#15284c] text-[#dfb255] transition-colors";
  const SEG_OFF = "px-3 py-1.5 rounded-md text-xs font-medium text-[#829ab8] hover:text-[#eef3fa] transition-colors";
  const DEFAULT_TILT = 7;

  class TransitObservatoryInstrument {
    constructor(rootEl, initialFeatures, options) {
      this.root = rootEl;
      this.options = Object.assign(
        {
          defaults: {},
          title: "Simulasi Orbit 3D & Kurva Cahaya Sintetis",
          compact: false,
        },
        options || {}
      );

      this.reduced =
        typeof window.matchMedia === "function" &&
        window.matchMedia("(prefers-reduced-motion: reduce)").matches;

      this.state = {
        playing: !this.reduced,
        speed: 1.0,
        viewMode: "zoom",
        scaleMode: "enhanced",
        showNoise: false,
        phase: 0.0,
        hoverPhase: null,
        draggingStage: false,
        draggingCurve: false,
      };
      this.anim = {
        hw: null,
        scaleBlend: 1,
        tilt: DEFAULT_TILT,
        tiltTarget: DEFAULT_TILT,
      };

      this.model = null;
      this.cached = { zoom: null, full: null };
      this.clock = 0;
      this.lastTs = null;
      this.rafId = null;
      this.visible = true;
      this.dirty = true;
      this.tweening = false;
      this.txt = {};

      if (!global.ExoTransitScene || !global.ExoTransitPhysics) {
        this.root.textContent = "Modul visualisasi transit tidak termuat.";
        return;
      }

      this._buildDOM();
      this.root.classList.add("obs-frame");
      this._glow = 0;
      this.scene = global.ExoTransitScene.create(this.els.stageCanvas);
      this._bindEvents();
      this.updateParameters(initialFeatures || {});
      this._tick = this._tick.bind(this);
      this.rafId = window.requestAnimationFrame(this._tick);
    }

    /* =================================================================== *
     *                                DOM                                   *
     * =================================================================== */
    _buildDOM() {
      // Adaptive heights so BOTH Semi-3D Stage AND Light Curve fit above the fold at 125% (740px) & 150% (615px), and cleanly on 375px mobile
      const stageH = this.options.compact ? "clamp(235px, 34vh, 390px)" : "clamp(250px, 38vh, 470px)";
      const curveHStyle = this.options.compact ? "clamp(150px, 22vh, 192px)" : "clamp(156px, 24vh, 210px)";

      const anchor = (role, label, extra) => `
        <div class="min-w-0">
          <dt class="text-xs font-medium text-[#8ea5c4] truncate">${label}</dt>
          <dd data-role="${role}" class="mt-0.5 text-[14px] 2xl:text-[15px] leading-tight font-mono font-semibold whitespace-nowrap ${extra || "text-[#eaf0f8]"}">-</dd>
        </div>`;

      this.root.innerHTML = `
        <div class="space-y-3.5">
          <!-- ============ Semi-3D stage ============ -->
          <section data-role="stage-shell" class="relative overflow-hidden rounded-2xl bg-[#040812] border border-[#94b8e8]/15 shadow-[0_32px_72px_-44px_rgba(2,8,20,0.95)]">
            <canvas
              data-role="stage-canvas"
              class="block w-full cursor-grab select-none"
              style="height:${stageH}; touch-action: pan-y;"
              role="img"
              aria-label="Panggung semi 3D: bintang induk, planet, dan orbit transit. Geser horizontal untuk menggerakkan planet."
            ></canvas>

            <div data-role="hud-top" class="pointer-events-none absolute inset-x-0 top-0 flex flex-col sm:flex-row sm:items-start sm:justify-between gap-1.5 sm:gap-4 px-4 sm:px-5 pt-3.5 pb-8 bg-gradient-to-b from-[#040812]/90 via-[#040812]/45 to-transparent">
              <div class="min-w-0 max-w-full sm:max-w-[60%]">
                <p class="obs-eyebrow text-[#8ea5c4]">
                  <span class="text-[#dfb255]">Instrumen Observatorium</span>
                  <span class="mx-1.5 text-[#4b6588]" aria-hidden="true">&middot;</span>Simulasi sintetis
                </p>
                <h3 data-role="instrument-title" class="mt-0.5 text-sm sm:text-[15px] font-semibold text-[#eaf0f8] leading-snug break-words"></h3>
              </div>
              <div class="sm:text-right min-w-0 max-w-full flex flex-wrap items-baseline gap-x-2.5 gap-y-0.5 sm:block sm:space-y-0.5">
                <p data-role="spectral-badge" class="text-xs font-mono text-[#eaf0f8]">-</p>
                <p data-role="stage-readout" class="text-xs font-medium text-[#7db2f0]">Mid-Transit</p>
                <p data-role="flux-readout" class="text-xs font-mono text-[#8ea5c4]">F 1.00000</p>
              </div>
            </div>

            <div data-role="hud-bottom" class="pointer-events-none relative px-4 sm:px-5 pt-3 pb-3.5 md:absolute md:inset-x-0 md:bottom-0 md:pt-10 md:bg-gradient-to-t md:from-[#040812]/95 md:via-[#040812]/65 to-transparent">
              <dl class="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-x-3 sm:gap-x-4 xl:gap-x-5 gap-y-3">
                ${anchor("tel-period", "Periode")}
                ${anchor("tel-dur", "Durasi / T<sub>max</sub>")}
                ${anchor("tel-depth", "Kedalaman", "text-[#7db2f0]")}
                ${anchor("tel-k", "R<sub>p</sub> / R<sub>*</sub>")}
                ${anchor("tel-ars", "a / R<sub>*</sub>")}
                ${anchor("tel-b", "Impak (b)")}
              </dl>
            </div>
          </section>

          <div data-role="notices" class="hidden space-y-2 px-1"></div>

          <!-- ============ Wide synthetic light curve ============ -->
          <section data-role="curve-shell" class="relative overflow-hidden rounded-2xl bg-[#050b17] border border-[#94b8e8]/15">
            <div class="flex flex-wrap items-baseline justify-between gap-x-6 gap-y-1 px-4 sm:px-5 pt-3.5">
              <h4 class="text-sm font-semibold text-[#eaf0f8]">Kurva Cahaya Sintetis</h4>
              <div data-role="curve-legend" class="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-[#8ea5c4]">
                <span class="inline-flex items-center gap-1.5"><span class="inline-block w-4 h-0.5 rounded bg-[#7db2f0]"></span>Model (limb darkening)</span>
                <span data-role="legend-geom" class="hidden items-center gap-1.5 text-[#dfb255]"><span class="inline-block w-4 border-t border-dashed border-[#dfb255]"></span>Geometri (R<sub>p</sub>/R<sub>*</sub>)&sup2;</span>
                <span data-role="legend-noise" class="hidden items-center gap-1.5 text-[#b8c8df]"><span class="inline-block w-1.5 h-1.5 rounded-full bg-[#b8c8df]/70"></span><span data-role="legend-noise-text">Noise sintetis</span></span>
              </div>
            </div>
            <canvas
              data-role="curve-canvas"
              tabindex="0"
              class="block w-full cursor-crosshair outline-none focus-visible:ring-2 focus-visible:ring-[#dfb255]/60 rounded-b-2xl"
              style="height:${curveHStyle}; touch-action: pan-y;"
              role="slider"
              aria-label="Kurva cahaya transit sintetis. Gunakan panah kiri dan kanan untuk menggeser fase."
              aria-valuemin="-0.5"
              aria-valuemax="0.5"
              aria-valuenow="0"
            ></canvas>
            <div
              data-role="curve-tooltip"
              class="pointer-events-none hidden absolute z-20 min-w-[184px] space-y-1 rounded-xl bg-[#060c1a]/95 px-3.5 py-3 text-xs font-mono text-[#eaf0f8] shadow-2xl border border-[#94b8e8]/25"
            ></div>
          </section>

          <!-- ============ Unified playback dock ============ -->
          <section class="rounded-2xl bg-[#0a1428] border border-[#94b8e8]/15 px-4 sm:px-6 py-4 space-y-4">
            <div class="flex items-center gap-3 sm:gap-4">
              <span class="text-xs font-mono text-[#829ab8] shrink-0">Fase &phi;</span>
              <input data-role="phase-slider" type="range" min="-1000" max="1000" value="0" aria-label="Geser fase orbit transit" class="obs-slider w-full" />
              <span data-role="phase-readout" class="w-[5.2rem] shrink-0 text-right text-xs font-mono text-[#dfb255]">+0.0000</span>
            </div>

            <div class="grid gap-4 2xl:grid-cols-[auto_minmax(0,1fr)] 2xl:gap-0">
              <div class="2xl:pr-8">
                <p class="obs-eyebrow text-[#829ab8] mb-2.5">Waktu</p>
                <div class="flex flex-wrap items-center gap-x-2.5 gap-y-2.5">
                  <button data-role="btn-play" type="button" class="obs-btn-primary h-9 min-w-[5rem] rounded-lg px-4 text-xs" aria-pressed="false">Jeda</button>
                  <div class="inline-flex rounded-lg bg-[#040812] border border-[#94b8e8]/15 p-0.5">
                    <button data-role="btn-t1" type="button" class="${SEG_OFF}" title="Loncat ke T1 (awal ingress)">T₁</button>
                    <button data-role="btn-t0" type="button" class="${SEG_OFF}" title="Loncat ke T0 (tengah transit)">T₀ Tengah</button>
                    <button data-role="btn-t4" type="button" class="${SEG_OFF}" title="Loncat ke T4 (akhir egress)">T₄</button>
                  </div>
                  <label class="inline-flex items-center gap-2 text-xs text-[#b4c6de]">
                    <span>Kecepatan</span>
                    <select data-role="speed-select" class="obs-input rounded-lg px-2.5 py-1.5 text-xs font-mono">
                      <option value="0.25">0.25×</option>
                      <option value="0.5">0.5×</option>
                      <option value="1" selected>1.0×</option>
                      <option value="2">2.0×</option>
                      <option value="4">4.0×</option>
                    </select>
                  </label>
                </div>
              </div>

              <div class="pt-4 border-t border-[#94b8e8]/15 2xl:pt-0 2xl:border-t-0 2xl:border-l 2xl:pl-8">
                <p class="obs-eyebrow text-[#829ab8] mb-2.5">Tampilan</p>
                <div class="flex flex-wrap items-center gap-x-3 gap-y-2.5">
                  <div class="inline-flex rounded-lg bg-[#040812] border border-[#94b8e8]/15 p-0.5" role="group" aria-label="Jendela fase">
                    <button data-role="btn-view-zoom" type="button" class="${SEG_ON}" aria-pressed="true">Zoom Transit</button>
                    <button data-role="btn-view-full" type="button" class="${SEG_OFF}" aria-pressed="false">Fase Penuh</button>
                  </div>
                  <div class="inline-flex rounded-lg bg-[#040812] border border-[#94b8e8]/15 p-0.5" role="group" aria-label="Skala planet">
                    <button data-role="btn-scale-enh" type="button" class="${SEG_ON}" aria-pressed="true">Skala Jelas</button>
                    <button data-role="btn-scale-true" type="button" class="${SEG_OFF}" aria-pressed="false">Skala 1:1</button>
                  </div>
                  <label class="inline-flex cursor-pointer items-center gap-2.5 text-xs text-[#b4c6de] hover:text-[#eef3fa]">
                    <input data-role="chk-noise" type="checkbox" class="peer sr-only" />
                    <span class="relative h-5 w-9 rounded-full bg-[#0f1d38] transition peer-checked:bg-[#dfb255]/75 peer-focus-visible:ring-2 peer-focus-visible:ring-[#dfb255]/70 after:absolute after:left-0.5 after:top-0.5 after:h-4 after:w-4 after:rounded-full after:bg-[#eef3fa] after:transition-transform after:content-[''] peer-checked:after:translate-x-4"></span>
                    <span>Noise Sintetis</span>
                  </label>
                </div>

                <div class="mt-3.5 flex flex-wrap items-center gap-x-4 gap-y-2.5">
                  <label class="inline-flex items-center gap-2.5 text-xs text-slate-400">
                    <span>Kemiringan kamera</span>
                    <input data-role="tilt-slider" type="range" min="0" max="30" step="1" value="${DEFAULT_TILT}" aria-label="Kemiringan kamera dalam derajat" class="obs-slider w-28" />
                    <span data-role="tilt-readout" class="w-8 text-right font-mono text-slate-300">${DEFAULT_TILT}°</span>
                  </label>
                  <button data-role="btn-observer" type="button" class="rounded-lg px-3 py-1.5 text-xs font-medium text-sky-200 transition hover:bg-sky-400/10" title="Kembalikan kamera ke garis pandang pengamat sejati (0°)">Pandangan Pengamat</button>
                  <p data-role="scale-note" class="min-w-0 text-xs leading-relaxed text-[#8ea5c4]"></p>
                </div>
              </div>
            </div>
          </section>
        </div>
      `;

      const q = (role) => this.root.querySelector(`[data-role="${role}"]`);
      this.els = {
        stageShell: q("stage-shell"),
        stageCanvas: q("stage-canvas"),
        hudTop: q("hud-top"),
        hudBottom: q("hud-bottom"),
        title: q("instrument-title"),
        spectralBadge: q("spectral-badge"),
        stageReadout: q("stage-readout"),
        fluxReadout: q("flux-readout"),
        notices: q("notices"),
        curveShell: q("curve-shell"),
        curveCanvas: q("curve-canvas"),
        tooltip: q("curve-tooltip"),
        legendGeom: q("legend-geom"),
        legendNoise: q("legend-noise"),
        legendNoiseText: q("legend-noise-text"),
        telPeriod: q("tel-period"),
        telDur: q("tel-dur"),
        telDepth: q("tel-depth"),
        telK: q("tel-k"),
        telArs: q("tel-ars"),
        telB: q("tel-b"),
        phaseSlider: q("phase-slider"),
        phaseReadout: q("phase-readout"),
        btnPlay: q("btn-play"),
        btnT1: q("btn-t1"),
        btnT0: q("btn-t0"),
        btnT4: q("btn-t4"),
        speedSelect: q("speed-select"),
        btnViewZoom: q("btn-view-zoom"),
        btnViewFull: q("btn-view-full"),
        btnScaleEnh: q("btn-scale-enh"),
        btnScaleTrue: q("btn-scale-true"),
        chkNoise: q("chk-noise"),
        tiltSlider: q("tilt-slider"),
        tiltReadout: q("tilt-readout"),
        btnObserver: q("btn-observer"),
        scaleNote: q("scale-note"),
      };
      // Safe textContent: the title may originate from the ?target_label= URL parameter.
      this.els.title.textContent = String(this.options.title || "");
      this.els.btnPlay.textContent = this.state.playing ? "Jeda" : "Putar";
      this.els.btnPlay.setAttribute("aria-pressed", String(this.state.playing));
      this.cctx = this.els.curveCanvas.getContext("2d");
    }

    _setText(key, el, value) {
      if (this.txt[key] !== value) {
        this.txt[key] = value;
        el.textContent = value;
      }
    }

    /* =================================================================== *
     *                              Events                                  *
     * =================================================================== */
    _hwTarget() {
      if (!this.model) return 0.05;
      return this.state.viewMode === "full" ? 0.5 : this.model.zoomHalfWindow;
    }

    _activePhase() {
      return this.state.hoverPhase !== null && !this.state.draggingStage
        ? this.state.hoverPhase
        : this.state.phase;
    }

    _markDirty() {
      this.dirty = true;
    }

    _pause() {
      this.state.playing = false;
      this.els.btnPlay.textContent = "Putar";
      this.els.btnPlay.setAttribute("aria-pressed", "false");
    }

    _seg(on, off) {
      on.className = SEG_ON;
      on.setAttribute("aria-pressed", "true");
      off.className = SEG_OFF;
      off.setAttribute("aria-pressed", "false");
    }

    _bindEvents() {
      const e = this.els;

      e.btnPlay.addEventListener("click", () => {
        this.state.playing = !this.state.playing;
        e.btnPlay.textContent = this.state.playing ? "Jeda" : "Putar";
        e.btnPlay.setAttribute("aria-pressed", String(this.state.playing));
        this.lastTs = null;
      });

      const jumpTo = (ph) => {
        this._pause();
        this.state.phase = ph;
        this._syncSlider();
        this._markDirty();
      };
      e.btnT1.addEventListener("click", () => this.model && jumpTo(this.model.t1Phase));
      e.btnT0.addEventListener("click", () => jumpTo(0));
      e.btnT4.addEventListener("click", () => this.model && jumpTo(this.model.t4Phase));

      e.speedSelect.addEventListener("change", () => {
        this.state.speed = Number.parseFloat(e.speedSelect.value) || 1.0;
      });

      e.phaseSlider.addEventListener("input", () => {
        this._pause();
        this.state.phase = (Number(e.phaseSlider.value) / 1000) * (this.anim.hw || this._hwTarget());
        this._markDirty();
      });

      e.btnViewZoom.addEventListener("click", () => {
        this.state.viewMode = "zoom";
        this._seg(e.btnViewZoom, e.btnViewFull);
        if (this.model && Math.abs(this.state.phase) > this._hwTarget()) this.state.phase = 0;
        this._markDirty();
      });
      e.btnViewFull.addEventListener("click", () => {
        this.state.viewMode = "full";
        this._seg(e.btnViewFull, e.btnViewZoom);
        this._markDirty();
      });

      e.btnScaleEnh.addEventListener("click", () => {
        this.state.scaleMode = "enhanced";
        this._seg(e.btnScaleEnh, e.btnScaleTrue);
        this._markDirty();
      });
      e.btnScaleTrue.addEventListener("click", () => {
        this.state.scaleMode = "true";
        this._seg(e.btnScaleTrue, e.btnScaleEnh);
        this._markDirty();
      });

      e.chkNoise.addEventListener("change", () => {
        this.state.showNoise = e.chkNoise.checked;
        e.legendNoise.classList.toggle("hidden", !this.state.showNoise);
        e.legendNoise.classList.toggle("inline-flex", this.state.showNoise);
        this._markDirty();
      });

      e.tiltSlider.addEventListener("input", () => {
        this.anim.tiltTarget = Number(e.tiltSlider.value);
        this._syncTiltUi();
        this._markDirty();
      });
      e.btnObserver.addEventListener("click", () => {
        this.anim.tiltTarget = this.anim.tiltTarget > 0.5 ? 0 : DEFAULT_TILT;
        e.tiltSlider.value = String(this.anim.tiltTarget);
        this._syncTiltUi();
        this._markDirty();
      });

      /* ---- Stage: drag the planet along its orbit, cursor parallax ---- */
      const stage = e.stageCanvas;
      const stagePhase = (ev) => {
        const r = stage.getBoundingClientRect();
        const hw = this._hwTarget();
        return clamp(this.scene.phaseFromStageX(ev.clientX - r.left), -hw, hw);
      };
      stage.addEventListener("pointerdown", (ev) => {
        stage.setPointerCapture(ev.pointerId);
        stage.style.cursor = "grabbing";
        this.state.draggingStage = true;
        this._pause();
        this.state.phase = stagePhase(ev);
        this._syncSlider();
        this._markDirty();
      });
      stage.addEventListener("pointermove", (ev) => {
        const r = stage.getBoundingClientRect();
        if (!this.reduced) {
          this.scene.setParallax(((ev.clientX - r.left) / r.width - 0.5) * 2, ((ev.clientY - r.top) / r.height - 0.5) * 2);
        }
        if (this.state.draggingStage) {
          this.state.phase = stagePhase(ev);
          this._syncSlider();
        }
        this._markDirty();
      });
      const endStageDrag = () => {
        this.state.draggingStage = false;
        stage.style.cursor = "";
      };
      stage.addEventListener("pointerup", endStageDrag);
      stage.addEventListener("pointercancel", endStageDrag);
      stage.addEventListener("pointerleave", () => {
        this.scene.setParallax(0, 0);
        this._markDirty();
      });

      /* ---- Light curve: hover preview, drag, keyboard ---- */
      const cv = e.curveCanvas;
      const curvePhase = (ev) => {
        const r = cv.getBoundingClientRect();
        const L = this._curveLayout(r.width, r.height);
        const frac = clamp((ev.clientX - r.left - L.left) / L.plotW, 0, 1);
        const hw = this.anim.hw || this._hwTarget();
        return -hw + frac * 2 * hw;
      };
      cv.addEventListener("pointerdown", (ev) => {
        cv.setPointerCapture(ev.pointerId);
        this.state.draggingCurve = true;
        this._pause();
        const ph = curvePhase(ev);
        this.state.phase = ph;
        this.state.hoverPhase = ph;
        this._syncSlider();
        this._showTooltip(ev, ph);
        this._markDirty();
      });
      cv.addEventListener("pointermove", (ev) => {
        const ph = curvePhase(ev);
        this.state.hoverPhase = ph;
        if (this.state.draggingCurve) {
          this.state.phase = ph;
          this._syncSlider();
        }
        this._showTooltip(ev, ph);
        this._markDirty();
      });
      const endCurveDrag = () => {
        this.state.draggingCurve = false;
      };
      cv.addEventListener("pointerup", endCurveDrag);
      cv.addEventListener("pointercancel", endCurveDrag);
      cv.addEventListener("pointerleave", () => {
        this.state.draggingCurve = false;
        this.state.hoverPhase = null;
        e.tooltip.classList.add("hidden");
        this._markDirty();
      });
      cv.addEventListener("keydown", (ev) => {
        const hw = this._hwTarget();
        const step = ((2 * hw) / 80) * (ev.shiftKey ? 5 : 1);
        if (ev.key === "ArrowLeft" || ev.key === "ArrowRight") {
          ev.preventDefault();
          this._pause();
          this.state.phase = clamp(this.state.phase + (ev.key === "ArrowRight" ? step : -step), -hw, hw);
          this._syncSlider();
          this._markDirty();
        }
      });

      if (typeof ResizeObserver !== "undefined") {
        this._ro = new ResizeObserver(() => this._resize());
        this._ro.observe(e.stageCanvas);
        this._ro.observe(e.hudBottom);
        this._ro.observe(e.curveCanvas);
      }
      if (typeof IntersectionObserver !== "undefined") {
        this._io = new IntersectionObserver((entries) => {
          this.visible = entries.some((en) => en.isIntersecting);
          if (this.visible) {
            this.lastTs = null;
            this._markDirty();
          }
        });
        this._io.observe(this.root);
      }
      this._onVis = () => {
        this.lastTs = null;
      };
      document.addEventListener("visibilitychange", this._onVis);
    }

    _syncTiltUi() {
      const t = this.anim.tiltTarget;
      this.els.tiltReadout.textContent = `${Math.round(t)}°`;
      this.els.btnObserver.textContent = t > 0.5 ? "Pandangan Pengamat" : "Pandangan Sinematik";
    }

    _syncSlider() {
      const hw = this.anim.hw || this._hwTarget();
      const norm = clamp(this.state.phase / Math.max(hw, 1e-6), -1, 1);
      this.els.phaseSlider.value = String(Math.round(norm * 1000));
    }

    _resize() {
      if (!this.scene) return;
      const e = this.els;
      const rect = e.stageCanvas.getBoundingClientRect();
      if (rect.width < 10) return;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const overlay = getComputedStyle(e.hudBottom).position === "absolute";
      this.scene.resize(rect.width, rect.height, dpr, {
        top: rect.width < 640 ? 96 : 62,
        bottom: overlay ? e.hudBottom.offsetHeight + 8 : 24,
      });
      this._markDirty();
      // Immediately repaint after canvas buffer reset so resize never flashes a blank frame
      if (this.model) {
        this._drawStage();
        this._drawCurve();
      }
    }

    /* =================================================================== *
     *                            Model updates                             *
     * =================================================================== */
    updateParameters(featureValues) {
      if (!global.ExoTransitPhysics || !this.scene) return;
      this.model = global.ExoTransitPhysics.buildTransitModel(featureValues, this.options.defaults);
      const m = this.model;
      this.cached.zoom = m.sampleCurve(m.zoomHalfWindow, 361);
      this.cached.full = m.sampleCurve(0.5, 481);
      this.scene.setModel(m);
      if (this.anim.hw === null) this.anim.hw = this._hwTarget();
      if (Math.abs(this.state.phase) > this._hwTarget()) this.state.phase = 0;
      this._updateTelemetryDom();
      this._resize();
      this._syncSlider();
      this._markDirty();
    }

    _updateTelemetryDom() {
      const m = this.model;
      const e = this.els;
      e.spectralBadge.textContent = `${m.starStyle.spectral.split(" (")[0]} · ${Math.round(m.stTeff)} K`;
      e.telPeriod.innerHTML = `${formatCompact(m.periodDays, 2)}<span class="obs-unit">hari</span>`;
      e.telDur.innerHTML = `${formatCompact(m.durationHr, 2)} / ${formatCompact(m.tMaxHr, 2)}<span class="obs-unit">jam</span>`;
      e.telDepth.innerHTML = `${Math.round(m.depthPpm).toLocaleString("id-ID")}<span class="obs-unit">ppm</span>`;
      e.telK.textContent = m.kGeom.toFixed(4);
      e.telArs.textContent = formatCompact(m.aOverRs, 2);
      e.telB.innerHTML = `${m.impactParameter.toFixed(2)}${m.isGrazing ? '<span class="obs-unit">· V</span>' : ""}`;

      e.legendGeom.classList.toggle("hidden", !m.hasDepthMismatch);
      e.legendGeom.classList.toggle("inline-flex", m.hasDepthMismatch);
      e.legendNoiseText.textContent = `Noise sintetis (~${m.noiseSigmaPpm} ppm)`;

      e.notices.innerHTML = "";
      if (m.notices && m.notices.length > 0) {
        e.notices.classList.remove("hidden");
        m.notices.forEach((n) => {
          const div = document.createElement("div");
          div.className =
            n.level === "warning"
              ? "text-xs pl-3.5 py-1.5 border-l-2 border-amber-400/80 text-amber-100/95 leading-relaxed"
              : "text-xs pl-3.5 py-1.5 border-l-2 border-sky-400/70 text-sky-100/90 leading-relaxed";
          const code = document.createElement("strong");
          code.className = "font-mono text-xs mr-2 " + (n.level === "warning" ? "text-[#dfb255]" : "text-[#7db2f0]");
          code.textContent = n.code;
          div.appendChild(code);
          div.appendChild(document.createTextNode(n.text));
          e.notices.appendChild(div);
        });
      } else {
        e.notices.classList.add("hidden");
      }
      this._syncTiltUi();
    }

    _updateScaleNote() {
      const m = this.model;
      const sc = this.scene.lastScale;
      const k = m.kVis.toFixed(3);
      const enhanced = this.state.scaleMode === "enhanced" && sc.factor > 1.08;
      const text = enhanced
        ? `Planet diperbesar ×${sc.factor.toFixed(1)} agar terlihat · cincin putus-putus = ukuran asli (Rp/R* = ${k})`
        : `Skala 1:1 · Rp/R* = ${k}${sc.factor > 1.08 ? " (planet nyaris tak terlihat pada skala sebenarnya)" : ""}`;
      this._setText("scaleNote", this.els.scaleNote, text);
    }

    /* =================================================================== *
     *                           Animation loop                             *
     * =================================================================== */
    _tick(ts) {
      this.rafId = window.requestAnimationFrame(this._tick);
      if (document.hidden || !this.visible || !this.model) {
        this.lastTs = null;
        return;
      }
      const dt = this.lastTs === null ? 0.016 : Math.min(0.1, (ts - this.lastTs) / 1000);
      this.lastTs = ts;
      const a = this.anim;
      const k = this.reduced ? 1 : 1 - Math.exp(-dt * 9);

      // Tweens: phase window (log-domain), planet scale, camera tilt
      const hwT = this._hwTarget();
      const lnR = Math.log(hwT / a.hw);
      this.tweening = Math.abs(lnR) > 2e-3;
      if (this.tweening) {
        a.hw = Math.exp(Math.log(a.hw) + lnR * k);
        if (Math.abs(Math.log(hwT / a.hw)) <= 2e-3) {
          a.hw = hwT;
          this.tweening = false;
        }
        this._syncSlider();
        this.dirty = true;
      }
      const sT = this.state.scaleMode === "enhanced" ? 1 : 0;
      if (Math.abs(sT - a.scaleBlend) > 1e-3) {
        a.scaleBlend += (sT - a.scaleBlend) * k;
        this.dirty = true;
      } else if (a.scaleBlend !== sT) {
        a.scaleBlend = sT;
        this.dirty = true;
      }
      if (Math.abs(a.tiltTarget - a.tilt) > 0.02) {
        a.tilt += (a.tiltTarget - a.tilt) * k;
        this.dirty = true;
      } else if (a.tilt !== a.tiltTarget) {
        a.tilt = a.tiltTarget;
        this.dirty = true;
      }

      if (this.state.playing && !this.state.draggingStage && !this.state.draggingCurve) {
        const hw = a.hw;
        this.state.phase += ((2.0 * hw) / 8.0) * this.state.speed * dt;
        if (this.state.phase > hw) this.state.phase = -hw;
        this._syncSlider();
        this.dirty = true;
      }

      if (!this.reduced) {
        this.clock += dt;
        this._drawStage();
        if (this.dirty) this._drawCurve();
      } else if (this.dirty) {
        this._drawStage();
        this._drawCurve();
      }
      this.dirty = false;
    }

    _drawStage() {
      const m = this.model;
      const act = this._activePhase();
      const wrapped = ((act + 0.5) % 1.0 + 1.0) % 1.0 - 0.5;
      const flux = m.fluxAtPhase(wrapped);
      const dim = clamp(1 - 2.4 * (1 - flux), 0.5, 1);
      // Calm halo lift + brass viewfinder while the user scrubs the stage or light curve
      const scrubbing = !this.reduced && (this.state.draggingStage || this.state.draggingCurve);
      this._glow += ((scrubbing ? 1 : 0) - this._glow) * 0.1;
      this.root.classList.toggle("is-scrubbing", scrubbing);
      this.scene.render({
        phase: act,
        flux,
        dim,
        tiltDeg: this.anim.tilt,
        scaleBlend: this.anim.scaleBlend,
        glowBoost: this._glow,
        time: this.clock,
      });

      const decimals = 1 - m.depthFrac > 0.99 ? 5 : 4;
      const ppm = Math.round((1 - flux) * 1e6);
      this._setText("stage", this.els.stageReadout, m.stageAtPhase(wrapped));
      this._setText("flux", this.els.fluxReadout, `F ${flux.toFixed(decimals)} · −${ppm.toLocaleString("id-ID")} ppm`);
      const ph = clamp(act, -0.5, 0.5);
      this._setText("phase", this.els.phaseReadout, `${ph >= 0 ? "+" : "−"}${Math.abs(ph).toFixed(4)}`);
      this.els.curveCanvas.setAttribute("aria-valuenow", ph.toFixed(4));
      this._updateScaleNote();
    }

    /* =================================================================== *
     *                           Light curve                                *
     * =================================================================== */
    _curveLayout(w, h) {
      const left = w < 520 ? 62 : 74;
      const right = w < 520 ? 16 : 28;
      return {
        top: 38,
        right,
        bottom: 56,
        left,
        plotW: Math.max(40, w - left - right),
        plotH: Math.max(40, h - 38 - 56),
      };
    }

    _syncCanvas(canvas) {
      const rect = canvas.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
      const w = Math.max(240, Math.round(rect.width));
      const h = Math.max(150, Math.round(rect.height));
      const W = Math.round(w * dpr);
      const H = Math.round(h * dpr);
      if (canvas.width !== W || canvas.height !== H) {
        canvas.width = W;
        canvas.height = H;
      }
      return { w, h, dpr };
    }

    _curveFor(hw) {
      const m = this.model;
      if (Math.abs(Math.log(hw / m.zoomHalfWindow)) < 2e-3) return this.cached.zoom;
      if (Math.abs(hw - 0.5) < 2e-3) return this.cached.full;
      return m.sampleCurve(hw, 241);
    }

    _fmtPhase(ph, hw) {
      if (Math.abs(ph) < 1e-12) return "0";
      const d = hw >= 0.2 ? 2 : hw >= 0.05 ? 3 : 4;
      return `${ph > 0 ? "+" : "−"}${Math.abs(ph).toFixed(d)}`;
    }

    _fmtTime(ph) {
      const hrs = ph * this.model.periodHr;
      const sign = hrs > 0 ? "+" : hrs < 0 ? "−" : "";
      const a = Math.abs(hrs);
      if (a < 1e-9) return "0 jam";
      if (a >= 48) return `${sign}${(a / 24).toFixed(1)} hari`;
      return `${sign}${a.toFixed(a < 10 ? 2 : 1)} jam`;
    }

    _drawCurve() {
      const m = this.model;
      if (!m) return;
      const { w, h, dpr } = this._syncCanvas(this.els.curveCanvas);
      const ctx = this.cctx;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);

      const pad = this._curveLayout(w, h);
      const plotW = pad.plotW;
      const plotH = pad.plotH;
      const curve = this._curveFor(this.anim.hw);
      const hw = curve.halfWindow;
      const yBottomPx = pad.top + plotH;

      // ---- Vertical range ----
      let fMin = 1.0 - m.depthFrac;
      if (curve.geomFluxes) {
        const gMin = Math.min(...curve.geomFluxes);
        fMin = Math.min(fMin, Math.max(1.0 - m.depthFrac * 3.0, gMin));
      }
      if (this.state.showNoise) fMin = Math.min(fMin, 1.0 - m.depthFrac - (m.noiseSigmaPpm / 1e6) * 2.4);
      const span = Math.max(2e-5, 1.0 - fMin);
      const yMin = Math.max(0.0, 1.0 - span * 1.24);
      const yMax = 1.0 + span * 0.22;
      const toX = (ph) => pad.left + ((ph + hw) / (2.0 * hw)) * plotW;
      const toY = (fl) => pad.top + ((yMax - fl) / Math.max(yMax - yMin, 1e-9)) * plotH;
      const yBase = toY(1.0);

      const act = clamp(this._activePhase(), -hw, hw);
      const D = Math.max(m.durationFraction, 1e-4);
      const sigma = D / 14;
      const inZone = (a, b) => act >= a && act <= b;

      // ---- Ingress / totality / egress zones ----
      const zones = [];
      if (!m.isGrazing && Math.abs(m.t2Phase) > 1e-6) {
        zones.push({ a: m.t1Phase, b: m.t2Phase, name: "Ingress" });
        zones.push({ a: m.t2Phase, b: m.t3Phase, name: "Totalitas" });
        zones.push({ a: m.t3Phase, b: m.t4Phase, name: "Egress" });
      } else {
        zones.push({ a: m.t1Phase, b: m.t4Phase, name: "Transit (V)" });
      }
      ctx.textAlign = "center";
      ctx.font = "600 10.5px 'Inter', system-ui, sans-serif";
      zones.forEach((z, i) => {
        const x0 = toX(Math.max(-hw, z.a));
        const x1 = toX(Math.min(hw, z.b));
        if (x1 <= x0) return;
        const mid = zones.length === 3 && i === 1;
        const active = inZone(z.a, z.b);
        ctx.fillStyle = `rgba(125,178,240,${(mid ? 0.08 : 0.04) + (active ? 0.06 : 0)})`;
        ctx.fillRect(x0, pad.top, Math.max(1.5, x1 - x0), plotH);
        if (x1 - x0 >= 64) {
          ctx.fillStyle = active ? "rgba(219,234,254,0.92)" : "rgba(142,165,196,0.65)";
          ctx.fillText(z.name.toUpperCase(), (x0 + x1) / 2, pad.top + 14);
        }
      });

      // ---- Horizontal grid & flux ticks ----
      const decimals = span < 0.001 ? 5 : span < 0.01 ? 4 : 3;
      ctx.font = "11px ui-monospace, SFMono-Regular, Consolas, Menlo, monospace";
      ctx.textAlign = "right";
      for (let i = 0; i <= 4; i++) {
        const val = yMax - (i / 4) * (yMax - yMin);
        const y = toY(val);
        ctx.strokeStyle = "rgba(148,184,232,0.08)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(pad.left, y);
        ctx.lineTo(w - pad.right, y);
        ctx.stroke();
        ctx.fillStyle = "#9cb3cf";
        ctx.fillText(val.toFixed(decimals), pad.left - 12, y + 3.5);
      }
      ctx.fillStyle = "#9cb3cf";
      ctx.font = "11px ui-monospace, SFMono-Regular, Consolas, Menlo, monospace";
      ctx.textAlign = "left";
      ctx.fillText("F / F₀", 14, pad.top - 16);

      // ---- Baseline ----
      ctx.strokeStyle = "rgba(148,163,184,0.3)";
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 5]);
      ctx.beginPath();
      ctx.moveTo(pad.left, yBase);
      ctx.lineTo(w - pad.right, yBase);
      ctx.stroke();
      ctx.setLineDash([]);

      // ---- Contact guide lines (glow when the planet touches them) ----
      if (hw < 0.2) {
        const lines = [{ ph: 0, lbl: "T₀", pri: 0, c: "125,211,252" }];
        lines.push({ ph: m.t1Phase, lbl: "T₁", pri: 1, c: "203,213,225" });
        lines.push({ ph: m.t4Phase, lbl: "T₄", pri: 1, c: "203,213,225" });
        if (!m.isGrazing && Math.abs(m.t2Phase) > 1e-6) {
          lines.push({ ph: m.t2Phase, lbl: "T₂", pri: 2, c: "203,213,225" });
          lines.push({ ph: m.t3Phase, lbl: "T₃", pri: 2, c: "203,213,225" });
        }
        lines.sort((a, b) => a.pri - b.pri);
        const lineXs = [];
        const lblXs = [];
        ctx.textAlign = "center";
        ctx.font = "11px ui-monospace, SFMono-Regular, Consolas, Menlo, monospace";
        for (const ln of lines) {
          const x = toX(ln.ph);
          if (x < pad.left + 3 || x > w - pad.right - 3) continue;
          if (lineXs.some((q) => Math.abs(q - x) < 3.2)) continue;
          lineXs.push(x);
          const glow = Math.exp(-Math.pow((act - ln.ph) / sigma, 2));
          if (glow > 0.03) {
            ctx.strokeStyle = `rgba(${ln.c},${0.28 * glow})`;
            ctx.lineWidth = 6;
            ctx.beginPath();
            ctx.moveTo(x, pad.top);
            ctx.lineTo(x, yBottomPx);
            ctx.stroke();
          }
          ctx.strokeStyle = `rgba(${ln.c},${0.22 + 0.6 * glow})`;
          ctx.lineWidth = 1;
          ctx.setLineDash([2, 3]);
          ctx.beginPath();
          ctx.moveTo(x, pad.top);
          ctx.lineTo(x, yBottomPx);
          ctx.stroke();
          ctx.setLineDash([]);
          if (!lblXs.some((q) => Math.abs(q - x) < 26)) {
            lblXs.push(x);
            ctx.fillStyle = `rgba(${ln.c},${0.6 + 0.4 * glow})`;
            ctx.fillText(ln.lbl, x, pad.top - 8);
          }
        }
      }

      // ---- Synthetic photometric scatter ----
      if (this.state.showNoise && curve.noisePts && !this.tweening) {
        const sig = (m.noiseSigmaPpm / 1e6) * (plotH / Math.max(yMax - yMin, 1e-9));
        ctx.strokeStyle = "rgba(203,213,225,0.13)";
        ctx.lineWidth = 1;
        ctx.fillStyle = "rgba(203,213,225,0.45)";
        for (const pt of curve.noisePts) {
          const nx = toX(pt.phase);
          const ny = toY(pt.flux);
          if (nx < pad.left || nx > w - pad.right || ny < pad.top || ny > yBottomPx) continue;
          ctx.beginPath();
          ctx.moveTo(nx, Math.max(pad.top, ny - sig));
          ctx.lineTo(nx, Math.min(yBottomPx, ny + sig));
          ctx.stroke();
          ctx.beginPath();
          ctx.arc(nx, ny, 1.9, 0, Math.PI * 2);
          ctx.fill();
        }
      }

      // ---- Geometric (Rp/R*)^2 comparison ----
      if (curve.geomFluxes) {
        ctx.strokeStyle = "rgba(251,191,36,0.8)";
        ctx.lineWidth = 1.5;
        ctx.setLineDash([5, 4]);
        ctx.beginPath();
        for (let i = 0; i < curve.phases.length; i++) {
          const x = toX(curve.phases[i]);
          const y = toY(Math.max(yMin, curve.geomFluxes[i]));
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
        ctx.setLineDash([]);
      }

      // ---- Soft vertical-gradient area under the model ----
      const xFirst = toX(curve.phases[0]);
      const xLast = toX(curve.phases[curve.phases.length - 1]);
      const area = ctx.createLinearGradient(0, yBase, 0, yBottomPx);
      area.addColorStop(0, "rgba(56,189,248,0.2)");
      area.addColorStop(1, "rgba(56,189,248,0)");
      ctx.fillStyle = area;
      ctx.beginPath();
      ctx.moveTo(xFirst, yBottomPx);
      for (let i = 0; i < curve.phases.length; i++) {
        ctx.lineTo(toX(curve.phases[i]), toY(curve.fluxes[i]));
      }
      ctx.lineTo(xLast, yBottomPx);
      ctx.closePath();
      ctx.fill();

      // ---- Glowing model line ----
      const tracePath = () => {
        ctx.beginPath();
        for (let i = 0; i < curve.phases.length; i++) {
          const x = toX(curve.phases[i]);
          const y = toY(curve.fluxes[i]);
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
      };
      ctx.lineJoin = "round";
      ctx.strokeStyle = "rgba(56,189,248,0.16)";
      ctx.lineWidth = 7;
      tracePath();
      ctx.stroke();
      ctx.save();
      ctx.shadowColor = "rgba(56,189,248,0.75)";
      ctx.shadowBlur = 10;
      ctx.strokeStyle = "#7dd3fc";
      ctx.lineWidth = 2.1;
      tracePath();
      ctx.stroke();
      ctx.restore();

      // ---- Synced cursor ----
      const curFlux = m.fluxAtPhase(act);
      const cx = toX(act);
      const cy = toY(curFlux);
      const guide = ctx.createLinearGradient(0, pad.top, 0, yBottomPx);
      guide.addColorStop(0, "rgba(52,211,153,0)");
      guide.addColorStop(0.5, "rgba(52,211,153,0.55)");
      guide.addColorStop(1, "rgba(52,211,153,0.1)");
      ctx.strokeStyle = guide;
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(cx, pad.top);
      ctx.lineTo(cx, yBottomPx);
      ctx.stroke();
      const halo = ctx.createRadialGradient(cx, cy, 0, cx, cy, 16);
      halo.addColorStop(0, "rgba(52,211,153,0.5)");
      halo.addColorStop(1, "rgba(52,211,153,0)");
      ctx.fillStyle = halo;
      ctx.fillRect(cx - 16, cy - 16, 32, 32);
      ctx.fillStyle = "#34d399";
      ctx.beginPath();
      ctx.arc(cx, cy, 4.6, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#f8fafc";
      ctx.lineWidth = 1.4;
      ctx.stroke();

      // ---- X axis: phase (top) + elapsed time (bottom) ----
      const ticks = plotW < 300 ? [-hw, 0, hw] : [-hw, -hw / 2, 0, hw / 2, hw];
      ctx.font = "11px ui-monospace, SFMono-Regular, Consolas, Menlo, monospace";
      ticks.forEach((t, idx) => {
        const tx = toX(t);
        ctx.textAlign = idx === 0 ? "left" : idx === ticks.length - 1 ? "right" : "center";
        ctx.fillStyle = "#94a3b8";
        ctx.fillText(this._fmtPhase(t, hw), tx, yBottomPx + 17);
        if (plotW >= 360) {
          ctx.fillStyle = "#8596ad";
          ctx.fillText(this._fmtTime(t), tx, yBottomPx + 31);
        }
      });
      ctx.textAlign = "center";
      ctx.fillStyle = "#94a3b8";
      ctx.font = "11.5px 'Inter', system-ui, sans-serif";
      const xTitle =
        hw >= 0.49
          ? `Fase orbit penuh φ (P = ${formatCompact(m.periodDays, 2)} hari)`
          : `Fase φ di sekitar transit (±${formatCompact(hw * m.periodHr, 1)} jam dari tengah transit)`;
      ctx.fillText(xTitle, pad.left + plotW / 2, h - 8);
    }

    _showTooltip(ev, ph) {
      if (!this.model) return;
      const m = this.model;
      const cv = this.els.curveCanvas;
      const shell = this.els.curveShell;
      const rect = cv.getBoundingClientRect();
      const srect = shell.getBoundingClientRect();
      const wrapped = ((ph + 0.5) % 1.0 + 1.0) % 1.0 - 0.5;
      const flux = m.fluxAtPhase(wrapped);
      const dropPpm = (1.0 - flux) * 1e6;
      const tip = this.els.tooltip;
      tip.innerHTML = `
        <div class="text-sky-300 font-semibold">${m.stageAtPhase(wrapped)}</div>
        <div class="flex justify-between gap-6"><span class="text-slate-400">Fase</span><span class="text-white">${ph >= 0 ? "+" : "−"}${Math.abs(ph).toFixed(5)}</span></div>
        <div class="flex justify-between gap-6"><span class="text-slate-400">Δt</span><span class="text-white">${this._fmtTime(ph)}</span></div>
        <div class="flex justify-between gap-6"><span class="text-slate-400">Fluks</span><span class="text-emerald-300">${flux.toFixed(6)}</span></div>
        <div class="flex justify-between gap-6"><span class="text-slate-400">Drop</span><span class="text-amber-200">${Math.round(dropPpm).toLocaleString("id-ID")} ppm</span></div>
      `;
      tip.classList.remove("hidden");
      const lx = ev.clientX - srect.left;
      const ly = ev.clientY - srect.top;
      const tw = tip.offsetWidth || 190;
      const th = tip.offsetHeight || 110;
      const left = lx > srect.width * 0.55 ? lx - tw - 16 : lx + 16;
      tip.style.left = `${clamp(left, 8, srect.width - tw - 8)}px`;
      tip.style.top = `${clamp(ly - th / 2, 8, Math.max(8, rect.bottom - srect.top - th - 8))}px`;
    }

    destroy() {
      if (this.rafId) window.cancelAnimationFrame(this.rafId);
      if (this._ro) this._ro.disconnect();
      if (this._io) this._io.disconnect();
      if (this._onVis) document.removeEventListener("visibilitychange", this._onVis);
    }
  }

  global.ExoTransitInstrument = {
    mount(rootEl, initialFeatures, options) {
      if (!rootEl) return null;
      return new TransitObservatoryInstrument(rootEl, initialFeatures, options);
    },
  };
})(window);
