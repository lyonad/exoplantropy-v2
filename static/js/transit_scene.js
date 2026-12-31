/**
 * Exoplantropy-v2 — Semi-3D Transit Stage Renderer
 *
 * A dependency-free, HiDPI layered Canvas-2D renderer that turns the client-side
 * transit model (transit_physics.js) into a physically-honest "window into space":
 *
 *   - Cosmos: layered dust nebula tinted by the host star + 3 depth layers of
 *     sparse stars with cursor parallax.
 *   - Star: quadratic limb-darkened photosphere (u1, u2 from the model) coloured
 *     by T_eff, animated cellular granulation + supergranulation, layered corona,
 *     coronal streamers and thin prominences.
 *   - Planet: per-pixel lit sphere (crescent / half / gibbous depending on its
 *     true position), razor-sharp silhouette in transit with a thin backlit
 *     atmospheric rim whose hue & softness follow T_eq and size; self-luminous
 *     stellar companion for eclipsing-binary-like objects.
 *   - Orbit: semi-3D ellipse with true occlusion (back arc behind the star,
 *     front arc in front), comet trail, T1..T4 contact markers that glow when
 *     the planet crosses them.
 *
 * Geometry honesty: near the transit window the sky-plane position is EXACTLY the
 * model's  X = a_eff * sin(theta),  Y = b * cos(theta), so contact points T1..T4
 * coincide with the start/end of the flux drop. Outside the window the orbital
 * angle is eased (non-linear) so the full orbit fits on stage; the camera tilt
 * rotates the orbit about the transit chord and therefore never breaks contacts.
 */
(function (global) {
  "use strict";

  const PI = Math.PI;
  const TAU = PI * 2;
  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
  const lerp = (a, b, t) => a + (b - a) * t;
  const smoothstep = (a, b, x) => {
    const t = clamp((x - a) / (b - a), 0, 1);
    return t * t * (3 - 2 * t);
  };
  const mix3 = (a, b, t) => [lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t)];
  const rgba = (c, a) =>
    `rgba(${Math.round(clamp(c[0], 0, 255))},${Math.round(clamp(c[1], 0, 255))},${Math.round(clamp(c[2], 0, 255))},${a})`;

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

  /* ------------------------------------------------------------------ *
   * Effective temperature -> photospheric tint (ember red … blue-white) *
   * ------------------------------------------------------------------ */
  const TINT_KEYS = [
    [2200, [255, 92, 44]],
    [3000, [255, 124, 62]],
    [3500, [255, 152, 82]],
    [4200, [255, 188, 112]],
    [5000, [255, 212, 148]],
    [5778, [255, 230, 172]],
    [6500, [255, 243, 220]],
    [7500, [246, 247, 252]],
    [9000, [212, 227, 255]],
    [12000, [182, 207, 255]],
    [20000, [156, 188, 255]],
    [35000, [140, 176, 255]],
  ];

  function teffTint(teff) {
    const T = clamp(teff, 2200, 35000);
    for (let i = 1; i < TINT_KEYS.length; i++) {
      const [t1, c1] = TINT_KEYS[i];
      if (T <= t1 || i === TINT_KEYS.length - 1) {
        const [t0, c0] = TINT_KEYS[i - 1];
        const f = clamp((Math.log(T) - Math.log(t0)) / (Math.log(t1) - Math.log(t0)), 0, 1);
        return mix3(c0, c1, f);
      }
    }
    return [255, 230, 172];
  }

  /* ------------------------------------------------------------------ *
   * Tileable cellular (Worley) texture used for solar granulation       *
   * ------------------------------------------------------------------ */
  function makeCellTexture(size, cells, seed, contrast) {
    const cv = document.createElement("canvas");
    cv.width = cv.height = size;
    const c2d = cv.getContext("2d");
    const img = c2d.createImageData(size, size);
    const rng = mulberry32(seed);
    const n = cells * cells;
    const px = new Float32Array(n);
    const py = new Float32Array(n);
    const tone = new Float32Array(n);
    for (let gy = 0; gy < cells; gy++) {
      for (let gx = 0; gx < cells; gx++) {
        const i = gy * cells + gx;
        px[i] = (gx + 0.12 + 0.76 * rng()) / cells;
        py[i] = (gy + 0.12 + 0.76 * rng()) / cells;
        tone[i] = rng();
      }
    }
    const d = img.data;
    for (let y = 0; y < size; y++) {
      const fy = (y + 0.5) / size;
      const cyi = Math.floor(fy * cells);
      for (let x = 0; x < size; x++) {
        const fx = (x + 0.5) / size;
        const cxi = Math.floor(fx * cells);
        let f1 = 9;
        let f2 = 9;
        let ti = 0.5;
        for (let oy = -1; oy <= 1; oy++) {
          const ny = cyi + oy;
          const wy = ((ny % cells) + cells) % cells;
          const offy = (ny - wy) / cells;
          for (let ox = -1; ox <= 1; ox++) {
            const nx = cxi + ox;
            const wx = ((nx % cells) + cells) % cells;
            const offx = (nx - wx) / cells;
            const i = wy * cells + wx;
            const dx = (px[i] + offx - fx) * cells;
            const dy = (py[i] + offy - fy) * cells;
            const dd = Math.sqrt(dx * dx + dy * dy);
            if (dd < f1) {
              f2 = f1;
              f1 = dd;
              ti = tone[i];
            } else if (dd < f2) {
              f2 = dd;
            }
          }
        }
        const edge = clamp((f2 - f1) / 0.62, 0, 1);
        const v = Math.pow(edge, 0.65) * (0.78 + 0.22 * ti);
        const g = clamp(128 + (v - 0.62) * 255 * contrast, 0, 255);
        const o = (y * size + x) * 4;
        d[o] = d[o + 1] = d[o + 2] = g;
        d[o + 3] = 255;
      }
    }
    c2d.putImageData(img, 0, 0);
    return cv;
  }

  function makeBuffer() {
    const cv = document.createElement("canvas");
    return { cv, ctx: cv.getContext("2d") };
  }

  /* ================================================================== *
   *                           TransitScene                              *
   * ================================================================== */
  class TransitScene {
    constructor(canvas) {
      this.canvas = canvas;
      this.ctx = canvas.getContext("2d");
      this.star = makeBuffer();
      this.tex = makeBuffer();
      this.planetBuf = makeBuffer();
      this.planetImg = null;
      this.tiles = {
        fine: makeCellTexture(256, 38, 11, 0.78),
        coarse: makeCellTexture(256, 10, 29, 0.55),
      };
      this.patterns = null;

      this.w = 0;
      this.h = 0;
      this.dpr = 1;
      this.reserve = { top: 58, bottom: 70 };
      this.layers = [];
      this.par = { x: 0, y: 0, tx: 0, ty: 0 };
      this.m = null;
      this.tint = [255, 230, 172];
      this.lastScale = { factor: 1, trueR: 1, enhR: 1 };

      const rng = mulberry32(4242);
      this.rays = Array.from({ length: 10 }, (_, i) => ({
        a: (i / 10) * TAU + (rng() - 0.5) * 0.35,
        l: rng(),
        w: 0.16 + rng() * 0.14,
        p: rng() * TAU,
      }));
      this.proms = Array.from({ length: 3 }, (_, i) => ({
        a: (i / 3) * TAU + 0.7 + (rng() - 0.5) * 0.85,
        span: 0.12 + rng() * 0.11,
        h: 0.065 + rng() * 0.075,
        p: rng() * TAU,
      }));
    }

    /* ------------------------------ layout ----------------------------- */
    resize(cssW, cssH, dpr, reserve) {
      this.w = Math.max(240, Math.round(cssW));
      this.h = Math.max(220, Math.round(cssH));
      this.dpr = dpr || 1;
      if (reserve) this.reserve = reserve;
      const W = Math.round(this.w * this.dpr);
      const H = Math.round(this.h * this.dpr);
      if (this.canvas.width !== W || this.canvas.height !== H) {
        this.canvas.width = W;
        this.canvas.height = H;
      }
      this._layout();
      this._buildStarfield();
    }

    _layout() {
      const availH = Math.max(150, this.h - this.reserve.top - this.reserve.bottom);
      this.cx = this.w / 2;
      this.cy = this.reserve.top + availH / 2;
      const baseA = this.baseA || this.A || 4;
      const minStarR = Math.min(40, availH * 0.25);
      const maxFitA = Math.max(
        2.15 * (1 + (this.k || 0.05)),
        (this.w / 2 - 20) / Math.max(minStarR, 28)
      );
      const effA = clamp(Math.min(baseA, maxFitA), 1.9, 6.0);
      if (this.A !== effA) {
        this.A = effA;
        if (this.aEff) {
          this.s = this.aEff / this.A;
          this.Zamp = Math.sqrt(Math.max(0.04, this.A * this.A - (this.b || 0) * (this.b || 0)));
          this._buildMapping();
        }
      }
      this.R = Math.max(28, Math.min(availH * 0.27, (this.w / 2 - 20) / this.A));
    }

    _buildStarfield() {
      const { w, h, dpr } = this;
      const pad = 28;
      const defs = [
        { n: Math.round((w * h) / 15000), r: [0.35, 0.7], a: [0.22, 0.5], depth: 0.3, seed: 101 },
        { n: Math.round((w * h) / 28000), r: [0.5, 0.95], a: [0.32, 0.66], depth: 0.65, seed: 202 },
        { n: Math.round((w * h) / 80000), r: [0.8, 1.3], a: [0.55, 0.95], depth: 1.0, seed: 303, glow: true },
      ];
      this.layers = defs.map((def) => {
        const cv = document.createElement("canvas");
        cv.width = Math.round((w + pad * 2) * dpr);
        cv.height = Math.round((h + pad * 2) * dpr);
        const c = cv.getContext("2d");
        c.scale(dpr, dpr);
        const rng = mulberry32(def.seed);
        for (let i = 0; i < def.n; i++) {
          const x = rng() * (w + pad * 2);
          const y = rng() * (h + pad * 2);
          const r = lerp(def.r[0], def.r[1], rng());
          const a = lerp(def.a[0], def.a[1], rng());
          const tone = rng();
          const col = tone < 0.18 ? [190, 210, 255] : tone > 0.86 ? [255, 226, 190] : [236, 240, 250];
          if (def.glow && r > 1.05) {
            const g = c.createRadialGradient(x, y, 0, x, y, r * 5);
            g.addColorStop(0, rgba(col, a * 0.35));
            g.addColorStop(1, rgba(col, 0));
            c.fillStyle = g;
            c.fillRect(x - r * 5, y - r * 5, r * 10, r * 10);
          }
          c.fillStyle = rgba(col, a);
          c.beginPath();
          c.arc(x, y, r, 0, TAU);
          c.fill();
        }
        return { cv, depth: def.depth, pad };
      });
    }

    setParallax(nx, ny) {
      this.par.tx = clamp(nx, -1, 1);
      this.par.ty = clamp(ny, -1, 1);
    }

    /* ------------------------------ model ------------------------------ */
    setModel(m) {
      this.m = m;
      const k = m.kVis;
      const b = clamp(m.impactParameter, 0, 0.97);
      const sinPiD = Math.max(Math.sin(PI * m.durationFraction), 1e-5);
      const cosPiD = Math.cos(PI * m.durationFraction);
      const exactOuterSq = Math.max(1e-6, (1 + k) * (1 + k) - (b * cosPiD) * (b * cosPiD));
      const aEff = Math.sqrt(exactOuterSq) / sinPiD;
      const A0 = aEff <= 3.6 ? aEff : 3.6 + 0.5 * Math.log10(aEff / 3.6);

      this.k = k;
      this.b = b;
      this.aEff = aEff;
      this.baseA = clamp(Math.max(A0, 3.1 * (1 + k)), 1.9, 6.0);
      this.A = this.baseA;
      this.s = aEff / this.A;
      this.Zamp = Math.sqrt(Math.max(0.04, this.A * this.A - b * b));
      this._buildMapping();
      this._layout();

      this.tint = teffTint(m.stTeff);
      this._buildStarColors(m);
      this._buildPlanetKind(m);
    }

    _buildMapping() {
      const s = this.s;
      if (s < 1.2) {
        this.mapMode = 0;
        return;
      }
      this.mapMode = 1;
      const uj = 0.78;
      this.tj = Math.asin(uj / s);
      this.tdj = Math.asin(uj);
      this.r = 0.6;
      this.vj = Math.max(this.r + 0.05, (s * Math.cos(this.tj)) / Math.sqrt(1 - uj * uj));
      const dTot = PI - this.tj;
      const rem = PI - this.tdj - this.r * dTot;
      const dv = this.vj - this.r;
      const f = (tau) => dv * tau * (1 - Math.exp(-dTot / tau));
      let lo = 1e-4;
      let hi = 6;
      if (f(hi) < rem) {
        this.tau = hi;
      } else {
        for (let i = 0; i < 44; i++) {
          const mid = 0.5 * (lo + hi);
          if (f(mid) < rem) lo = mid;
          else hi = mid;
        }
        this.tau = 0.5 * (lo + hi);
      }
    }

    /** True orbital angle (0 = mid-transit) -> display angle on the compressed orbit. */
    _thetaToTd(theta) {
      const sg = theta < 0 ? -1 : 1;
      const t = Math.min(PI, Math.abs(theta));
      let td;
      if (this.mapMode === 0) {
        td = this.s * t + (PI - this.s * PI) * Math.pow(t / PI, 3);
      } else if (t <= this.tj) {
        td = Math.asin(clamp(this.s * Math.sin(t), -1, 1));
      } else {
        const d = t - this.tj;
        td = this.tdj + this.r * d + (this.vj - this.r) * this.tau * (1 - Math.exp(-d / this.tau));
      }
      return sg * Math.min(PI, td);
    }

    _tdToTheta(td) {
      const sg = td < 0 ? -1 : 1;
      const target = Math.min(PI, Math.abs(td));
      let lo = 0;
      let hi = PI;
      for (let i = 0; i < 42; i++) {
        const mid = 0.5 * (lo + hi);
        if (this._thetaToTd(mid) < target) lo = mid;
        else hi = mid;
      }
      return sg * 0.5 * (lo + hi);
    }

    /** Phase (−0.5..0.5) from a stage-relative x coordinate (css px). */
    phaseFromStageX(px) {
      const u = clamp((px - this.cx) / (this.R * this.A), -0.999, 0.999);
      return this._tdToTheta(Math.asin(u)) / TAU;
    }

    /** Projected sky/depth coordinates (units of R*) at display angle td. */
    _proj(td, kap) {
      const w = smoothstep(0.9, 2.2, Math.abs(td));
      const Y = this.b * Math.cos(td * w);
      const Z = this.Zamp * Math.cos(td);
      return { x: this.A * Math.sin(td), y: Y + kap * (Z - this.Zamp), d: Z, Y, Z };
    }

    _pose(phase, kap) {
      const wrapped = ((phase + 0.5) % 1.0 + 1.0) % 1.0 - 0.5;
      const theta = TAU * wrapped;
      const td = this._thetaToTd(theta);
      const p = this._proj(td, kap);
      p.td = td;
      p.wrapped = wrapped;
      return p;
    }

    _buildStarColors(m) {
      const t = this.tint;
      const T = m.stTeff;
      const hotFrac = smoothstep(6400, 9600, T);
      const core = mix3(t, [255, 253, 248], lerp(0.56, 0.72, hotFrac));
      // Warm stars deepen toward rich amber/crimson; hot A/B stars deepen toward luminous sapphire blue
      const warmLimb = [t[0], t[1] * 0.78, t[2] * 0.46];
      const hotLimb = [t[0] * 0.62, t[1] * 0.8, Math.min(255, t[2] * 1.02)];
      const limb = mix3(warmLimb, hotLimb, hotFrac);
      const u1 = m.u1;
      const u2 = m.u2;
      const stops = [];
      const N = 24;
      for (let i = 0; i <= N; i++) {
        const r = (i / N) * 0.9995;
        const mu = Math.sqrt(Math.max(0, 1 - r * r));
        const I = clamp(1 - u1 * (1 - mu) - u2 * (1 - mu) * (1 - mu), 0.06, 1);
        const hue = mix3(core, limb, Math.pow(1 - mu, 0.82));
        const kk = Math.pow(I, 0.9);
        stops.push([r, rgba([hue[0] * kk * 1.05, hue[1] * kk * 1.05, hue[2] * kk * 1.05], 1)]);
      }
      this.starStops = stops;
      this.coreCol = core;
      this.limbCol = limb;
      this.granAlpha = lerp(0.38, 0.13, smoothstep(5600, 9500, T));
      this.glowK = lerp(0.86, 1.15, smoothstep(3500, 9500, T));
      this.promK = clamp(1.15 - T / 7600, 0.12, 0.85);
      this.promCol = T < 6800 ? mix3(t, [255, 118, 72], 0.5) : mix3(t, [170, 206, 255], 0.5);
    }

    _buildPlanetKind(m) {
      const Rr = m.planetR;
      const T = m.eqTempK;
      const companion = Rr > 22;
      let base;
      let bandAmp;
      if (Rr < 1.6) {
        base = [158, 134, 118];
        bandAmp = 0.0;
      } else if (Rr < 3.2) {
        base = [142, 156, 166];
        bandAmp = 0.04;
      } else if (Rr < 6) {
        base = [118, 168, 204];
        bandAmp = 0.08;
      } else if (Rr < 14) {
        base = [224, 184, 136];
        bandAmp = 0.16;
      } else {
        base = [232, 204, 160];
        bandAmp = 0.12;
      }
      if (T > 1400) base = mix3(base, [78, 52, 42], clamp((T - 1400) / 1600, 0, 0.75));
      if (T < 220) base = mix3(base, [200, 214, 230], 0.35);

      let ringCol;
      if (T < 230) ringCol = [150, 208, 255];
      else if (T < 420) ringCol = mix3([150, 208, 255], [255, 236, 205], (T - 230) / 190);
      else if (T < 1000) ringCol = mix3([255, 236, 205], [255, 186, 120], (T - 420) / 580);
      else ringCol = mix3([255, 186, 120], [255, 118, 52], clamp((T - 1000) / 1200, 0, 1));

      const sq = Math.sqrt(Math.max(Rr, 0.05));
      this.pl = {
        companion,
        base,
        bandAmp,
        bandFreq: 7 + Math.min(Rr, 15) * 0.4,
        hot: clamp((T - 1100) / 1500, 0, 1),
        ringCol,
        ringI: clamp(0.55 + 0.1 * sq, 0.55, 1.05),
        ringExp: clamp(7.5 - 0.9 * sq, 3.2, 7.2),
        atmH: clamp(0.05 + 0.018 * sq, 0.05, 0.16),
        atmAmt: Rr < 1.6 ? 0.15 : 0.45,
        ember: [255, 100, 56],
      };
    }

    /* ------------------------------ render ----------------------------- */
    /**
     * view: { phase, flux, dim, tiltDeg, scaleBlend, time, animate }
     */
    render(view) {
      if (!this.m || !this.w) return;
      const ctx = this.ctx;
      const dpr = this.dpr;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.globalCompositeOperation = "source-over";
      ctx.globalAlpha = 1;

      this.par.x += (this.par.tx - this.par.x) * 0.07;
      this.par.y += (this.par.ty - this.par.y) * 0.07;

      const eps = (view.tiltDeg * PI) / 180;
      const kap = Math.sin(eps);
      const cosE = Math.cos(eps);
      const R = this.R;
      const trueR = this.k * R;
      const enhR = Math.max(trueR, clamp(0.075 * R, 5, 24));
      const baseR = lerp(trueR, enhR, view.scaleBlend);
      this.lastScale = { factor: enhR / Math.max(trueR, 1e-6), trueR, enhR };

      const pose = this._pose(view.phase, kap);
      const ps = 0.9 + 0.1 * clamp((pose.d / this.Zamp + 1) / 2, 0, 1);
      const pr = baseR * ps;

      this._drawCosmos(ctx);
      this._drawOrbit(ctx, kap, pose.td, "back");
      this._drawTrail(ctx, pose.td, kap, pr, "back");
      if (pose.d < 0) this._drawPlanet(ctx, pose, pr, kap, cosE, view, trueR);
      this._drawCorona(ctx, view);
      this._drawStarDisc(ctx, view);
      this._drawOrbit(ctx, kap, pose.td, "front");
      this._drawMarkers(ctx, kap, view.phase);
      this._drawTrail(ctx, pose.td, kap, pr, "front");
      if (pose.d >= 0) this._drawPlanet(ctx, pose, pr, kap, cosE, view, trueR);
      this._drawVignette(ctx);
    }

    /* ------------------------------ cosmos ----------------------------- */
    _drawCosmos(ctx) {
      const { w, h, cx, cy, R } = this;
      const px = this.par.x;
      const py = this.par.y;
      const bg = ctx.createLinearGradient(0, 0, 0, h);
      bg.addColorStop(0, "#040812");
      bg.addColorStop(1, "#071022");
      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, w, h);

      const neb = mix3([22, 44, 88], this.tint, 0.16);
      const blob = (x, y, r, col, a) => {
        const g = ctx.createRadialGradient(x, y, 0, x, y, r);
        g.addColorStop(0, rgba(col, a));
        g.addColorStop(0.55, rgba(col, a * 0.35));
        g.addColorStop(1, rgba(col, 0));
        ctx.fillStyle = g;
        ctx.fillRect(x - r, y - r, r * 2, r * 2);
      };
      blob(0.22 * w + px * 10, 0.32 * h + py * 6, 0.56 * w, neb, 0.08);
      blob(0.82 * w + px * 14, 0.72 * h + py * 8, 0.48 * w, mix3(neb, [16, 34, 70], 0.5), 0.065);
      blob(0.55 * w + px * 7, 0.08 * h + py * 4, 0.42 * w, neb, 0.045);

      // Faint dust lane
      ctx.save();
      ctx.translate(w * 0.5 + px * 18, h * 0.56 + py * 9);
      ctx.rotate(-0.3);
      ctx.scale(1, 0.14);
      const lane = ctx.createRadialGradient(0, 0, 0, 0, 0, w * 0.8);
      const laneCol = mix3(neb, [16, 36, 72], 0.55);
      lane.addColorStop(0, rgba(laneCol, 0.07));
      lane.addColorStop(1, rgba(laneCol, 0));
      ctx.fillStyle = lane;
      ctx.fillRect(-w, -w, w * 2, w * 2);
      ctx.restore();

      // Dust near the host star absorbs/re-emits a trace of its hue
      blob(cx, cy, R * 7.5, this.tint, 0.05);

      for (const L of this.layers) {
        ctx.drawImage(
          L.cv,
          -L.pad + px * L.depth * 14,
          -L.pad + py * L.depth * 9,
          this.w + L.pad * 2,
          this.h + L.pad * 2
        );
      }
    }

    _drawVignette(ctx) {
      const { w, h } = this;
      const g = ctx.createRadialGradient(w / 2, h / 2, Math.min(w, h) * 0.44, w / 2, h / 2, Math.max(w, h) * 0.8);
      g.addColorStop(0, "rgba(4,8,18,0)");
      g.addColorStop(1, "rgba(4,8,18,0.62)");
      ctx.fillStyle = g;
      ctx.fillRect(0, 0, w, h);
    }

    /* ------------------------------ corona ----------------------------- */
    _drawCorona(ctx, view) {
      const { cx, cy, R, tint } = this;
      const t = view.time;
      const dim = view.dim;
      const gk = this.glowK * dim * (1 + 0.5 * clamp(view.glowBoost || 0, 0, 1));
      const hot = mix3(tint, [255, 255, 255], 0.22);

      ctx.save();
      ctx.globalCompositeOperation = "lighter";

      // Tight, bright corona
      const outer = R * 4.8;
      const inner = R * 0.9;
      const g1 = ctx.createRadialGradient(cx, cy, inner, cx, cy, outer);
      const rr = [1.0, 1.06, 1.15, 1.3, 1.6, 2.1, 2.9, 4.8];
      const aa = [0.62, 0.4, 0.24, 0.13, 0.06, 0.027, 0.01, 0];
      for (let i = 0; i < rr.length; i++) {
        g1.addColorStop(clamp((rr[i] * R - inner) / (outer - inner), 0, 1), rgba(hot, aa[i] * gk));
      }
      ctx.fillStyle = g1;
      ctx.beginPath();
      ctx.arc(cx, cy, outer, 0, TAU);
      ctx.fill();

      // Broad atmospheric halo
      const hr = R * 8;
      const g2 = ctx.createRadialGradient(cx, cy, R, cx, cy, hr);
      g2.addColorStop(0, rgba(tint, 0.07 * gk));
      g2.addColorStop(0.45, rgba(tint, 0.022 * gk));
      g2.addColorStop(1, rgba(tint, 0));
      ctx.fillStyle = g2;
      ctx.beginPath();
      ctx.arc(cx, cy, hr, 0, TAU);
      ctx.fill();

      // Soft equatorial coronal plumes (gaseous, never sharp cartoon spikes)
      for (const ray of this.rays) {
        const ang = ray.a + t * 0.008;
        const len = R * (1.55 + ray.l * 0.95 + 0.22 * Math.sin(t * 0.18 + ray.p));
        const width = R * (0.42 + ray.w * 1.25);
        ctx.save();
        ctx.translate(cx, cy);
        ctx.rotate(ang);
        ctx.scale(len / R, width / R);
        const plume = ctx.createRadialGradient(R * 0.52, 0, 0, R * 0.52, 0, R * 0.56);
        plume.addColorStop(0, rgba(hot, 0.052 * gk));
        plume.addColorStop(0.5, rgba(tint, 0.02 * gk));
        plume.addColorStop(1, rgba(tint, 0));
        ctx.fillStyle = plume;
        ctx.beginPath();
        ctx.arc(R * 0.52, 0, R * 0.56, 0, TAU);
        ctx.fill();
        ctx.restore();
      }

      // Whisper-thin organic limb prominences
      ctx.lineCap = "round";
      for (const pr of this.proms) {
        const hA = pr.h * (0.72 + 0.28 * Math.sin(t * 0.22 + pr.p));
        const a0 = pr.a;
        const a1 = pr.a + pr.span;
        const P0 = [cx + Math.cos(a0) * R * 0.985, cy + Math.sin(a0) * R * 0.985];
        const P1 = [cx + Math.cos(a1) * R * 0.985, cy + Math.sin(a1) * R * 0.985];
        const am0 = a0 + pr.span * 0.25;
        const am1 = a0 + pr.span * 0.75;
        const C0 = [cx + Math.cos(am0) * R * (1 + hA * 1.75), cy + Math.sin(am0) * R * (1 + hA * 1.75)];
        const C1 = [cx + Math.cos(am1) * R * (1 + hA * 1.75), cy + Math.sin(am1) * R * (1 + hA * 1.75)];
        const path = () => {
          ctx.beginPath();
          ctx.moveTo(P0[0], P0[1]);
          ctx.bezierCurveTo(C0[0], C0[1], C1[0], C1[1], P1[0], P1[1]);
        };
        const k = this.promK * dim;
        ctx.strokeStyle = rgba(this.promCol, 0.045 * k);
        ctx.lineWidth = R * 0.045;
        path();
        ctx.stroke();
        ctx.strokeStyle = rgba(this.promCol, 0.11 * k);
        ctx.lineWidth = R * 0.014;
        path();
        ctx.stroke();
        ctx.strokeStyle = rgba(mix3(this.promCol, [255, 255, 255], 0.28), 0.24 * k);
        ctx.lineWidth = Math.max(0.6, R * 0.005);
        path();
        ctx.stroke();
      }
      ctx.restore();
    }

    /* ------------------------------ star ------------------------------- */
    _ensureBuf(buf, size) {
      if (buf.cv.width !== size || buf.cv.height !== size) {
        buf.cv.width = size;
        buf.cv.height = size;
      }
    }

    _layer(c, pat, ox, oy, scale, rot, alpha, comp, c0, span) {
      c.save();
      c.globalAlpha = alpha;
      c.globalCompositeOperation = comp;
      c.translate(c0, c0);
      c.rotate(rot);
      c.scale(scale, scale);
      c.translate(ox, oy);
      c.fillStyle = pat;
      const half = (span * 0.75) / scale;
      c.fillRect(-half - ox, -half - oy, half * 2, half * 2);
      c.restore();
    }

    _drawStarDisc(ctx, view) {
      const { cx, cy, R, dpr } = this;
      const Rd = Math.max(8, Math.round(R * dpr));
      const size = Rd * 2 + 6;
      this._ensureBuf(this.star, size);
      this._ensureBuf(this.tex, size);
      const sc = this.star.ctx;
      const tc = this.tex.ctx;
      const c0 = size / 2;
      const t = view.time;

      if (!this.patterns) {
        this.patterns = {
          fine: tc.createPattern(this.tiles.fine, "repeat"),
          coarse: tc.createPattern(this.tiles.coarse, "repeat"),
        };
      }

      // 1) Limb-darkened photosphere colour field
      sc.setTransform(1, 0, 0, 1, 0, 0);
      sc.globalCompositeOperation = "source-over";
      sc.globalAlpha = 1;
      sc.clearRect(0, 0, size, size);
      const base = sc.createRadialGradient(c0, c0, 0, c0, c0, Rd);
      for (const [off, col] of this.starStops) base.addColorStop(off, col);
      sc.fillStyle = base;
      sc.beginPath();
      sc.arc(c0, c0, Rd, 0, TAU);
      sc.fill();

      // 2) Granulation + supergranulation, drifting slowly and organically
      tc.setTransform(1, 0, 0, 1, 0, 0);
      tc.globalCompositeOperation = "source-over";
      tc.globalAlpha = 1;
      tc.clearRect(0, 0, size, size);
      const sc1 = Rd / 150;
      this._layer(tc, this.patterns.fine, t * 5.5, t * 1.8, sc1, 0, 1, "source-over", c0, size);
      this._layer(tc, this.patterns.coarse, -t * 2.2, t * 0.9, sc1 * 2.1, 0.5, 0.75, "overlay", c0, size);
      this._layer(tc, this.patterns.fine, t * 1.6, -t * 2.4, sc1 * 0.62, 1.1, 0.35, "overlay", c0, size);
      // Granulation foreshortens toward the limb: fade its contrast radially
      tc.globalCompositeOperation = "destination-in";
      const mask = tc.createRadialGradient(c0, c0, 0, c0, c0, Rd);
      mask.addColorStop(0, "rgba(0,0,0,1)");
      mask.addColorStop(0.7, "rgba(0,0,0,0.85)");
      mask.addColorStop(0.92, "rgba(0,0,0,0.45)");
      mask.addColorStop(1, "rgba(0,0,0,0.18)");
      tc.fillStyle = mask;
      tc.fillRect(0, 0, size, size);
      tc.globalCompositeOperation = "source-over";

      sc.save();
      sc.globalCompositeOperation = "overlay";
      sc.globalAlpha = this.granAlpha !== undefined ? this.granAlpha : 0.36;
      sc.drawImage(this.tex.cv, 0, 0);
      sc.restore();

      // 3) Luminous heart
      sc.save();
      sc.globalCompositeOperation = "lighter";
      const heart = sc.createRadialGradient(c0, c0, 0, c0, c0, Rd * 0.8);
      heart.addColorStop(0, rgba(this.coreCol, 0.13));
      heart.addColorStop(1, rgba(this.coreCol, 0));
      sc.fillStyle = heart;
      sc.beginPath();
      sc.arc(c0, c0, Rd * 0.8, 0, TAU);
      sc.fill();
      sc.restore();

      // 4) Anti-aliased limb cut
      sc.save();
      sc.globalCompositeOperation = "destination-in";
      const cut = sc.createRadialGradient(c0, c0, 0, c0, c0, Rd);
      cut.addColorStop(0, "rgba(0,0,0,1)");
      cut.addColorStop(clamp((Rd - 1.4) / Rd, 0, 0.999), "rgba(0,0,0,1)");
      cut.addColorStop(1, "rgba(0,0,0,0)");
      sc.fillStyle = cut;
      sc.fillRect(0, 0, size, size);
      sc.restore();

      ctx.drawImage(this.star.cv, cx - size / (2 * dpr), cy - size / (2 * dpr), size / dpr, size / dpr);

      // Chromospheric rim
      ctx.save();
      ctx.globalCompositeOperation = "lighter";
      ctx.strokeStyle = rgba(this.limbCol, 0.14 * view.dim);
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.arc(cx, cy, R * 0.998, 0, TAU);
      ctx.stroke();
      ctx.restore();
    }

    /* ------------------------------ orbit ------------------------------ */
    _drawOrbit(ctx, kap, tdPlanet, pass) {
      const { cx, cy, R } = this;
      const N = 200;
      let prev = null;
      ctx.save();
      ctx.lineCap = "round";
      for (let i = 0; i <= N; i++) {
        const td = -PI + (i / N) * TAU;
        const p = this._proj(td, kap);
        const sx = cx + p.x * R;
        const sy = cy + p.y * R;
        if (prev) {
          const d = (p.d + prev.d) / 2;
          const front = d >= 0;
          if ((pass === "front") === front) {
            let dd = td - tdPlanet;
            dd = Math.atan2(Math.sin(dd), Math.cos(dd));
            const near = Math.exp(-Math.pow(dd / 0.55, 2));
            let alpha;
            let col;
            if (front) {
              alpha = 0.2 + 0.42 * near;
              col = [160, 208, 255];
            } else {
              const depthFade = 1 - clamp(-d / this.Zamp, 0, 1);
              alpha = (0.05 + 0.11 * depthFade) * (0.6 + 0.4 * near);
              col = [120, 150, 204];
            }
            ctx.strokeStyle = rgba(col, alpha);
            ctx.lineWidth = front ? 1.25 : 1;
            ctx.beginPath();
            ctx.moveTo(prev.sx, prev.sy);
            ctx.lineTo(sx, sy);
            ctx.stroke();
          }
        }
        prev = { sx, sy, d: p.d };
      }
      ctx.restore();
    }

    _drawTrail(ctx, td0, kap, pr, pass) {
      const { cx, cy, R } = this;
      const N = 24;
      const step = 0.028;
      let prev = null;
      ctx.save();
      ctx.lineCap = "round";
      for (let j = 0; j <= N; j++) {
        const p = this._proj(td0 - j * step, kap);
        const sx = cx + p.x * R;
        const sy = cy + p.y * R;
        if (prev) {
          const front = (p.d + prev.d) / 2 >= 0;
          if ((pass === "front") === front) {
            const f = 1 - j / N;
            ctx.strokeStyle = rgba([150, 205, 255], 0.5 * Math.pow(f, 1.5));
            ctx.lineWidth = Math.max(0.8, pr * 1.2 * f);
            ctx.beginPath();
            ctx.moveTo(prev.sx, prev.sy);
            ctx.lineTo(sx, sy);
            ctx.stroke();
          }
        }
        prev = { sx, sy, d: p.d };
      }
      ctx.restore();
    }

    _drawMarkers(ctx, kap, phase) {
      const m = this.m;
      const { cx, cy, R } = this;
      const D = Math.max(m.durationFraction, 1e-4);
      const sigma = D / 12;
      const defs = [{ ph: 0, label: "T₀", pri: 0, c: [125, 211, 252] }];
      defs.push({ ph: m.t1Phase, label: "T₁", pri: 1, c: [203, 213, 225] });
      defs.push({ ph: m.t4Phase, label: "T₄", pri: 1, c: [203, 213, 225] });
      if (!m.isGrazing && Math.abs(m.t2Phase) > 1e-6) {
        defs.push({ ph: m.t2Phase, label: "T₂", pri: 2, c: [203, 213, 225] });
        defs.push({ ph: m.t3Phase, label: "T₃", pri: 2, c: [203, 213, 225] });
      }
      const wrap = (x) => ((x + 0.5) % 1.0 + 1.0) % 1.0 - 0.5;
      const items = defs.map((d) => {
        const td = this._thetaToTd(TAU * wrap(d.ph));
        const p = this._proj(td, kap);
        const dist = Math.abs(wrap(phase - d.ph));
        return { ...d, sx: cx + p.x * R, sy: cy + p.y * R, glow: Math.exp(-Math.pow(dist / sigma, 2)) };
      });
      items.sort((a, b) => a.pri - b.pri);

      const drawnTicks = [];
      const drawnLabels = [];
      ctx.save();
      ctx.textAlign = "center";
      ctx.font = "11px 'IBM Plex Mono', ui-monospace, monospace";
      for (const it of items) {
        if (drawnTicks.some((x) => Math.abs(x - it.sx) < 3.2)) continue;
        drawnTicks.push(it.sx);
        const g = it.glow;
        if (g > 0.04) {
          const halo = ctx.createRadialGradient(it.sx, it.sy, 0, it.sx, it.sy, 16);
          halo.addColorStop(0, rgba(it.c, 0.55 * g));
          halo.addColorStop(1, rgba(it.c, 0));
          ctx.fillStyle = halo;
          ctx.fillRect(it.sx - 16, it.sy - 16, 32, 32);
        }
        ctx.strokeStyle = rgba(it.c, 0.3 + 0.65 * g);
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(it.sx, it.sy - 7);
        ctx.lineTo(it.sx, it.sy + 7);
        ctx.stroke();

        if (!drawnLabels.some((x) => Math.abs(x - it.sx) < 28)) {
          drawnLabels.push(it.sx);
          const below = it.sy < this.h - this.reserve.bottom - 26;
          ctx.shadowColor = "rgba(2,4,10,0.9)";
          ctx.shadowBlur = 5;
          ctx.fillStyle = rgba(it.c, 0.5 + 0.5 * g);
          ctx.fillText(it.label, it.sx, below ? it.sy + 20 : it.sy - 14);
          ctx.shadowBlur = 0;
        }
      }
      ctx.restore();
    }

    /* ------------------------------ planet ----------------------------- */
    _drawPlanet(ctx, pose, pr, kap, cosE, view, trueR) {
      const { cx, cy, R, dpr } = this;
      const sx = cx + pose.x * R;
      const sy = cy + pose.y * R;
      if (sx < -80 || sx > this.w + 80 || sy < -80 || sy > this.h + 80) return;

      // Camera-space vector planet->star (for phase-correct lighting)
      const eps = Math.asin(clamp(kap, -1, 1));
      const rx = pose.x;
      const ry = pose.Y * cosE + pose.Z * Math.sin(eps);
      const rz = pose.Z * cosE - pose.Y * Math.sin(eps);
      const len = Math.max(1e-6, Math.hypot(rx, ry, rz));
      const L = [-rx / len, -ry / len, -rz / len];

      const Rd = pr * dpr;
      const pl = this.pl;
      const front = pose.d >= 0;
      const overStar = Math.hypot(sx - cx, sy - cy) < R + pr;

      if (Rd < 2.6) {
        // Sub-pixel scale: honest tiny disc
        ctx.save();
        ctx.fillStyle = front && overStar ? "rgba(2,4,10,0.96)" : rgba(mix3(pl.base, this.tint, 0.4), 0.95);
        ctx.beginPath();
        ctx.arc(sx, sy, Math.max(0.9, pr), 0, TAU);
        ctx.fill();
        ctx.restore();
      } else {
        const buf = this._paintPlanet(Rd, L, dpr);
        const sizeCss = buf.size / dpr;
        ctx.drawImage(buf.cv, sx - sizeCss / 2, sy - sizeCss / 2, sizeCss, sizeCss);
      }

      // Ghost ring: the planet's true size when the display is magnified
      const mag = pr / Math.max(trueR, 1e-6);
      if (mag > 1.25 && view.scaleBlend > 0.02) {
        ctx.save();
        ctx.strokeStyle = `rgba(226,232,240,${0.42 * view.scaleBlend})`;
        ctx.lineWidth = 1;
        ctx.setLineDash([2, 2.5]);
        ctx.beginPath();
        ctx.arc(sx, sy, Math.max(1.6, trueR), 0, TAU);
        ctx.stroke();
        ctx.restore();
      }
    }

    _paintPlanet(Rd, L, dpr) {
      const pl = this.pl;
      const atmH = pl.atmH * (pl.companion ? 2.2 : 1);
      const size = Math.ceil(Rd * (1 + atmH) * 2) + 6;
      const buf = this.planetBuf;
      this._ensureBuf(buf, size);
      const pc = buf.ctx;
      if (!this.planetImg || this.planetImg.width !== size) {
        this.planetImg = pc.createImageData(size, size);
      }
      const data = this.planetImg.data;
      const c = size / 2;
      const rhoMax = 1 + atmH;
      const rhoMax2 = rhoMax * rhoMax;

      const light = [this.tint[0] / 255, this.tint[1] / 255, this.tint[2] / 255];
      const base = pl.base;
      const Lx = L[0];
      const Ly = L[1];
      const Lz = L[2];
      const back = Math.max(0, -Lz);
      const ringCol = pl.ringCol;
      const ember = pl.ember;
      const hot = pl.hot;

      for (let y = 0; y < size; y++) {
        const v = (y + 0.5 - c) / Rd;
        for (let x = 0; x < size; x++) {
          const u = (x + 0.5 - c) / Rd;
          const rho2 = u * u + v * v;
          const idx = (y * size + x) * 4;
          if (rho2 > rhoMax2) {
            data[idx + 3] = 0;
            continue;
          }
          const rho = Math.sqrt(rho2);
          const cov = clamp((1 - rho) * Rd + 0.5, 0, 1);
          const w = Math.sqrt(Math.max(0, 1 - rho2));
          let r = 0;
          let g = 0;
          let b = 0;

          if (cov > 0) {
            const ndl = u * Lx + v * Ly + w * Lz;
            if (pl.companion) {
              // Self-luminous stellar companion: dim ember limb-darkened disc
              const mu = Math.max(0.0, w);
              const I = 0.2 + 0.52 * Math.pow(mu, 0.7);
              const lit = Math.max(0, ndl);
              r = ember[0] * I + base[0] * light[0] * lit * 0.35;
              g = ember[1] * I + base[1] * light[1] * lit * 0.35;
              b = ember[2] * I + base[2] * light[2] * lit * 0.35;
            } else {
              const band = 1 + pl.bandAmp * Math.sin(v * pl.bandFreq + 0.8 * Math.sin(u * 2.3));
              const alr = base[0] * band;
              const alg = base[1] * band;
              const alb = base[2] * band;
              const soft = smoothstep(-0.08, 0.2, ndl);
              const lit = Math.pow(Math.max(0, ndl), 0.85) * soft;
              r = alr * (light[0] * lit * 1.18 + 0.018);
              g = alg * (light[1] * lit * 1.18 + 0.026);
              b = alb * (light[2] * lit * 1.18 + 0.045);
              if (hot > 0) {
                const night = Math.pow(1 - lit, 1.5) * (0.35 + 0.65 * w) * hot * 0.55;
                r += 255 * night;
                g += 120 * night;
                b += 50 * night;
              }
              const atm = Math.pow(1 - w, 2.4);
              const scat = atm * clamp(ndl * 0.8 + 0.35, 0, 1) * pl.atmAmt;
              r += ringCol[0] * scat;
              g += ringCol[1] * scat;
              b += ringCol[2] * scat;
              const rim = Math.pow(1 - w, pl.ringExp) * back * pl.ringI;
              r += ringCol[0] * rim;
              g += ringCol[1] * rim;
              b += ringCol[2] * rim;
            }
          }

          // Outer atmospheric rim / halo (backlit in transit, self-glow for companions)
          let haloA = 0;
          if (rho > 0.97) {
            const f = clamp(1 - (rho - 1) / atmH, 0, 1);
            const amp = pl.companion ? 0.5 : pl.ringI * back;
            haloA = amp * Math.pow(f, pl.companion ? 2.0 : 2.6) * clamp((rho - 0.97) / 0.03, 0, 1);
          }
          const hc = pl.companion ? ember : ringCol;
          const aDisc = cov;
          const aOut = haloA * (1 - aDisc);
          const aTot = aDisc + aOut;
          if (aTot <= 0.002) {
            data[idx + 3] = 0;
            continue;
          }
          data[idx] = clamp((r * aDisc + hc[0] * aOut) / aTot, 0, 255);
          data[idx + 1] = clamp((g * aDisc + hc[1] * aOut) / aTot, 0, 255);
          data[idx + 2] = clamp((b * aDisc + hc[2] * aOut) / aTot, 0, 255);
          data[idx + 3] = clamp(aTot, 0, 1) * 255;
        }
      }
      pc.putImageData(this.planetImg, 0, 0);
      return { cv: buf.cv, size };
    }
  }

  global.ExoTransitScene = {
    create(canvas) {
      return new TransitScene(canvas);
    },
    teffTint,
  };
})(window);
