/* ============================================================================
 * ExoPlanTropy v2 | Virtualized 19,073-Target NASA Catalog Search Combobox
 * Zero-lag dropdown (60 FPS windowed rendering across all Kepler, K2 & TESS
 * objects). Works identically on live Flask and zero-backend Vercel static.
 * ============================================================================ */
(function () {
  "use strict";

  const INDEX_URL = "/static/data/search_index.json";
  const ROW_H = 46;
  const BUFFER = 6;
  const MISSION_NAMES = ["KEPLER", "K2", "TESS"];
  const HOST_PREFIX = ["KIC", "EPIC", "TIC"];
  const DISP_META = [
    { label: "Confirmed", cls: "is-conf" },
    { label: "Candidate", cls: "is-cand" },
    { label: "False Pos", cls: "is-fp" },
  ];

  let cachedIndexPromise = null;

  function esc(str) {
    return String(str == null ? "" : str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function normCompact(s) {
    return String(s || "").toLowerCase().replace(/[^a-z0-9.]/g, "");
  }

  function fmtInt(n) {
    return Number(n || 0).toLocaleString("id-ID");
  }

  function loadIndex() {
    if (!cachedIndexPromise) {
      cachedIndexPromise = fetch(INDEX_URL, { cache: "force-cache" })
        .then((res) => {
          if (!res.ok) throw new Error(`HTTP ${res.status}`);
          return res.json();
        })
        .then((raw) => {
          const rows = raw.rows || [];
          const items = new Array(rows.length);
          for (let i = 0; i < rows.length; i++) {
            const r = rows[i];
            const uid = r[0] || "";
            const mIdx = r[1] || 0;
            const dIdx = r[2] == null ? 1 : r[2];
            const alias = r[3] || "";
            const sid = r[4] || "";
            const isTess = mIdx === 2;
            const displayId = isTess ? `TOI ${uid}` : uid;
            const hostLabel = sid
              ? (/^(kic|epic|tic)\b/i.test(sid) ? sid : `${HOST_PREFIX[mIdx]} ${sid}`)
              : "";

            // Precompute fast lowercase & compact search keys
            const rawJoined = `${displayId} ${uid} ${alias} ${hostLabel} ${sid}`.toLowerCase();
            const compactJoined = normCompact(`${displayId}${alias}${hostLabel}`);
            const idLower = displayId.toLowerCase();
            const aliasLower = alias.toLowerCase();
            // Also allow KOI-short matching (e.g. "koi 87" -> K00087.01)
            let koiShort = "";
            if (mIdx === 0 && uid.startsWith("K")) {
              const stripped = uid.slice(1).replace(/^0+/, "");
              koiShort = `koi${stripped}`;
            }

            items[i] = {
              idx: i,
              uid,
              displayId,
              queryId: displayId,
              mIdx,
              dIdx,
              alias,
              hostLabel,
              rawJoined,
              compactJoined,
              idLower,
              aliasLower,
              koiShort,
            };
          }
          return {
            counts: raw.counts || [0, 0, 0],
            total: items.length,
            items,
          };
        })
        .catch((err) => {
          cachedIndexPromise = null;
          throw err;
        });
    }
    return cachedIndexPromise;
  }

  function highlightText(text, query) {
    if (!query || !text) return esc(text);
    const q = query.trim();
    if (q.length < 2) return esc(text);
    const idx = text.toLowerCase().indexOf(q.toLowerCase());
    if (idx < 0) return esc(text);
    return (
      esc(text.slice(0, idx)) +
      `<mark class="obs-cb-hl">${esc(text.slice(idx, idx + q.length))}</mark>` +
      esc(text.slice(idx + q.length))
    );
  }

  function attachCombobox(container) {
    const mode = container.getAttribute("data-target-combobox") || "navigate";
    const input = container.querySelector('input[type="search"], input[type="text"]');
    const form = container.tagName === "FORM" ? container : container.closest("form");
    if (!input) return;

    const anchor = container.classList.contains("obs-query-bar") ? container : input;
    const listId = `obs-cb-list-${Math.random().toString(36).slice(2, 8)}`;

    input.setAttribute("role", "combobox");
    input.setAttribute("aria-autocomplete", "list");
    input.setAttribute("aria-expanded", "false");
    input.setAttribute("aria-controls", listId);

    // Create portaled dropdown panel on document.body so overflow:clip never clips it
    const panel = document.createElement("div");
    panel.className = "obs-cb-panel";
    panel.hidden = true;
    panel.innerHTML = `
      <div class="obs-cb-head">
        <div class="obs-cb-tabs" role="tablist" aria-label="Filter misi NASA">
          <button type="button" class="obs-cb-tab is-active" data-cb-mission="-1" role="tab" aria-selected="true">Semua</button>
          <button type="button" class="obs-cb-tab" data-cb-mission="0" role="tab" aria-selected="false">Kepler</button>
          <button type="button" class="obs-cb-tab" data-cb-mission="2" role="tab" aria-selected="false">TESS</button>
          <button type="button" class="obs-cb-tab" data-cb-mission="1" role="tab" aria-selected="false">K2</button>
        </div>
        <span class="obs-cb-count" data-cb-count>Memuat...</span>
      </div>
      <div id="${listId}" class="obs-cb-list" role="listbox" aria-label="Daftar seluruh target NASA">
        <div class="obs-cb-spacer" data-cb-spacer></div>
      </div>
    `;
    document.body.appendChild(panel);

    const countEl = panel.querySelector("[data-cb-count]");
    const listEl = panel.querySelector(".obs-cb-list");
    const spacerEl = panel.querySelector("[data-cb-spacer]");
    const tabBtns = Array.from(panel.querySelectorAll("[data-cb-mission]"));

    let indexData = null;
    let isOpen = false;
    let missionFilter = -1; // -1 = all, 0 = KEPLER, 1 = K2, 2 = TESS
    let filtered = [];
    let activeIdx = -1;
    let lastQuery = "";
    let lastRangeKey = "";

    function positionPanel() {
      if (!isOpen) return;
      const rect = anchor.getBoundingClientRect();
      const vw = window.innerWidth;
      const vh = window.innerHeight;
      const width = Math.min(Math.max(rect.width, 320), vw - 24);
      let left = rect.left + window.scrollX;
      if (rect.left + width > vw - 12) {
        left = Math.max(12, vw - width - 12) + window.scrollX;
      }

      const heroSection = anchor.closest(".obs-hero");
      const topViewport = rect.bottom + 8;
      const headH = panel.querySelector(".obs-cb-head")?.offsetHeight || 44;
      let listHeight;
      if (heroSection) {
        const sectionBottom = heroSection.getBoundingClientRect().bottom;
        const limitBottom = Math.min(vh, sectionBottom);
        const availableListH = limitBottom - topViewport - headH - 2;
        listHeight = Math.max(46, availableListH);
      } else {
        const availableListH = vh - 16 - topViewport - headH - 2;
        listHeight = Math.max(120, Math.min(340, availableListH));
      }

      panel.style.width = `${Math.round(width)}px`;
      panel.style.left = `${Math.round(left)}px`;
      panel.style.top = `${Math.round(topViewport + window.scrollY)}px`;
      listEl.style.height = `${Math.round(listHeight)}px`;
      renderWindow(false);
    }

    function applyFilter() {
      if (!indexData) return;
      const rawQ = input.value.trim();
      const qLower = rawQ.toLowerCase();
      const qCompact = normCompact(rawQ);
      lastQuery = rawQ;

      const items = indexData.items;
      if (!rawQ) {
        if (missionFilter < 0) {
          filtered = items;
        } else {
          filtered = items.filter((it) => it.mIdx === missionFilter);
        }
      } else {
        const prefixHits = [];
        const subHits = [];
        for (let i = 0; i < items.length; i++) {
          const it = items[i];
          if (missionFilter >= 0 && it.mIdx !== missionFilter) continue;
          const startsId = it.idLower.startsWith(qLower) || (it.aliasLower && it.aliasLower.startsWith(qLower));
          if (startsId) {
            prefixHits.push(it);
          } else if (
            it.rawJoined.includes(qLower) ||
            (qCompact.length >= 2 && (it.compactJoined.includes(qCompact) || (it.koiShort && it.koiShort.includes(qCompact))))
          ) {
            subHits.push(it);
          }
        }
        filtered = prefixHits.concat(subHits);
      }

      activeIdx = rawQ && filtered.length > 0 ? 0 : -1;
      listEl.scrollTop = 0;
      lastRangeKey = "";

      if (rawQ) {
        countEl.textContent = `${fmtInt(filtered.length)} hasil`;
      } else {
        countEl.textContent = `${fmtInt(filtered.length)} target`;
      }
      renderWindow(true);
    }

    function renderWindow(force) {
      if (!isOpen) return;
      if (!indexData) {
        spacerEl.style.height = "auto";
        spacerEl.innerHTML = `<div class="obs-cb-empty"><span class="obs-spinner text-[#dfb255] mr-2"></span>Memuat indeks 19.073 target NASA...</div>`;
        return;
      }

      const total = filtered.length;
      if (total === 0) {
        spacerEl.style.height = "auto";
        spacerEl.innerHTML = `
          <div class="obs-cb-empty">
            <p class="text-[#eaf0f8] font-medium">Tidak ada kecocokan langsung untuk &ldquo;${esc(lastQuery)}&rdquo;</p>
            <p class="text-xs text-[#8ea5c4] mt-1">Tekan <strong class="text-[#dfb255]">Telusuri</strong> untuk menjalankan pencarian fuzzy toleran typo.</p>
          </div>`;
        lastRangeKey = "empty";
        return;
      }

      const viewH = listEl.clientHeight || 300;
      const scrollTop = listEl.scrollTop;
      const start = Math.max(0, Math.floor(scrollTop / ROW_H) - BUFFER);
      const end = Math.min(total, Math.ceil((scrollTop + viewH) / ROW_H) + BUFFER);
      const key = `${start}:${end}:${activeIdx}:${lastQuery}:${missionFilter}`;
      if (!force && key === lastRangeKey) return;
      lastRangeKey = key;

      spacerEl.style.height = `${total * ROW_H}px`;
      let html = "";
      for (let i = start; i < end; i++) {
        const it = filtered[i];
        const disp = DISP_META[it.dIdx] || DISP_META[1];
        const isActive = i === activeIdx;
        const mName = MISSION_NAMES[it.mIdx] || "NASA";
        html += `
          <button
            type="button"
            role="option"
            data-cb-idx="${i}"
            aria-selected="${isActive ? "true" : "false"}"
            class="obs-cb-row${isActive ? " is-active" : ""}"
            style="transform: translateY(${i * ROW_H}px);"
          >
            <span class="obs-cb-main">
              <span class="obs-cb-id">${highlightText(it.displayId, lastQuery)}</span>
              ${it.alias ? `<span class="obs-cb-alias">${highlightText(it.alias, lastQuery)}</span>` : ""}
              ${it.hostLabel ? `<span class="obs-cb-host">${highlightText(it.hostLabel, lastQuery)}</span>` : ""}
            </span>
            <span class="obs-cb-meta">
              <span class="obs-cb-mission is-m-${it.mIdx}">${mName}</span>
              <span class="obs-cb-disp ${disp.cls}">
                <span class="obs-cb-dot" aria-hidden="true"></span>
                <span>${disp.label}</span>
              </span>
            </span>
          </button>`;
      }
      spacerEl.innerHTML = html;
    }

    function scrollActiveIntoView() {
      if (activeIdx < 0) return;
      const top = activeIdx * ROW_H;
      const bottom = top + ROW_H;
      const viewTop = listEl.scrollTop;
      const viewH = listEl.clientHeight || 300;
      if (top < viewTop) {
        listEl.scrollTop = top;
      } else if (bottom > viewTop + viewH) {
        listEl.scrollTop = bottom - viewH;
      }
    }

    function selectItem(item) {
      if (!item) return;
      input.value = item.queryId;
      close();
      if (mode === "navigate") {
        window.location.href = `/search?q=${encodeURIComponent(item.queryId)}&dataset=all`;
      } else if (form) {
        if (typeof form.requestSubmit === "function") form.requestSubmit();
        else form.submit();
      }
    }

    function open() {
      if (!isOpen) {
        isOpen = true;
        panel.hidden = false;
        input.setAttribute("aria-expanded", "true");
        positionPanel();
      }
      if (!indexData) {
        renderWindow(true);
        loadIndex()
          .then((data) => {
            indexData = data;
            // Annotate mission tabs with exact catalog counts
            tabBtns.forEach((btn) => {
              const m = Number(btn.getAttribute("data-cb-mission"));
              if (m === -1) btn.textContent = `Semua (${fmtInt(data.total)})`;
              else if (m === 0) btn.textContent = `Kepler (${fmtInt(data.counts[0])})`;
              else if (m === 2) btn.textContent = `TESS (${fmtInt(data.counts[2])})`;
              else if (m === 1) btn.textContent = `K2 (${fmtInt(data.counts[1])})`;
            });
            applyFilter();
          })
          .catch(() => {
            countEl.textContent = "Gagal memuat";
            spacerEl.style.height = "auto";
            spacerEl.innerHTML = `<div class="obs-cb-empty">Indeks dropdown tidak dapat dimuat. Anda tetap bisa mengetik ID lalu klik <strong class="text-[#dfb255]">Telusuri</strong>.</div>`;
          });
      } else {
        applyFilter();
      }
    }

    function close() {
      if (!isOpen) return;
      isOpen = false;
      panel.hidden = true;
      input.setAttribute("aria-expanded", "false");
    }

    // Open on focus OR click directly on input / search bar
    input.addEventListener("focus", open);
    input.addEventListener("click", open);
    input.addEventListener("input", () => {
      if (!isOpen) open();
      else applyFilter();
    });

    if (anchor !== input) {
      anchor.addEventListener("click", (ev) => {
        if (ev.target.closest("button[type='submit']")) return;
        input.focus();
        open();
      });
    }

    // Keyboard navigation
    input.addEventListener("keydown", (ev) => {
      if (!isOpen && (ev.key === "ArrowDown" || ev.key === "ArrowUp")) {
        ev.preventDefault();
        open();
        return;
      }
      if (!isOpen) return;

      if (ev.key === "Escape") {
        ev.preventDefault();
        close();
      } else if (ev.key === "ArrowDown") {
        ev.preventDefault();
        if (filtered.length > 0) {
          activeIdx = activeIdx < filtered.length - 1 ? activeIdx + 1 : 0;
          scrollActiveIntoView();
          renderWindow(true);
        }
      } else if (ev.key === "ArrowUp") {
        ev.preventDefault();
        if (filtered.length > 0) {
          activeIdx = activeIdx > 0 ? activeIdx - 1 : filtered.length - 1;
          scrollActiveIntoView();
          renderWindow(true);
        }
      } else if (ev.key === "Enter" && activeIdx >= 0 && filtered[activeIdx]) {
        ev.preventDefault();
        selectItem(filtered[activeIdx]);
      }
    });

    // Virtualized scroll handler (throttled cleanly via rAF)
    let scrollRaf = 0;
    listEl.addEventListener("scroll", () => {
      if (scrollRaf) return;
      scrollRaf = window.requestAnimationFrame(() => {
        scrollRaf = 0;
        renderWindow(false);
      });
    });

    // Mission filter tab clicks (keep input focused & dropdown open)
    tabBtns.forEach((btn) => {
      btn.addEventListener("mousedown", (ev) => ev.preventDefault());
      btn.addEventListener("click", () => {
        missionFilter = Number(btn.getAttribute("data-cb-mission"));
        tabBtns.forEach((b) => {
          const active = b === btn;
          b.classList.toggle("is-active", active);
          b.setAttribute("aria-selected", active ? "true" : "false");
        });
        applyFilter();
        input.focus();
      });
    });

    // Option selection & hover sync
    spacerEl.addEventListener("mousedown", (ev) => ev.preventDefault());
    spacerEl.addEventListener("click", (ev) => {
      const rowBtn = ev.target.closest("[data-cb-idx]");
      if (!rowBtn) return;
      const idx = Number(rowBtn.getAttribute("data-cb-idx"));
      selectItem(filtered[idx]);
    });
    spacerEl.addEventListener("mousemove", (ev) => {
      const rowBtn = ev.target.closest("[data-cb-idx]");
      if (!rowBtn) return;
      const idx = Number(rowBtn.getAttribute("data-cb-idx"));
      if (idx !== activeIdx) {
        activeIdx = idx;
        spacerEl.querySelectorAll(".obs-cb-row.is-active").forEach((el) => {
          el.classList.remove("is-active");
          el.setAttribute("aria-selected", "false");
        });
        rowBtn.classList.add("is-active");
        rowBtn.setAttribute("aria-selected", "true");
      }
    });

    // Close on outside click
    document.addEventListener("mousedown", (ev) => {
      if (!isOpen) return;
      if (anchor.contains(ev.target) || panel.contains(ev.target)) return;
      close();
    });

    // Reposition cleanly on resize/scroll
    window.addEventListener("resize", positionPanel);
    window.addEventListener("scroll", positionPanel, { passive: true });
  }

  document.addEventListener("DOMContentLoaded", () => {
    document.querySelectorAll("[data-target-combobox]").forEach(attachCombobox);
  });
})();
