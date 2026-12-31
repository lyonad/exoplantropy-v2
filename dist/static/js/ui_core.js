/**
 * Exoplantropy-v2 — Core UI Interactions
 * Handles accessible mobile navigation, educational glossary drawer,
 * form submission loading feedback, CSV dropzones, and client-side table sorting.
 */
(function () {
  "use strict";

  function initMobileNav() {
    const toggle = document.getElementById("mobile-menu-toggle");
    const menu = document.getElementById("mobile-menu");
    if (!toggle || !menu) return;

    const closeMenu = () => {
      menu.classList.add("hidden");
      toggle.setAttribute("aria-expanded", "false");
    };

    toggle.addEventListener("click", () => {
      const hidden = menu.classList.toggle("hidden");
      toggle.setAttribute("aria-expanded", String(!hidden));
    });

    menu.querySelectorAll("a").forEach((link) => {
      link.addEventListener("click", closeMenu);
    });

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && !menu.classList.contains("hidden")) {
        closeMenu();
        toggle.focus();
      }
    });
  }

  function initGlossaryDrawer() {
    const openBtns = document.querySelectorAll("[data-open-glossary]");
    const drawer = document.getElementById("glossary-drawer");
    const backdrop = document.getElementById("glossary-backdrop");
    const closeBtn = document.getElementById("glossary-close");
    if (!drawer) return;

    let lastFocused = null;

    const openDrawer = () => {
      lastFocused = document.activeElement;
      drawer.classList.remove("hidden");
      document.body.classList.add("overflow-hidden");
      closeBtn?.focus();
    };

    const closeDrawer = () => {
      drawer.classList.add("hidden");
      document.body.classList.remove("overflow-hidden");
      if (lastFocused && typeof lastFocused.focus === "function") {
        lastFocused.focus();
      }
    };

    openBtns.forEach((btn) => btn.addEventListener("click", openDrawer));
    backdrop?.addEventListener("click", closeDrawer);
    closeBtn?.addEventListener("click", closeDrawer);

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && !drawer.classList.contains("hidden")) {
        closeDrawer();
      }
    });
  }

  function initFormLoadingStates() {
    document.querySelectorAll("form[data-loading-form]").forEach((form) => {
      form.addEventListener("submit", (ev) => {
        if (ev.defaultPrevented) return;
        const btn = form.querySelector("button[type='submit'][data-loading-text]");
        if (!btn || btn.disabled) return;
        const loadingText = btn.getAttribute("data-loading-text") || "Memproses...";
        btn.disabled = true;
        btn.setAttribute("aria-busy", "true");
        btn.innerHTML = `<span class="obs-spinner mr-2 align-middle"></span><span>${loadingText}</span>`;
      });
    });
  }

  function initCsvDropzones() {
    document.querySelectorAll("[data-dropzone]").forEach((zone) => {
      const inputId = zone.getAttribute("data-dropzone-input");
      const labelEl = zone.querySelector("[data-dropzone-filename]");
      const input = inputId ? document.getElementById(inputId) : zone.querySelector("input[type='file']");
      if (!input) return;

      const updateFilename = () => {
        if (!labelEl) return;
        const file = input.files && input.files[0];
        if (file) {
          const kb = (file.size / 1024).toFixed(1);
          labelEl.textContent = `${file.name} (${kb} KB)`;
          labelEl.classList.remove("text-slate-400");
          labelEl.classList.add("text-sky-300", "font-medium");
          // Automatically toggle radio to upload when user drops or picks a file
          const uploadRadio = document.querySelector("input[name='data_source'][value='upload']");
          if (uploadRadio) uploadRadio.checked = true;
        } else {
          labelEl.textContent = "Tarik berkas .csv ke sini atau klik untuk memilih";
        }
      };

      input.addEventListener("change", updateFilename);

      ["dragenter", "dragover"].forEach((evt) => {
        zone.addEventListener(evt, (e) => {
          e.preventDefault();
          zone.classList.add("is-dragover");
        });
      });

      ["dragleave", "drop"].forEach((evt) => {
        zone.addEventListener(evt, (e) => {
          e.preventDefault();
          zone.classList.remove("is-dragover");
        });
      });

      zone.addEventListener("drop", (e) => {
        const files = e.dataTransfer && e.dataTransfer.files;
        if (files && files.length > 0) {
          try {
            const dt = new DataTransfer();
            dt.items.add(files[0]);
            input.files = dt.files;
            updateFilename();
          } catch (_) {
            // Fallback for browsers blocking programmatic FileList assignment
          }
        }
      });
    });
  }

  function initSortableTables() {
    document.querySelectorAll("table[data-sortable-table]").forEach((table) => {
      const tbody = table.querySelector("tbody");
      if (!tbody) return;
      const headers = Array.from(table.querySelectorAll("th.obs-sortable"));

      headers.forEach((th) => {
        th.addEventListener("click", () => {
          const colKey = th.getAttribute("data-sort-key");
          const sortType = th.getAttribute("data-sort-type") || "num";
          const currentDir = th.getAttribute("data-sort-dir");
          const nextDir = currentDir === "asc" ? "desc" : "asc";

          headers.forEach((h) => h.removeAttribute("data-sort-dir"));
          th.setAttribute("data-sort-dir", nextDir);

          const rows = Array.from(tbody.querySelectorAll("tr[data-sort-row]"));
          rows.sort((a, b) => {
            const rawA = a.getAttribute(`data-val-${colKey}`) || "";
            const rawB = b.getAttribute(`data-val-${colKey}`) || "";
            if (sortType === "num") {
              const na = Number.parseFloat(rawA);
              const nb = Number.parseFloat(rawB);
              const va = Number.isFinite(na) ? na : -Infinity;
              const vb = Number.isFinite(nb) ? nb : -Infinity;
              return nextDir === "asc" ? va - vb : vb - va;
            }
            return nextDir === "asc"
              ? rawA.localeCompare(rawB)
              : rawB.localeCompare(rawA);
          });

          const frag = document.createDocumentFragment();
          rows.forEach((row) => {
            frag.appendChild(row);
            const detailId = row.getAttribute("data-detail-row");
            if (detailId) {
              const detailRow = document.getElementById(detailId);
              if (detailRow) frag.appendChild(detailRow);
            }
          });
          tbody.appendChild(frag);
        });
      });
    });
  }

  function initVideoFacades() {
    document.querySelectorAll("[data-yt-facade]").forEach((stage) => {
      const videoId = (stage.getAttribute("data-yt-facade") || "").trim();
      if (!/^[A-Za-z0-9_-]{11}$/.test(videoId)) return;
      const title = stage.getAttribute("data-yt-title") || "Video ExoPlanTropy";
      const poster = stage.querySelector("[data-yt-poster]");
      if (poster) {
        poster.addEventListener("error", () => {
          if (!poster.dataset.fallbackUsed) {
            poster.dataset.fallbackUsed = "1";
            poster.src = `https://i.ytimg.com/vi/${videoId}/hqdefault.jpg`;
          } else {
            poster.classList.add("hidden");
          }
        });
      }

      const playBtn = stage.querySelector("[data-yt-play]");
      if (!playBtn) return;
      playBtn.addEventListener("click", () => {
        const iframe = document.createElement("iframe");
        iframe.src = `https://www.youtube-nocookie.com/embed/${videoId}?autoplay=1&rel=0&modestbranding=1`;
        iframe.title = title;
        iframe.className = "w-full h-full border-0";
        iframe.setAttribute(
          "allow",
          "accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
        );
        iframe.setAttribute("referrerpolicy", "strict-origin-when-cross-origin");
        iframe.allowFullscreen = true;
        stage.innerHTML = "";
        stage.appendChild(iframe);
      });
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    initMobileNav();
    initGlossaryDrawer();
    initFormLoadingStates();
    initCsvDropzones();
    initSortableTables();
    initVideoFacades();
  });
})();
