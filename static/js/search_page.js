/**
 * Exoplantropy-v2 | Search Page Controller
 * Mounts the reusable ExoTransitInstrument directly inside the Spotlight
 * candidate profile using the searched NASA object's real parameters.
 */
(function () {
  "use strict";

  document.addEventListener("DOMContentLoaded", () => {
    const root = document.getElementById("search-transit-instrument");
    const dataEl = document.getElementById("search-spotlight-features-json");
    if (!root || !dataEl || !window.ExoTransitInstrument) return;

    try {
      const payload = JSON.parse(dataEl.textContent || "{}");
      window.ExoTransitInstrument.mount(root, payload.features || {}, {
        title: `Profil Fisik Orbit & Kurva Cahaya Sintetis | ${payload.label || "Kandidat"}`,
        compact: true,
      });
    } catch (err) {
      console.error("Failed to initialize spotlight transit instrument:", err);
    }
  });
})();
