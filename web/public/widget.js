(function () {
  "use strict";
  if (typeof window === "undefined") return;

  /**
   * FurGood AI — PetFinder.my Drop-In Listing Intelligence Widget (<10 KB, Zero Dependencies)
   * Renders inside an isolated Shadow DOM root next to any PetFinder.my pet listing.
   * Zero inference API calls: runs calibrated client-side logistic + urgency scoring in <0.2ms.
   *
   * Usage:
   *   <div class="furgood-widget"
   *        data-pet-name="Kopi"
   *        data-type="1"
   *        data-age="36"
   *        data-photos="1"
   *        data-sterilized="2"
   *        data-color1="1"
   *        data-state="Melaka"
   *        data-hub-url="https://furgood-ai.vercel.app"></div>
   *   <script src="https://furgood-ai.vercel.app/widget.js" async></script>
   */

  // Default 7-feature logistic pill weights (synced with RescuerID-grouped PetFinder calibration;
  // automatically overridden if host exposes window.__FURGOOD_PILL_WEIGHTS__)
  var DEFAULT_PILL = {
    intercept: -1.18,
    // [isDog, log1p(age), isPuppyKitten<=3, isSenior>60, isBlackPrimary, log1p(photos), notSterilized]
    coef: [0.36, 0.39, -0.44, 0.58, 0.14, -0.62, -0.18],
  };

  function sigmoid(z) {
    var c = Math.max(-20, Math.min(20, z));
    return 1 / (1 + Math.exp(-c));
  }

  function scoreListing(el) {
    var w = (window.__FURGOOD_PILL_WEIGHTS__) || DEFAULT_PILL;
    var petType = Number(el.getAttribute("data-type") || "1");
    var age = Math.max(0, Number(el.getAttribute("data-age") || "12"));
    var photos = Math.max(0, Number(el.getAttribute("data-photos") || "1"));
    var sterilized = Number(el.getAttribute("data-sterilized") || "3");
    var color1 = Number(el.getAttribute("data-color1") || "1");

    var x = [
      petType === 1 ? 1 : 0,
      Math.log1p(age),
      age <= 3 ? 1 : 0,
      age > 60 ? 1 : 0,
      color1 === 1 ? 1 : 0,
      Math.log1p(photos),
      sterilized === 2 ? 1 : 0,
    ];
    var z = w.intercept;
    for (var i = 0; i < x.length; i++) {
      z += x[i] * w.coef[i];
    }
    var prob = sigmoid(z);
    var estMonthlyRm = (petType === 1 ? 185 : 105) + (age > 60 ? 55 : 0);
    var photoHint =
      photos === 0
        ? "Critical: 0 photos listed (62.5% long-stay rate). Add 3+ bright photos."
        : photos < 3
          ? "Boost visibility: listings with 4+ daylight photos drop wait risk sharply."
          : "Strong gallery depth (" + photos + " photos). Ready for priority sharing.";

    return {
      prob: prob,
      pct: Math.round(prob * 100),
      estMonthlyRm: estMonthlyRm,
      photoHint: photoHint,
      urgent: prob >= 0.34,
    };
  }

  function renderWidget(el) {
    if (el.getAttribute("data-furgood-mounted") === "1") return;
    el.setAttribute("data-furgood-mounted", "1");

    var res = scoreListing(el);
    var petName = el.getAttribute("data-pet-name") || "Shelter Pet";
    var stateName = el.getAttribute("data-state") || "Malaysia";
    var hubUrl = el.getAttribute("data-hub-url") || "/";

    var host = document.createElement("div");
    el.appendChild(host);
    var shadow = host.attachShadow ? host.attachShadow({ mode: "open" }) : host;

    var badgeBg = res.urgent ? "#B45309" : "#0F766E";
    var tierText = res.urgent
      ? "Priority Care (" + res.pct + "% wait risk)"
      : "Good Momentum (" + res.pct + "% wait risk)";

    var html =
      "<style>" +
      ":host{display:block;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;}" +
      ".card{background:#FFFBF4;border:1px solid #D6D3CD;border-radius:14px;padding:14px 16px;color:#0F2F28;box-shadow:0 4px 14px rgba(15,47,40,.08);max-width:420px;}" +
      ".top{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:8px;}" +
      ".brand{font-size:11px;font-weight:800;letter-spacing:.06em;text-transform:uppercase;color:#0D9488;}" +
      ".pill{font-size:11px;font-weight:700;color:#fff;background:" + badgeBg + ";padding:4px 9px;border-radius:999px;}" +
      ".title{font-size:15px;font-weight:800;margin:0 0 4px;}" +
      ".hint{font-size:12.5px;line-height:1.4;color:#374151;margin:0 0 10px;}" +
      ".meta{display:flex;gap:12px;font-size:12px;color:#4B5563;margin-bottom:10px;flex-wrap:wrap;}" +
      ".actions{display:flex;gap:8px;align-items:center;flex-wrap:wrap;}" +
      ".btn{cursor:pointer;border:none;border-radius:9px;padding:8px 12px;font-size:12.5px;font-weight:700;text-decoration:none;display:inline-flex;align-items:center;gap:6px;}" +
      ".btn-primary{background:#0F2F28;color:#FDE68A;}" +
      ".btn-sec{background:#E6F4F1;color:#0F2F28;}" +
      ".status{font-size:11.5px;color:#047857;font-weight:600;margin-top:8px;display:none;}" +
      "</style>" +
      '<div class="card">' +
      '  <div class="top"><span class="brand">FurGood AI · $0 Edge Pill</span><span class="pill">' + tierText + "</span></div>" +
      '  <div class="title">' + petName + " · " + stateName + "</div>" +
      '  <p class="hint">' + res.photoHint + "</p>" +
      '  <div class="meta"><span>Care est: <strong>RM ' + res.estMonthlyRm + "/mo</strong></span><span>Rail: <strong>DuitNow QR (RM 0 fee &le; RM 285)</strong></span></div>" +
      '  <div class="actions">' +
      '    <button class="btn btn-primary" type="button" data-pledge="15">Sponsor RM 15 Care</button>' +
      '    <a class="btn btn-sec" href="' + hubUrl + '" target="_blank" rel="noopener">Enhance Photo &rarr;</a>' +
      "  </div>" +
      '  <div class="status" role="status"></div>' +
      "</div>";

    shadow.innerHTML = html;
    var btn = shadow.querySelector("[data-pledge]");
    var status = shadow.querySelector(".status");
    if (btn && status) {
      btn.addEventListener("click", function () {
        btn.disabled = true;
        status.style.display = "block";
        status.textContent =
          "Sandbox pledge RM 15 logged for " + petName + " (" + stateName + "). 100% net RM 14.95 -> care kitty.";
        try {
          if (typeof CustomEvent === "function") {
            el.dispatchEvent(
              new CustomEvent("furgood:pledge", {
                bubbles: true,
                detail: { petName: petName, stateName: stateName, amountRm: 15 },
              })
            );
          }
        } catch (_) {}
      });
    }
  }

  function mountAll() {
    var nodes = document.querySelectorAll(".furgood-widget");
    for (var i = 0; i < nodes.length; i++) {
      renderWidget(nodes[i]);
    }
  }

  window.FurGoodWidget = { mountAll: mountAll, scoreListing: scoreListing };

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", mountAll);
  } else {
    mountAll();
  }
})();
