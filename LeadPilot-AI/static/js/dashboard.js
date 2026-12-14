/* LeadPilot AI — Interactive Client Logic, Accessible Form Sync, and Chart.js Helpers */
(() => {
  // 1. Mobile Sidebar Drawer Toggle
  const sidebar = document.getElementById("app-sidebar");
  const menuToggle = document.getElementById("mobile-menu-toggle");
  if (sidebar && menuToggle) {
    menuToggle.addEventListener("click", () => {
      const open = sidebar.classList.toggle("is-open");
      menuToggle.setAttribute("aria-expanded", open ? "true" : "false");
    });
    document.addEventListener("click", (e) => {
      if (
        sidebar.classList.contains("is-open") &&
        !sidebar.contains(e.target) &&
        !menuToggle.contains(e.target)
      ) {
        sidebar.classList.remove("is-open");
        menuToggle.setAttribute("aria-expanded", "false");
      }
    });
  }

  // 2. Password Visibility Toggle
  document.querySelectorAll("[data-toggle-password]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const targetId = btn.getAttribute("data-toggle-password");
      const input = document.getElementById(targetId);
      if (!input) return;
      const showing = input.type === "text";
      input.type = showing ? "password" : "text";
      btn.setAttribute("aria-pressed", showing ? "false" : "true");
      btn.setAttribute("aria-label", showing ? "Show password" : "Hide password");
      const icon = btn.querySelector("i");
      if (icon) {
        icon.classList.toggle("fa-eye", showing);
        icon.classList.toggle("fa-eye-slash", !showing);
      }
    });
  });

  // 3. Accessible Form Validation Sync (:user-invalid + aria-invalid + submit loading state)
  const syncAria = (el) => {
    if (!el.matches?.("input, select, textarea")) return;
    const isInvalid = el.matches(":user-invalid") || el.classList.contains("user-invalid-fallback");
    el.setAttribute("aria-invalid", isInvalid ? "true" : "false");
  };

  document.querySelectorAll("input, select, textarea").forEach((el) => {
    if (!el.hasAttribute("aria-invalid")) el.setAttribute("aria-invalid", "false");
  });

  document.addEventListener("blur", (e) => syncAria(e.target), true);
  document.addEventListener("input", (e) => {
    if (e.target.hasAttribute("aria-invalid")) syncAria(e.target);
  });
  document.addEventListener("change", (e) => syncAria(e.target), true);
  document.addEventListener(
    "invalid",
    (e) => {
      if (!CSS.supports("selector(:user-invalid)")) {
        e.target.classList.add("user-invalid-fallback");
      }
      syncAria(e.target);
    },
    true
  );

  // Loading feedback on valid form submit (prevent accidental double-submit)
  document.querySelectorAll("form[data-loading-submit]").forEach((form) => {
    form.addEventListener("submit", () => {
      const submitBtn = form.querySelector('button[type="submit"]');
      if (submitBtn && form.checkValidity()) {
        submitBtn.classList.add("is-loading");
        submitBtn.disabled = true;
        const label = submitBtn.getAttribute("data-loading-text") || "Processing...";
        submitBtn.innerHTML = `<i class="fa-solid fa-spinner fa-spin" aria-hidden="true"></i> ${label}`;
      }
    });
  });

  // 4. Copy-to-Clipboard Helper for Marketing Content Assistant
  document.querySelectorAll("[data-copy-target]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const target = document.getElementById(btn.getAttribute("data-copy-target"));
      if (!target) return;
      try {
        await navigator.clipboard.writeText(target.textContent.trim());
        const original = btn.innerHTML;
        btn.innerHTML = '<i class="fa-solid fa-check" aria-hidden="true"></i> Copied';
        setTimeout(() => {
          btn.innerHTML = original;
        }, 1600);
      } catch {
        // Fallback if clipboard API blocked
      }
    });
  });
})();
