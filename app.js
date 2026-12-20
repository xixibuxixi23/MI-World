/* Interactive behavior for MI-World Editorial Research Page */
(() => {
  "use strict";

  const SPEEDS = [1.0, 1.5, 0.5];

  // ---------- 1. Reading Progress & Deterministic Scroll-Spy ----------
  const progressBar = document.getElementById("scroll-progress");
  const navLinks = Array.from(document.querySelectorAll(".nav-links a[href^='#']"));
  const spyPairs = navLinks
    .map((a) => ({ a, sec: document.querySelector(a.getAttribute("href")) }))
    .filter((x) => x.sec);

  function onScroll() {
    const y = window.scrollY || document.documentElement.scrollTop || 0;
    const maxScroll = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
    if (progressBar) {
      progressBar.style.transform = `scaleX(${Math.min(1, Math.max(0, y / maxScroll))})`;
    }
    let activeId = "";
    if (y > 220) {
      for (const { sec } of spyPairs) {
        if (sec.getBoundingClientRect().top <= 160) {
          activeId = `#${sec.id}`;
        }
      }
    }
    navLinks.forEach((a) => {
      a.setAttribute("aria-current", a.getAttribute("href") === activeId ? "true" : "false");
    });
  }
  window.addEventListener("scroll", onScroll, { passive: true });
  navLinks.forEach((a) => a.addEventListener("click", () => a.blur()));
  onScroll();

  // ---------- 2. Viewport-Armed Video Lazy-Loader & Autoplay ----------
  let lightboxOpen = false;

  function isInViewport(el, margin = 140) {
    if (!el) return false;
    const rect = el.getBoundingClientRect();
    if (rect.width === 0 || rect.height === 0) return false;
    return rect.bottom >= -margin && rect.top <= window.innerHeight + margin;
  }

  function armVideo(v) {
    if (!v) return;
    if (!v.getAttribute("src") && v.dataset.src) {
      v.preload = "metadata";
      const base = v.dataset.src;
      v.setAttribute("src", base.includes("#") ? base : `${base}#t=0.05`);
      v.load();
    }
  }

  function primeActiveVideos() {
    document.querySelectorAll(".cinema-frame video").forEach((v) => {
      if (!v.closest(".tab-panel:not(.active)")) {
        armVideo(v);
      }
    });
  }

  function syncVisibleVideos() {
    document.querySelectorAll(".cinema-frame video").forEach((v) => {
      const hiddenPanel = v.closest(".tab-panel:not(.active)");
      if (!lightboxOpen && !hiddenPanel && isInViewport(v, 220)) {
        armVideo(v);
        if (!v.dataset.userPaused) {
          v.play().catch(() => {});
        }
      } else {
        v.pause();
      }
    });
  }

  let vidIO = null;
  if ("IntersectionObserver" in window) {
    // Pre-decode first frames well ahead of viewport so cards never flash blank boxes
    const preloadIO = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          const v = entry.target;
          if (entry.isIntersecting && !v.closest(".tab-panel:not(.active)")) {
            armVideo(v);
            preloadIO.unobserve(v);
          }
        });
      },
      { rootMargin: "900px 0px", threshold: 0.01 }
    );
    document.querySelectorAll(".cinema-frame video").forEach((v) => preloadIO.observe(v));

    vidIO = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          const v = entry.target;
          const hiddenPanel = v.closest(".tab-panel:not(.active)");
          if (!lightboxOpen && entry.isIntersecting && !hiddenPanel) {
            armVideo(v);
            if (!v.dataset.userPaused) {
              v.play().catch(() => {});
            }
          } else {
            v.pause();
          }
        });
      },
      { rootMargin: "200px 0px", threshold: 0.1 }
    );
    document.querySelectorAll(".cinema-frame video").forEach((v) => vidIO.observe(v));
  } else {
    primeActiveVideos();
  }

  // ---------- 3. Single-Active Category Tabs (Gallery) ----------
  const catTabs = Array.from(document.querySelectorAll(".cat-tab"));
  const tabPanels = Array.from(document.querySelectorAll(".tab-panel"));

  catTabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      const target = tab.dataset.tab;
      catTabs.forEach((t) => {
        const on = t === tab;
        t.classList.toggle("active", on);
        t.setAttribute("aria-selected", on ? "true" : "false");
      });
      tabPanels.forEach((panel) => {
        const on = panel.dataset.panel === target;
        panel.classList.toggle("active", on);
        panel.querySelectorAll("video").forEach((v) => {
          if (on) {
            armVideo(v);
            if (vidIO) {
              vidIO.unobserve(v);
              vidIO.observe(v);
            }
            if (!lightboxOpen && isInViewport(v, 220)) {
              if (!v.dataset.userPaused) {
                v.play().catch(() => {});
              }
            }
          } else {
            v.pause();
          }
        });
      });
    });
  });

  // ---------- 6. Fullscreen Cinema Lightbox ----------
  const lightbox = document.getElementById("lightbox");
  const lbTitle = document.getElementById("lb-title");
  const lbMedia = document.getElementById("lb-media");
  const lbPrev = document.getElementById("lb-prev");
  const lbNext = document.getElementById("lb-next");
  const lbSpeed = document.getElementById("lb-speed");
  const lbClose = document.getElementById("lb-close");

  let lbItems = [];
  let lbIdx = 0;
  let lbSpeedIdx = 0;

  function renderLightbox(idx) {
    if (!lbItems.length) return;
    lbIdx = (idx + lbItems.length) % lbItems.length;
    const item = lbItems[lbIdx];
    if (lbTitle) {
      lbTitle.textContent = item.spec
        ? `${item.title} · ${item.spec}`
        : item.title || "Demo Preview";
    }
    if (lbMedia) {
      lbMedia.innerHTML = "";
      const vid = document.createElement("video");
      vid.src = item.src;
      vid.controls = true;
      vid.autoplay = true;
      vid.loop = true;
      vid.muted = true;
      vid.playsInline = true;
      vid.playbackRate = SPEEDS[lbSpeedIdx];
      lbMedia.appendChild(vid);
      vid.play().catch(() => {});
    }
    if (lbSpeed) lbSpeed.textContent = `${SPEEDS[lbSpeedIdx]}×`;
  }

  function openLightbox(items, idx) {
    lightboxOpen = true;
    document.querySelectorAll(".cinema-frame video").forEach((v) => v.pause());
    lbItems = items;
    lbSpeedIdx = 0;
    renderLightbox(idx);
    if (lightbox) {
      lightbox.classList.add("open");
      document.body.style.overflow = "hidden";
    }
  }

  function closeLightbox() {
    lightboxOpen = false;
    if (lightbox) {
      lightbox.classList.remove("open");
      document.body.style.overflow = "";
    }
    if (lbMedia) lbMedia.innerHTML = "";
    syncVisibleVideos();
  }

  function collectVisibleFrames() {
    const list = [];
    document.querySelectorAll(".cinema-frame").forEach((frame) => {
      const inactive = frame.closest(".tab-panel:not(.active)");
      if (inactive) return;
      const vid = frame.querySelector("video");
      if (!vid) return;
      const src = vid.getAttribute("src") || vid.dataset.src || "";
      if (!src) return;
      let title = "";
      let spec = "";
      const item = frame.closest(".video-item");
      if (item) {
        const t = item.querySelector(".video-title");
        const s = item.querySelector(".video-spec");
        title = t ? t.textContent.trim() : "";
        spec = s ? s.textContent.trim() : "";
      }
      list.push({ frame, src, title, spec });
    });
    return list;
  }

  document.addEventListener("click", (e) => {
    const frame = e.target.closest(".cinema-frame");
    if (!frame) return;
    const list = collectVisibleFrames();
    const idx = list.findIndex((x) => x.frame === frame);
    if (idx >= 0) openLightbox(list, idx);
  });

  if (lbPrev) lbPrev.addEventListener("click", () => renderLightbox(lbIdx - 1));
  if (lbNext) lbNext.addEventListener("click", () => renderLightbox(lbIdx + 1));
  if (lbClose) lbClose.addEventListener("click", closeLightbox);
  if (lbSpeed) {
    lbSpeed.addEventListener("click", () => {
      lbSpeedIdx = (lbSpeedIdx + 1) % SPEEDS.length;
      const v = lbMedia ? lbMedia.querySelector("video") : null;
      if (v) v.playbackRate = SPEEDS[lbSpeedIdx];
      lbSpeed.textContent = `${SPEEDS[lbSpeedIdx]}×`;
    });
  }
  if (lightbox) {
    lightbox.addEventListener("click", (e) => {
      if (e.target === lightbox) closeLightbox();
    });
  }
  document.addEventListener("keydown", (e) => {
    if (!lightbox || !lightbox.classList.contains("open")) return;
    if (e.key === "Escape") closeLightbox();
    if (e.key === "ArrowLeft") renderLightbox(lbIdx - 1);
    if (e.key === "ArrowRight") renderLightbox(lbIdx + 1);
  });

  // ---------- 7. Copy BibTeX & Placeholder Link Guard ----------
  document.querySelectorAll("a[data-placeholder-link]").forEach((a) => {
    a.addEventListener("click", (e) => {
      if (a.getAttribute("href") === "#") {
        e.preventDefault();
        const label = a.dataset.placeholderLink || "Link";
        const orig = a.innerHTML;
        if (a.dataset.notifying) return;
        a.dataset.notifying = "1";
        a.textContent = `${label} · Coming Soon`;
        setTimeout(() => {
          a.innerHTML = orig;
          delete a.dataset.notifying;
        }, 1400);
      }
    });
  });

  const copyBtn = document.getElementById("copy-bib-btn");
  const bibCode = document.getElementById("bibtex-code");
  if (copyBtn && bibCode) {
    copyBtn.addEventListener("click", () => {
      navigator.clipboard.writeText(bibCode.textContent || "").then(() => {
        copyBtn.textContent = "Copied";
        setTimeout(() => {
          copyBtn.textContent = "Copy BibTeX";
        }, 1600);
      }).catch(() => {});
    });
  }
})();
