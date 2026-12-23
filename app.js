/* Interactive behavior for MI-World Editorial Research Page */
(() => {
  "use strict";

  const SPEEDS = [1.0, 1.5, 0.5];
  const PLAY_MARGIN = 140;
  const EVICT_MARGIN = 900;

  // ---------- 1. Reading Progress & Deterministic Scroll-Spy ----------
  const progressBar = document.getElementById("scroll-progress");
  const navLinks = Array.from(document.querySelectorAll(".nav-links a[href^='#']"));
  const spyPairs = navLinks
    .map((a) => ({ a, sec: document.querySelector(a.getAttribute("href")) }))
    .filter((x) => x.sec);

  function updateScrollUI() {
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

  navLinks.forEach((a) => a.addEventListener("click", () => a.blur()));

  // ---------- 2. Strict Viewport Video Scheduler (Zero Bandwidth Starvation) ----------
  let lightboxOpen = false;
  const allVideos = Array.from(document.querySelectorAll(".cinema-frame video"));

  function isHiddenTab(v) {
    return Boolean(v && v.closest(".tab-panel:not(.active)"));
  }

  function isInViewport(el, margin = PLAY_MARGIN) {
    if (!el) return false;
    const rect = el.getBoundingClientRect();
    if (rect.width === 0 || rect.height === 0) return false;
    return rect.bottom >= -margin && rect.top <= window.innerHeight + margin;
  }

  function armVideo(v) {
    if (!v || !v.dataset.src) return;
    if (v.getAttribute("src") !== v.dataset.src) {
      v.preload = "auto";
      v.setAttribute("src", v.dataset.src);
      v.load();
    }
  }

  function disarmVideo(v) {
    if (!v) return;
    v.pause();
    if (v.hasAttribute("src")) {
      v.removeAttribute("src");
      v.preload = "none";
      // Calling load() after removing src aborts any in-flight HTTP range fetch
      // and immediately restores the crisp poster image without layout shift.
      v.load();
    }
  }

  function syncVisibleVideos() {
    for (const v of allVideos) {
      if (isHiddenTab(v)) {
        disarmVideo(v);
        continue;
      }
      if (lightboxOpen) {
        // Free sockets for the lightbox clip if inline video is still buffering
        if (v.readyState < 4) {
          disarmVideo(v);
        } else {
          v.pause();
        }
        continue;
      }
      if (isInViewport(v, PLAY_MARGIN)) {
        armVideo(v);
        if (!v.dataset.userPaused) {
          v.play().catch(() => {});
        }
      } else if (!isInViewport(v, EVICT_MARGIN)) {
        disarmVideo(v);
      } else {
        v.pause();
      }
    }
  }

  let rafScheduled = false;
  function scheduleSync() {
    if (rafScheduled) return;
    rafScheduled = true;
    requestAnimationFrame(() => {
      rafScheduled = false;
      updateScrollUI();
      syncVisibleVideos();
    });
  }

  window.addEventListener("scroll", scheduleSync, { passive: true });
  window.addEventListener("resize", scheduleSync, { passive: true });

  if ("IntersectionObserver" in window) {
    const playIO = new IntersectionObserver(
      () => scheduleSync(),
      { rootMargin: `${PLAY_MARGIN}px 0px`, threshold: 0.05 }
    );
    const evictIO = new IntersectionObserver(
      () => scheduleSync(),
      { rootMargin: `${EVICT_MARGIN}px 0px`, threshold: 0 }
    );
    allVideos.forEach((v) => {
      playIO.observe(v);
      evictIO.observe(v);
    });
  }

  // Initial pass
  updateScrollUI();
  syncVisibleVideos();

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
      // First disarm all hidden panels immediately to free HTTP/2 bandwidth
      tabPanels.forEach((panel) => {
        const on = panel.dataset.panel === target;
        panel.classList.toggle("active", on);
        if (!on) {
          panel.querySelectorAll("video").forEach((v) => disarmVideo(v));
        }
      });
      // Then arm ONLY the 2–4 cards actually visible in the viewport
      requestAnimationFrame(() => syncVisibleVideos());
    });
  });

  // ---------- 4. Fullscreen Cinema Lightbox ----------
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
      const oldVid = lbMedia.querySelector("video");
      if (oldVid) disarmVideo(oldVid);
      lbMedia.innerHTML = "";
      const vid = document.createElement("video");
      if (item.poster) vid.poster = item.poster;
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
    syncVisibleVideos();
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
    if (lbMedia) {
      const oldVid = lbMedia.querySelector("video");
      if (oldVid) disarmVideo(oldVid);
      lbMedia.innerHTML = "";
    }
    syncVisibleVideos();
  }

  function collectVisibleFrames() {
    const list = [];
    document.querySelectorAll(".cinema-frame").forEach((frame) => {
      if (frame.closest(".tab-panel:not(.active)")) return;
      const vid = frame.querySelector("video");
      if (!vid) return;
      const src = vid.dataset.src || vid.getAttribute("src") || "";
      if (!src) return;
      const poster = vid.getAttribute("poster") || "";
      let title = "";
      let spec = "";
      const item = frame.closest(".video-item");
      if (item) {
        const t = item.querySelector(".video-title");
        const s = item.querySelector(".video-spec");
        title = t ? t.textContent.trim() : "";
        spec = s ? s.textContent.trim() : "";
      }
      list.push({ frame, src, poster, title, spec });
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

  // ---------- 5. Copy BibTeX & Placeholder Link Guard ----------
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
