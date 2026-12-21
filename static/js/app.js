/* CanineSense Live Prediction & Interactive Micro-interactions */

(function () {
  "use strict";

  const EMOTION_THEME = {
    happy: { color: "#D48822", tint: "#FDF3E1" },
    angry: { color: "#B84A39", tint: "#FAEBE8" },
    sad: { color: "#526F8E", tint: "#EBF1F6" },
    relaxed: { color: "#4B7A63", tint: "#E8F2EC" },
  };

  const prefersReducedMotion =
    window.matchMedia &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const isFinePointer =
    window.matchMedia && window.matchMedia("(pointer: fine)").matches;

  // --- 7. Origin aware menu ---
  const mobileMenuBtn = document.getElementById("mobileMenuBtn");
  const primaryNav = document.getElementById("primaryNav");
  if (mobileMenuBtn && primaryNav) {
    function updateMenuOrigin() {
      const btnRect = mobileMenuBtn.getBoundingClientRect();
      const headerRect = mobileMenuBtn.closest(".header-inner").getBoundingClientRect();
      const originX = btnRect.left - headerRect.left + btnRect.width / 2;
      primaryNav.style.transformOrigin = `${Math.round(originX)}px 0px`;
    }

    mobileMenuBtn.addEventListener("click", () => {
      updateMenuOrigin();
      const isOpen = primaryNav.classList.toggle("open");
      mobileMenuBtn.setAttribute("aria-expanded", String(isOpen));
    });

    primaryNav.querySelectorAll("a").forEach((link) => {
      link.addEventListener("click", () => {
        primaryNav.classList.remove("open");
        mobileMenuBtn.setAttribute("aria-expanded", "false");
      });
    });
  }

  // --- 3. Magnetic button ---
  if (isFinePointer && !prefersReducedMotion) {
    document.querySelectorAll(".btn-magnetic").forEach((btn) => {
      btn.addEventListener("mousemove", (e) => {
        if (btn.disabled || btn.classList.contains("is-progress")) return;
        const rect = btn.getBoundingClientRect();
        const dx = (e.clientX - (rect.left + rect.width / 2)) / (rect.width / 2);
        const dy = (e.clientY - (rect.top + rect.height / 2)) / (rect.height / 2);
        btn.style.transform = `translate(${(dx * 6).toFixed(1)}px, ${(dy * 4).toFixed(1)}px)`;
      });
      btn.addEventListener("mouseleave", () => {
        btn.style.transform = "";
      });
    });
  }

  // --- 9. Velocity tilt ---
  if (isFinePointer && !prefersReducedMotion) {
    document.querySelectorAll(".tilt-card").forEach((card) => {
      let lastX = 0;
      let lastT = performance.now();

      card.addEventListener("mousemove", (e) => {
        const rect = card.getBoundingClientRect();
        const nx = (e.clientX - rect.left) / rect.width - 0.5;
        const ny = (e.clientY - rect.top) / rect.height - 0.5;
        const now = performance.now();
        const dt = Math.max(8, now - lastT);
        const vx = Math.max(-1.5, Math.min(1.5, (e.clientX - lastX) / dt));
        lastX = e.clientX;
        lastT = now;

        const rotY = nx * 6 + vx * 1.4;
        const rotX = -ny * 6;
        card.style.transform = `perspective(900px) rotateX(${rotX.toFixed(2)}deg) rotateY(${rotY.toFixed(2)}deg) translateY(-2px)`;
      });

      card.addEventListener("mouseleave", () => {
        card.style.transform = "";
      });
    });
  }

  // --- 8. Search expand ---
  const searchExpandBox = document.getElementById("searchExpandBox");
  const searchExpandBtn = document.getElementById("searchExpandBtn");
  const exampleSearchInput = document.getElementById("exampleSearchInput");
  const emotionsGrid = document.getElementById("emotionsGrid");
  const searchEmptyNote = document.getElementById("searchEmptyNote");

  if (searchExpandBox && searchExpandBtn && exampleSearchInput && emotionsGrid) {
    function openSearch() {
      searchExpandBox.classList.add("is-expanded");
      searchExpandBtn.setAttribute("aria-expanded", "true");
      exampleSearchInput.focus();
    }

    searchExpandBtn.addEventListener("click", () => {
      if (!searchExpandBox.classList.contains("is-expanded")) {
        openSearch();
      } else if (!exampleSearchInput.value.trim()) {
        searchExpandBox.classList.remove("is-expanded");
        searchExpandBtn.setAttribute("aria-expanded", "false");
      } else {
        exampleSearchInput.focus();
      }
    });

    exampleSearchInput.addEventListener("input", () => {
      const q = exampleSearchInput.value.trim().toLowerCase();
      const cards = emotionsGrid.querySelectorAll(".emotion-card");
      let visibleCount = 0;

      cards.forEach((card) => {
        const hay = card.dataset.searchText || "";
        const match = !q || hay.includes(q);
        card.hidden = !match;
        if (match) visibleCount += 1;
      });

      if (searchEmptyNote) {
        searchEmptyNote.hidden = visibleCount > 0;
      }
    });

    exampleSearchInput.addEventListener("blur", () => {
      if (!exampleSearchInput.value.trim()) {
        searchExpandBox.classList.remove("is-expanded");
        searchExpandBtn.setAttribute("aria-expanded", "false");
      }
    });
  }

  // --- 1. Toggle squash ---
  const autoAnalyzeToggle = document.getElementById("autoAnalyzeToggle");
  if (autoAnalyzeToggle) {
    const label = autoAnalyzeToggle.closest(".squash-toggle");
    autoAnalyzeToggle.addEventListener("change", () => {
      if (!label || prefersReducedMotion) return;
      const checked = autoAnalyzeToggle.checked;
      label.style.setProperty("--tx", checked ? "0px" : "16px");
      label.style.setProperty("--tx-mid", "8px");
      label.style.setProperty("--tx-end", checked ? "16px" : "0px");
      label.classList.remove("is-squashing");
      void label.offsetWidth;
      label.classList.add("is-squashing");
      setTimeout(() => label.classList.remove("is-squashing"), 360);
    });
  }

  // --- 10. Liquid heart ---
  const liquidHeartBtn = document.getElementById("liquidHeartBtn");
  const liquidHeartLabel = document.getElementById("liquidHeartLabel");
  if (liquidHeartBtn) {
    liquidHeartBtn.addEventListener("click", () => {
      const liked = liquidHeartBtn.classList.toggle("is-liked");
      liquidHeartBtn.setAttribute("aria-pressed", String(liked));
      if (liquidHeartLabel) {
        liquidHeartLabel.textContent = liked ? "Helpful!" : "Helpful";
      }
    });
  }

  // --- Detector Elements ---
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("fileInput");
  const previewImage = document.getElementById("previewImage");
  const previewEmpty = document.getElementById("previewEmpty");
  const fileMetaName = document.getElementById("fileMetaName");
  const fileMetaSize = document.getElementById("fileMetaSize");
  const analyzeBtn = document.getElementById("analyzeBtn");
  const analyzeProgressFill = document.getElementById("analyzeProgressFill");
  const analyzeBtnLabel = document.getElementById("analyzeBtnLabel");
  const clearBtn = document.getElementById("clearBtn");
  const undoClearBanner = document.getElementById("undoClearBanner");
  const undoClearBtn = document.getElementById("undoClearBtn");
  const resultStatusBadge = document.getElementById("resultStatusBadge");
  const resultSubtitle = document.getElementById("resultSubtitle");
  const resultDynamicBody = document.getElementById("resultDynamicBody");
  const sampleTriggers = document.querySelectorAll("[data-sample-src]");

  const ALLOWED_EXTENSIONS = [".jpg", ".jpeg", ".png", ".webp"];
  const ALLOWED_MIMES = ["image/jpeg", "image/png", "image/webp"];
  const MAX_BYTES = 10 * 1024 * 1024;

  let currentFile = null;
  let currentObjectUrl = null;
  let lastPayload = null;
  let undoSnapshot = null;
  let isAnalyzing = false;

  function escapeHtml(text) {
    const div = document.createElement("div");
    div.textContent = String(text);
    return div.innerHTML;
  }

  function formatBytes(bytes) {
    if (!bytes && bytes !== 0) return "—";
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function setStatus(label, tone = "") {
    resultStatusBadge.textContent = label;
    resultStatusBadge.className = "status-pill" + (tone ? ` ${tone}` : "");
  }

  // --- 6. Button to progress ---
  function setButtonProgress(active, pct = 0, labelText = "Analyze Photo") {
    analyzeBtn.classList.toggle("is-progress", active);
    analyzeProgressFill.style.width = `${pct}%`;
    analyzeBtnLabel.textContent = labelText;
    if (active) analyzeBtn.style.transform = "";
  }

  function resetHeart() {
    if (!liquidHeartBtn) return;
    liquidHeartBtn.hidden = true;
    liquidHeartBtn.classList.remove("is-liked");
    liquidHeartBtn.setAttribute("aria-pressed", "false");
    if (liquidHeartLabel) liquidHeartLabel.textContent = "Helpful";
  }

  function hideUndoBanner() {
    if (undoClearBanner) undoClearBanner.hidden = true;
    undoSnapshot = null;
  }

  function renderIdleState() {
    lastPayload = null;
    resetHeart();
    setStatus("Ready");
    resultSubtitle.textContent =
      "Upload a dog photograph or click any example image to run classification.";
    resultDynamicBody.innerHTML = `
      <div class="alert-box">
        <h4>Ready to Analyze</h4>
        <p>
          Select a photo on the left and click <strong>Analyze Photo</strong> (or pick one of the four example thumbnails) to check for a dog, view the top two predicted classes, and see the Grad-CAM++ attention heatmap.
        </p>
      </div>
    `;
  }

  // --- 5. Skeleton handoff ---
  function renderSkeletonState() {
    resetHeart();
    setStatus("Analyzing…", "amber");
    resultSubtitle.textContent =
      "Starting model & running analysis (first request after idle can take up to ~20s)…";
    resultDynamicBody.innerHTML = `
      <div class="skeleton-stack" aria-hidden="true">
        <div class="skel-box skel-banner"></div>
        <div class="skel-box skel-pred-primary"></div>
        <div class="skel-box skel-pred-secondary"></div>
        <div class="skel-pair">
          <div class="skel-box skel-square"></div>
          <div class="skel-box skel-square"></div>
        </div>
        <div class="skel-box skel-reasoning"></div>
      </div>
    `;
  }

  function renderErrorState(title, message, statusLabel = "Error") {
    lastPayload = null;
    resetHeart();
    setStatus(statusLabel, "danger");
    resultSubtitle.textContent = "Request could not be completed.";
    resultDynamicBody.innerHTML = `
      <div class="alert-box error handoff-enter">
        <h4>${escapeHtml(title)}</h4>
        <p>${escapeHtml(message)}</p>
      </div>
    `;
  }

  function renderNoDogState(payload) {
    lastPayload = payload;
    resetHeart();
    setStatus("No Dog Found", "danger");
    resultSubtitle.textContent = "Rejected by Stage 1 dog verification gate.";
    resultDynamicBody.innerHTML = `
      <div class="handoff-enter">
        <div class="gate-banner" style="border-left: 4px solid var(--angry);">
          <div>
            <strong>Dog Verification Gate: No Dog Detected</strong>
            <span>${escapeHtml(
              payload.message ||
                "No dog was detected in this photo. Emotion classification was skipped."
            )}</span>
          </div>
          <span class="status-pill danger">Rejected</span>
        </div>
        <div class="alert-box">
          <h4>Why classification stopped</h4>
          <p>
            CanineSense checks every image with its dog / not-dog model first so unrelated photos are never forced into canine emotion labels. Upload a clearer photograph of a dog to continue.
          </p>
        </div>
      </div>
    `;
  }

  function renderAttentionGridHtml(grid) {
    if (!Array.isArray(grid) || grid.length !== 3) return "";
    const flatVals = grid.flat();
    const maxVal = Math.max(...flatVals, 1);

    const cells = flatVals
      .map((val) => {
        const intensity = Math.max(0.08, Math.min(0.88, val / maxVal));
        const bg = `rgba(201, 110, 52, ${intensity.toFixed(2)})`;
        const fg = intensity > 0.45 ? "#FFFFFF" : "#2B211A";
        return `<div class="mini-grid-cell" style="background:${bg};color:${fg};" title="Regional attention share">${val.toFixed(0)}%</div>`;
      })
      .join("");

    return `<div class="mini-grid-3x3" aria-label="3 by 3 Grad-CAM attention grid">${cells}</div>`;
  }

  function renderPredictionState(payload) {
    lastPayload = payload;
    const preds = Array.isArray(payload.top_predictions) ? payload.top_predictions : [];
    const first = preds[0] || { emotion: "Unknown", slug: "happy", confidence_pct: 0 };
    const second = preds[1] || { emotion: "Unknown", slug: "relaxed", confidence_pct: 0 };

    const firstTheme = EMOTION_THEME[first.slug] || EMOTION_THEME.happy;
    const secondTheme = EMOTION_THEME[second.slug] || EMOTION_THEME.relaxed;

    const firstPct = first.confidence_pct != null ? `${Number(first.confidence_pct).toFixed(1)}%` : "—";
    const secondPct = second.confidence_pct != null ? `${Number(second.confidence_pct).toFixed(1)}%` : "—";

    const originalSrc = payload.preprocessed_image || currentObjectUrl;
    const gradcamSrc = payload.gradcam_image;
    const summaryText = payload.attention_summary || payload.reasoning;

    setStatus("Dog Verified", "sage");
    if (liquidHeartBtn) liquidHeartBtn.hidden = false;
    resultSubtitle.textContent =
      payload.message || "Top two category estimates and Grad-CAM++ attention heatmap.";

    resultDynamicBody.innerHTML = `
      <div class="handoff-enter">
        <div class="gate-banner" style="border-left: 4px solid var(--accent-sage);">
          <div>
            <strong>Dog Verification Gate: Dog Verified</strong>
            <span>Passed Stage 1 check and analyzed with ConvNeXt-Tiny + Grad-CAM++.</span>
          </div>
          <span class="status-pill sage">Passed</span>
        </div>

        <div class="predictions-block">
          <div class="prediction-primary" style="--pred-color: ${firstTheme.color}; --pred-tint: ${firstTheme.tint};">
            <div class="pred-row">
              <div>
                <div class="pred-rank">Top Prediction (#1)</div>
                <div class="pred-name-primary">${escapeHtml(first.emotion)}</div>
              </div>
              <div class="pred-score">${escapeHtml(firstPct)}</div>
            </div>
            <div class="score-bar">
              <div class="score-bar-fill" style="width: ${Math.min(100, Number(first.confidence_pct || 0))}%"></div>
            </div>
          </div>

          <div class="prediction-secondary" style="--pred-color: ${secondTheme.color};">
            <div class="pred-row">
              <div>
                <div class="pred-rank">Second Prediction (#2)</div>
                <div class="pred-name-secondary">${escapeHtml(second.emotion)}</div>
              </div>
              <div class="pred-score">${escapeHtml(secondPct)}</div>
            </div>
            <div class="score-bar">
              <div class="score-bar-fill" style="width: ${Math.min(100, Number(second.confidence_pct || 0))}%"></div>
            </div>
          </div>
        </div>

        <div class="gradcam-panel">
          <div class="gradcam-controls">
            <strong style="font-size: 0.875rem;">Grad-CAM++ Visual Attribution</strong>
            <!-- 4. Tap pill glide -->
            <div class="segmented" id="cmpSegmented" role="group" aria-label="Grad-CAM comparison view">
              <span class="segmented-pill" id="cmpSegmentedPill" aria-hidden="true"></span>
              <button type="button" class="active" data-cmp-mode="side-by-side">Side by Side</button>
              <button type="button" data-cmp-mode="overlay-only">Grad-CAM++ Only</button>
              <button type="button" data-cmp-mode="original-only">Original Only</button>
            </div>
          </div>

          <div class="comparison-grid" id="comparisonGrid">
            <div class="comparison-card" id="cmpOriginalCard">
              <div class="comparison-media">
                <img
                  src="${escapeHtml(originalSrc)}"
                  alt="Reflect-padded 400 by 400 input photograph of the uploaded dog"
                />
              </div>
              <div class="comparison-caption">Model Input (400&times;400)</div>
            </div>
            <div class="comparison-card" id="cmpOverlayCard">
              <div class="comparison-media">
                <img
                  src="${escapeHtml(gradcamSrc)}"
                  alt="Grad-CAM++ attention heatmap highlighting image regions used for the ${escapeHtml(first.emotion)} prediction"
                />
              </div>
              <div class="comparison-caption">Grad-CAM++ Attention Overlay</div>
            </div>
          </div>

          ${
            summaryText
              ? `<div class="reasoning-box">
                  <div>
                    <h4>Model Reasoning (3&times;3 Attention Summary)</h4>
                    <p>${escapeHtml(summaryText)}</p>
                  </div>
                  ${renderAttentionGridHtml(payload.attention_grid_pct)}
                </div>`
              : ""
          }
        </div>
      </div>
    `;

    const segmented = document.getElementById("cmpSegmented");
    const pill = document.getElementById("cmpSegmentedPill");
    const cmpButtons = resultDynamicBody.querySelectorAll("[data-cmp-mode]");
    const cmpGrid = document.getElementById("comparisonGrid");
    const cmpOriginal = document.getElementById("cmpOriginalCard");
    const cmpOverlay = document.getElementById("cmpOverlayCard");

    function glidePillTo(btn) {
      if (!segmented || !pill || !btn) return;
      const offsetLeft = btn.offsetLeft - 3;
      pill.style.width = `${btn.offsetWidth}px`;
      pill.style.transform = `translateX(${offsetLeft}px)`;
    }

    requestAnimationFrame(() => {
      const initialActive = segmented && segmented.querySelector("button.active");
      if (initialActive) glidePillTo(initialActive);
    });

    cmpButtons.forEach((btn) => {
      btn.addEventListener("click", () => {
        cmpButtons.forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        glidePillTo(btn);
        const mode = btn.dataset.cmpMode;
        if (mode === "side-by-side") {
          cmpGrid.style.gridTemplateColumns = "1fr 1fr";
          cmpOriginal.style.display = "block";
          cmpOverlay.style.display = "block";
        } else if (mode === "overlay-only") {
          cmpGrid.style.gridTemplateColumns = "1fr";
          cmpOriginal.style.display = "none";
          cmpOverlay.style.display = "block";
        } else {
          cmpGrid.style.gridTemplateColumns = "1fr";
          cmpOriginal.style.display = "block";
          cmpOverlay.style.display = "none";
        }
      });
    });
  }

  function validateClientFile(file) {
    if (!file) return "No file selected.";
    const name = (file.name || "").toLowerCase();
    const ext = name.includes(".") ? "." + name.split(".").pop() : "";
    const mime = (file.type || "").toLowerCase();

    if (!ALLOWED_EXTENSIONS.includes(ext) && !ALLOWED_MIMES.includes(mime)) {
      return `Unsupported file "${file.name}". Please upload a static JPG, PNG, or WEBP image.`;
    }
    if (ext && !ALLOWED_EXTENSIONS.includes(ext)) {
      return `Unsupported extension "${ext}". Only JPG, PNG, and WEBP images are supported.`;
    }
    if (file.size <= 0) return "The uploaded file is empty.";
    if (file.size > MAX_BYTES) return "File exceeds the 10 MB upload limit.";
    return null;
  }

  function setPreviewFromFile(file) {
    hideUndoBanner();
    if (currentObjectUrl) URL.revokeObjectURL(currentObjectUrl);
    currentFile = file;
    currentObjectUrl = URL.createObjectURL(file);

    previewImage.src = currentObjectUrl;
    previewImage.hidden = false;
    previewEmpty.hidden = true;
    fileMetaName.textContent = file.name;
    fileMetaSize.textContent = formatBytes(file.size);
    analyzeBtn.disabled = false;
    clearBtn.disabled = false;
  }

  function loadSelectedFile(file) {
    const err = validateClientFile(file);
    if (err) {
      clearUploadState(false, false);
      renderErrorState("Unsupported File Format", err, "Unsupported File");
      return;
    }
    setPreviewFromFile(file);
    renderIdleState();
  }

  async function loadSampleAndAnalyze(src, filename) {
    if (isAnalyzing) return;
    try {
      const resp = await fetch(src);
      const blob = await resp.blob();
      const file = new File([blob], filename || "example.png", {
        type: blob.type || "image/png",
      });
      setPreviewFromFile(file);
      document.getElementById("detect").scrollIntoView({ behavior: "smooth" });
      if (!autoAnalyzeToggle || autoAnalyzeToggle.checked) {
        await runAnalysis();
      } else {
        renderIdleState();
      }
    } catch (_err) {
      renderErrorState(
        "Could Not Load Example",
        "Unable to fetch the selected example image."
      );
    }
  }

  function clearUploadState(resetResults = true, allowUndo = false) {
    if (allowUndo && currentFile) {
      undoSnapshot = {
        file: currentFile,
        payload: lastPayload,
      };
      if (undoClearBanner) undoClearBanner.hidden = false;
    } else {
      hideUndoBanner();
    }

    if (currentObjectUrl) {
      URL.revokeObjectURL(currentObjectUrl);
      currentObjectUrl = null;
    }
    currentFile = null;
    fileInput.value = "";
    previewImage.src = "";
    previewImage.hidden = true;
    previewEmpty.hidden = false;
    fileMetaName.textContent = "No file loaded";
    fileMetaSize.textContent = "—";
    analyzeBtn.disabled = true;
    clearBtn.disabled = true;
    setButtonProgress(false, 0, "Analyze Photo");
    if (resetResults) renderIdleState();
  }

  // Standard click Clear + Undo support
  if (clearBtn) {
    clearBtn.addEventListener("click", () => {
      if (clearBtn.disabled || isAnalyzing) return;
      clearUploadState(true, true);
    });
  }

  if (undoClearBtn) {
    undoClearBtn.addEventListener("click", () => {
      if (!undoSnapshot || !undoSnapshot.file) return;
      const snapshot = undoSnapshot;
      setPreviewFromFile(snapshot.file);
      if (snapshot.payload) {
        if (snapshot.payload.is_dog === false) {
          renderNoDogState(snapshot.payload);
        } else {
          renderPredictionState(snapshot.payload);
        }
      } else {
        renderIdleState();
      }
    });
  }

  async function runAnalysis() {
    if (!currentFile || isAnalyzing) return;

    const clientErr = validateClientFile(currentFile);
    if (clientErr) {
      renderErrorState("Unsupported File Format", clientErr, "Unsupported File");
      return;
    }

    hideUndoBanner();
    isAnalyzing = true;
    analyzeBtn.disabled = true;
    clearBtn.disabled = true;
    renderSkeletonState();
    setButtonProgress(true, 28, "Checking dog gate… 28%");

    const formData = new FormData();
    formData.append("file", currentFile);

    try {
      const stageTimer = setTimeout(() => {
        setButtonProgress(true, 72, "Running Grad-CAM++… 72%");
      }, 500);

      const res = await fetch("/api/predict", {
        method: "POST",
        body: formData,
      });
      clearTimeout(stageTimer);

      const data = await res.json();
      setButtonProgress(true, 100, "Done · 100%");

      setTimeout(() => {
        setButtonProgress(false, 0, "Analyze Photo");
      }, 260);

      if (res.status === 415 || data.error === "unsupported_file") {
        renderErrorState(
          "Unsupported File Format",
          data.message || "Please upload a valid JPG, PNG, or WEBP image.",
          "Unsupported File"
        );
        return;
      }

      if (res.status === 413 || data.error === "file_too_large") {
        renderErrorState(
          "Image Too Large",
          data.message || "Please upload an image under 10 MB and 25 megapixels.",
          "Too Large"
        );
        return;
      }

      if (res.status === 429 || data.error === "rate_limited") {
        renderErrorState(
          "Too Many Requests",
          data.message || "Please wait a minute before running another analysis.",
          "Rate Limited"
        );
        return;
      }

      if (!res.ok) {
        renderErrorState(
          "Unable to Process Image",
          data.message || "Please try another photo or try again shortly.",
          "Error"
        );
        return;
      }

      if (data.is_dog === false) {
        renderNoDogState(data);
        return;
      }

      renderPredictionState(data);
    } catch (_err) {
      setButtonProgress(false, 0, "Analyze Photo");
      renderErrorState(
        "Connection Error",
        "Could not reach the prediction server. Please check your connection and try again.",
        "Offline"
      );
    } finally {
      isAnalyzing = false;
      analyzeBtn.disabled = !currentFile;
      clearBtn.disabled = !currentFile;
    }
  }

  // Event listeners
  if (dropzone && fileInput) {
    dropzone.addEventListener("click", () => fileInput.click());
    dropzone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        fileInput.click();
      }
    });

    fileInput.addEventListener("change", (e) => {
      const file = e.target.files && e.target.files[0];
      if (file) loadSelectedFile(file);
    });

    ["dragenter", "dragover"].forEach((evt) => {
      dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropzone.classList.add("drag-over");
      });
    });

    ["dragleave", "drop"].forEach((evt) => {
      dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropzone.classList.remove("drag-over");
      });
    });

    dropzone.addEventListener("drop", (e) => {
      const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      if (file) loadSelectedFile(file);
    });
  }

  if (analyzeBtn) analyzeBtn.addEventListener("click", runAnalysis);

  sampleTriggers.forEach((btn) => {
    btn.addEventListener("click", () => {
      loadSampleAndAnalyze(btn.dataset.sampleSrc, btn.dataset.sampleName);
    });
  });

  renderIdleState();
})();

// Wake the inference container in the background while the visitor reads the page.
// Failure is harmless, so errors are ignored.
fetch('/api/warmup', { method: 'POST', keepalive: true }).catch(() => {});
