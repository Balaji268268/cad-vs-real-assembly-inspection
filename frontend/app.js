const state = {
  samples: [],
  activeSampleId: null,
  currentPayload: null,
  activeImageKey: "submission_panel",
};

const sampleListEl = document.getElementById("sample-list");
const bannerEl = document.getElementById("status-banner");
const resultsArea = document.getElementById("results-area");
const mainPreview = document.getElementById("main-preview");
const showOccludedEl = document.getElementById("show-occluded");

function showBanner(msg, isError = false) {
  bannerEl.textContent = msg;
  bannerEl.className = isError ? "banner error" : "banner";
}

function hideBanner() {
  bannerEl.className = "banner hidden";
}

document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
  });
});

document.querySelectorAll(".chip-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".chip-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.activeImageKey = btn.dataset.img;
    if (state.currentPayload) {
      mainPreview.src = `${state.currentPayload.images[state.activeImageKey]}?t=${Date.now()}`;
    }
  });
});

showOccludedEl.addEventListener("change", () => {
  if (state.currentPayload) renderTable(state.currentPayload.report.parts);
});

document.getElementById("rerun-btn").addEventListener("click", () => {
  if (state.activeSampleId) loadSample(state.activeSampleId, true);
});

function renderSamples() {
  sampleListEl.innerHTML = "";
  state.samples.forEach((s) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `sample-btn ${s.sample_id === state.activeSampleId ? "active" : ""}`;
    const dot = document.createElement("span");
    let dotClass = "pill-dot";
    if (s.cached_summary) {
      dotClass += s.cached_summary.absent > 0 ? " fail" : " pass";
    }
    dot.className = dotClass;
    const label = document.createElement("span");
    label.textContent = `${s.case_group} / ${s.real_name}`;
    btn.appendChild(dot);
    btn.appendChild(label);
    btn.addEventListener("click", () => loadSample(s.sample_id, false));
    sampleListEl.appendChild(btn);
  });
}

function renderTable(parts) {
  const tbody = document.getElementById("parts-tbody");
  tbody.innerHTML = "";
  const showOcc = showOccludedEl.checked;
  const sorted = [...parts]
    .filter((p) => showOcc || p.visible_in_cad)
    .sort((a, b) => {
      const rank = { ABSENT: 0, PRESENT: 1, NOT_VISIBLE: 2 };
      return (rank[a.status] - rank[b.status]) || (a.stencil_value - b.stencil_value);
    });

  sorted.forEach((p) => {
    const tr = document.createElement("tr");
    const sc = p.scores || {};
    const badgeCls =
      p.status === "PRESENT" ? "badge-present" : p.status === "ABSENT" ? "badge-absent" : "badge-occluded";
    const ps2Cls = p.ps2_status === "MISPLACED" || p.ps2_status === "WRONG_SIZE" ? "badge-warn" : "";

    const cells = [
      { text: `#${p.stencil_value}`, cls: "mono" },
      { text: p.name },
      { text: p.status, badge: badgeCls },
      { text: p.visible_in_cad ? `${p.confidence.toFixed(2)} (${p.confidence_band})` : "-", cls: "mono" },
      { text: sc.dino_cad != null ? sc.dino_cad.toFixed(2) : "-", cls: "mono" },
      { text: sc.dino_sibling != null && sc.dino_sibling >= 0 ? sc.dino_sibling.toFixed(2) : "-", cls: "mono" },
      { text: sc.depth_relief != null ? `${sc.depth_relief >= 0 ? "+" : ""}${sc.depth_relief.toFixed(3)}` : "-", cls: "mono" },
      { text: p.ps2_status || "-", badge: ps2Cls },
      { text: p.reason || "" },
    ];

    cells.forEach((c) => {
      const td = document.createElement("td");
      if (c.cls) td.className = c.cls;
      if (c.badge) {
        const sp = document.createElement("span");
        sp.className = `badge ${c.badge}`;
        sp.textContent = c.text;
        td.appendChild(sp);
      } else {
        td.textContent = c.text;
      }
      tr.appendChild(td);
    });
    tbody.appendChild(tr);
  });
}

function renderPayload(payload) {
  state.currentPayload = payload;
  const rep = payload.report;
  const nAbs = rep.summary.absent;
  const verdictEl = document.getElementById("kpi-verdict");
  verdictEl.textContent = nAbs > 0 ? `FAIL (${nAbs} missing)` : "PASS (all present)";
  verdictEl.className = `kpi-value ${nAbs > 0 ? "text-red" : "text-green"}`;

  document.getElementById("kpi-present").textContent = String(rep.summary.present);
  document.getElementById("kpi-absent").textContent = String(rep.summary.absent);
  document.getElementById("kpi-occluded").textContent = String(rep.summary.not_visible);

  mainPreview.src = `${payload.images[state.activeImageKey]}?t=${Date.now()}`;
  document.getElementById("dl-panel").href = payload.images.submission_panel;
  document.getElementById("dl-json").href = payload.downloads.json;
  document.getElementById("dl-csv").href = payload.downloads.csv;

  renderTable(rep.parts);
  resultsArea.classList.remove("hidden");
}

async function loadSample(sampleId, force = false) {
  state.activeSampleId = sampleId;
  renderSamples();
  showBanner(`Inspecting ${sampleId}...`);
  try {
    const res = await fetch(`/api/inspect/sample/${encodeURIComponent(sampleId)}?force=${force}`, { method: "POST" });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail?.message || "Inspection failed");
    hideBanner();
    renderPayload(data);
  } catch (err) {
    showBanner(err.message, true);
  }
}

document.getElementById("upload-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const fd = new FormData(e.target);
  document.querySelector('[data-tab="inspect"]').click();
  showBanner("Running CAD-vs-Real inspection on uploaded files...");
  try {
    const res = await fetch("/api/inspect/upload", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail?.message || "Upload failed");
    hideBanner();
    renderPayload(data);
  } catch (err) {
    showBanner(err.message, true);
  }
});

async function init() {
  const res = await fetch("/api/samples");
  const data = await res.json();
  state.samples = data.samples || [];
  renderSamples();
  if (state.samples.length > 0) {
    const preferred = state.samples.find((s) => s.real_name === "BG_00_TestImage.png") || state.samples[0];
    loadSample(preferred.sample_id, false);
  }
}

init();
