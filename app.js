/**
 * Dancesport Biomechanics Analyzer — Interactive Web App
 * Supports:
 *   1. Preloaded 6-stage Python pipeline demo with video-synced telemetry charts
 *   2. In-browser real-time AI Pose Analysis using MediaPipe Tasks Vision (WebGL/WASM)
 *   3. Local 3_biomechanics.csv drag-and-drop report viewer
 */

const COLORS = {
  leader: "#0c6e9e",
  follower: "#c8324b",
  stability: "#16794c",
  grid: "rgba(20, 24, 31, 0.08)",
  axis: "#6f7785",
  playhead: "#14181f",
};

// MediaPipe 33-landmark skeleton connections (arms, torso, legs, head)
const MP_EDGES = [
  [11, 12], [11, 13], [13, 15], [12, 14], [14, 16],
  [11, 23], [12, 24], [23, 24],
  [23, 25], [25, 27], [24, 26], [26, 28],
];

// ============================================================================
// CSV Parsing & Biomechanical Summary Helpers
// ============================================================================
function parseCSV(text) {
  const lines = text.trim().split(/\r?\n/);
  if (lines.length < 2) return [];
  const headers = lines[0].split(",").map((h) => h.trim());
  const rows = [];
  for (let i = 1; i < lines.length; i++) {
    if (!lines[i].trim()) continue;
    const cols = lines[i].split(",");
    const obj = {};
    headers.forEach((h, idx) => {
      const raw = (cols[idx] ?? "").trim();
      const num = raw === "" ? NaN : Number(raw);
      obj[h] = Number.isNaN(num) ? NaN : num;
    });
    rows.push(obj);
  }
  return rows;
}

function validNums(rows, key, absVal = false) {
  const arr = [];
  for (const r of rows) {
    const v = r[key];
    if (typeof v === "number" && Number.isFinite(v)) {
      arr.push(absVal ? Math.abs(v) : v);
    }
  }
  return arr;
}

function meanOf(arr) {
  if (!arr.length) return NaN;
  return arr.reduce((a, b) => a + b, 0) / arr.length;
}

function rangeOf(arr) {
  if (!arr.length) return NaN;
  let mn = Infinity;
  let mx = -Infinity;
  for (const v of arr) {
    if (v < mn) mn = v;
    if (v > mx) mx = v;
  }
  return mx - mn;
}

function fmt(val, digits = 1, suffix = "") {
  return Number.isFinite(val) ? `${val.toFixed(digits)}${suffix}` : "N/A";
}

function buildCoachingFeedback(rows) {
  if (!rows.length) {
    return ["분석 데이터가 비어 있습니다. 영상 분석을 실행하거나 유효한 CSV를 업로드해 주세요."];
  }
  const stab = meanOf(validNums(rows, "frame_stability_score"));
  const lTilt = meanOf(validNums(rows, "leader_shoulder_tilt_deg", true));
  const fTilt = meanOf(validNums(rows, "follower_shoulder_tilt_deg", true));
  const lSpine = meanOf(validNums(rows, "leader_spine_lean_deg"));
  const lKnee = meanOf(validNums(rows, "leader_avg_knee_deg"));
  const lRiseAmp = rangeOf(validNums(rows, "leader_rise_fall_pct"));
  const syncDiff = meanOf(validNums(rows, "rise_sync_diff_pct"));

  const notes = [];
  if (Number.isFinite(stab)) {
    if (stab >= 80) {
      notes.push(`종합 프레임 안정성 ${stab.toFixed(1)}점으로 우수합니다. 현재 상체 홀드와 중심 이동의 일관성을 유지하세요.`);
    } else if (stab >= 60) {
      notes.push(`종합 프레임 안정성 ${stab.toFixed(1)}점으로 양호하나, 회전·전환 구간에서 상체 흔들림 보완이 필요합니다.`);
    } else {
      notes.push(`종합 프레임 안정성 ${stab.toFixed(1)}점으로 개선 여지가 큽니다. 코어 고정 및 스웨이 제어 훈련을 권장합니다.`);
    }
  }
  if (Number.isFinite(lTilt)) {
    if (lTilt <= 6) {
      notes.push(`리더(Leader) 평균 어깨 기울기 ${lTilt.toFixed(1)}°로 수평 프레임이 안정적으로 유지되고 있습니다.`);
    } else {
      notes.push(`리더(Leader) 평균 어깨 기울기가 ${lTilt.toFixed(1)}°로 다소 큽니다. 팔꿈치 라인을 수평으로 유지하며 어깨 들림을 방지하세요.`);
    }
  }
  if (Number.isFinite(fTilt) && fTilt > 8) {
    notes.push(`팔로워(Follower) 평균 어깨 기울기 ${fTilt.toFixed(1)}°: 쉐이프(Shape) 확장 시 어깨선이 꺾이지 않도록 흉추 신전을 활용하세요.`);
  }
  if (Number.isFinite(lRiseAmp) && Number.isFinite(lKnee)) {
    if (lRiseAmp < 2.0) {
      notes.push(`Rise & Fall 진폭이 ${lRiseAmp.toFixed(1)}%로 얕습니다. 평균 무릎 각도(${lKnee.toFixed(1)}°)를 로어링 구간에서 더 깊게 활용해 스윙 추진력을 높이세요.`);
    } else {
      notes.push(`Rise & Fall 진폭 ${lRiseAmp.toFixed(1)}%, 평균 무릎 굴곡 ${lKnee.toFixed(1)}°로 자연스러운 수직 리듬이 형성되어 있습니다.`);
    }
  }
  if (Number.isFinite(lSpine) && lSpine > 12) {
    notes.push(`상체 축 기울기(Spine Lean)가 평균 ${lSpine.toFixed(1)}°입니다. 골반-흉곽-머리 정렬(Poise)을 수직선 가까이로 세워 밸런스를 확보하세요.`);
  }
  if (Number.isFinite(syncDiff)) {
    if (syncDiff <= 2.5) {
      notes.push(`커플 Rise & Fall 동기화 오차 ${syncDiff.toFixed(2)}%로 리더-팔로워 간 호흡과 타이밍이 매우 잘 맞습니다.`);
    } else {
      notes.push(`커플 Rise & Fall 동기화 오차 ${syncDiff.toFixed(2)}%: 로어링 시작 박자와 발목 신전 타이밍을 맞추는 카운트 연습을 권장합니다.`);
    }
  }
  return notes.length ? notes.slice(0, 5) : ["충분한 키포인트가 검출되지 않아 코칭 요약을 생성할 수 없습니다."];
}

function renderSummaryTable(tbodyEl, rows) {
  const metrics = [
    ["Rise & Fall 진폭 (%)", fmt(rangeOf(validNums(rows, "leader_rise_fall_pct")), 2, "%"), fmt(rangeOf(validNums(rows, "follower_rise_fall_pct")), 2, "%")],
    ["어깨 기울기 평균 (|°|)", fmt(meanOf(validNums(rows, "leader_shoulder_tilt_deg", true)), 2, "°"), fmt(meanOf(validNums(rows, "follower_shoulder_tilt_deg", true)), 2, "°")],
    ["상체 축 기울기 평균 (°)", fmt(meanOf(validNums(rows, "leader_spine_lean_deg")), 2, "°"), fmt(meanOf(validNums(rows, "follower_spine_lean_deg")), 2, "°")],
    ["무릎 굴곡 평균 (°)", fmt(meanOf(validNums(rows, "leader_avg_knee_deg")), 1, "°"), fmt(meanOf(validNums(rows, "follower_avg_knee_deg")), 1, "°")],
    ["팔꿈치 홀드 각도 (°)", fmt(meanOf(validNums(rows, "leader_avg_elbow_deg")), 1, "°"), fmt(meanOf(validNums(rows, "follower_avg_elbow_deg")), 1, "°")],
    ["프레임 확장 비율", fmt(meanOf(validNums(rows, "leader_frame_open_ratio")), 2, "x"), fmt(meanOf(validNums(rows, "follower_frame_open_ratio")), 2, "x")],
    ["평균 이동 속도 (px/s)", fmt(meanOf(validNums(rows, "leader_com_speed_px_s")), 1, ""), fmt(meanOf(validNums(rows, "follower_com_speed_px_s")), 1, "")],
  ];
  tbodyEl.innerHTML = metrics
    .map(
      ([label, lVal, fVal]) =>
        `<tr><td>${label}</td><td class="num">${lVal}</td><td class="num">${fVal}</td></tr>`
    )
    .join("");
}

function renderFeedbackList(listEl, notes) {
  listEl.innerHTML = notes
    .map((n, i) => `<li class="feedback-item"><span class="feedback-idx">0${i + 1}</span>${n}</li>`)
    .join("");
}

// ============================================================================
// Canvas 2D Telemetry Line Chart Renderer
// ============================================================================
function drawTelemetryChart(canvas, seriesList, currentIdx, yMin, yMax) {
  const dpr = window.devicePixelRatio || 1;
  const cssW = canvas.clientWidth || 540;
  const cssH = canvas.clientHeight || 112;
  if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, cssW, cssH);

  const padL = 38;
  const padR = 12;
  const padT = 10;
  const padB = 14;
  const plotW = Math.max(10, cssW - padL - padR);
  const plotH = Math.max(10, cssH - padT - padB);
  const ySpan = Math.max(1e-6, yMax - yMin);

  // Horizontal gridlines & labels
  ctx.font = '10px "JetBrains Mono", monospace';
  ctx.fillStyle = COLORS.axis;
  ctx.strokeStyle = COLORS.grid;
  ctx.lineWidth = 1;

  for (const frac of [0, 0.5, 1]) {
    const gy = padT + plotH * (1 - frac);
    ctx.beginPath();
    ctx.moveTo(padL, gy);
    ctx.lineTo(padL + plotW, gy);
    ctx.stroke();
    const tickVal = yMin + frac * (yMax - yMin);
    ctx.fillText(tickVal.toFixed(0), 4, gy + 3.5);
  }

  const totalN = seriesList.length ? seriesList[0].data.length : 0;
  if (totalN < 2) {
    ctx.restore();
    return;
  }

  for (const s of seriesList) {
    ctx.beginPath();
    ctx.strokeStyle = s.color;
    ctx.lineWidth = s.width || 2;
    if (s.dashed) ctx.setLineDash([4, 3]);
    else ctx.setLineDash([]);

    let started = false;
    for (let i = 0; i < s.data.length; i++) {
      const v = s.data[i];
      if (!Number.isFinite(v)) {
        started = false;
        continue;
      }
      const x = padL + (i / Math.max(1, totalN - 1)) * plotW;
      const y = padT + plotH - Math.max(0, Math.min(1, (v - yMin) / ySpan)) * plotH;
      if (!started) {
        ctx.moveTo(x, y);
        started = true;
      } else {
        ctx.lineTo(x, y);
      }
    }
    ctx.stroke();
    ctx.setLineDash([]);

    // Active dot at playhead
    if (currentIdx >= 0 && currentIdx < s.data.length && Number.isFinite(s.data[currentIdx])) {
      const x = padL + (currentIdx / Math.max(1, totalN - 1)) * plotW;
      const y = padT + plotH - Math.max(0, Math.min(1, (s.data[currentIdx] - yMin) / ySpan)) * plotH;
      ctx.beginPath();
      ctx.fillStyle = s.color;
      ctx.arc(x, y, 3.6, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  // Playhead vertical line
  if (currentIdx >= 0 && currentIdx < totalN) {
    const px = padL + (currentIdx / Math.max(1, totalN - 1)) * plotW;
    ctx.beginPath();
    ctx.strokeStyle = COLORS.playhead;
    ctx.lineWidth = 1.2;
    ctx.moveTo(px, padT);
    ctx.lineTo(px, padT + plotH);
    ctx.stroke();
  }

  ctx.restore();
}

// ============================================================================
// Tab Switching
// ============================================================================
const tabButtons = document.querySelectorAll(".nav-tab");
const tabPanels = {
  demo: document.getElementById("panel-demo"),
  live: document.getElementById("panel-live"),
  csv: document.getElementById("panel-csv"),
};

tabButtons.forEach((btn) => {
  btn.addEventListener("click", () => {
    const target = btn.dataset.tab;
    tabButtons.forEach((b) => {
      const active = b.dataset.tab === target;
      b.classList.toggle("active", active);
      b.setAttribute("aria-selected", String(active));
    });
    Object.entries(tabPanels).forEach(([key, el]) => {
      el.classList.toggle("active", key === target);
    });
    if (target === "demo") redrawDemoCharts();
    if (target === "live") redrawLiveCharts();
    if (target === "csv") redrawCsvCharts();
  });
});

// ============================================================================
// TAB 1: Preloaded Demo Dashboard
// ============================================================================
let demoRows = [];
let demoFrameIdx = 0;

const demoVideo = document.getElementById("demo-video");
const demoChartRise = document.getElementById("demo-chart-rise");
const demoChartTilt = document.getElementById("demo-chart-tilt");
const demoChartKnee = document.getElementById("demo-chart-knee");
const demoTimeReadout = document.getElementById("demo-time-readout");

function redrawDemoCharts() {
  if (!demoRows.length) return;
  const idx = Math.max(0, Math.min(demoRows.length - 1, demoFrameIdx));
  const row = demoRows[idx];

  const lRise = demoRows.map((r) => r.leader_rise_fall_pct);
  const fRise = demoRows.map((r) => r.follower_rise_fall_pct);
  const lTilt = demoRows.map((r) => r.leader_shoulder_tilt_deg);
  const fTilt = demoRows.map((r) => r.follower_shoulder_tilt_deg);
  const lKnee = demoRows.map((r) => r.leader_avg_knee_deg);
  const fKnee = demoRows.map((r) => r.follower_avg_knee_deg);
  const stab = demoRows.map((r) => r.frame_stability_score);

  const riseAbsMax = Math.max(6, ...lRise.concat(fRise).filter(Number.isFinite).map(Math.abs));
  const riseLim = Math.ceil(riseAbsMax / 2) * 2;
  const tiltAbsMax = Math.max(20, ...lTilt.concat(fTilt).filter(Number.isFinite).map(Math.abs));
  const tiltLim = Math.min(70, Math.ceil(tiltAbsMax / 10) * 10);

  drawTelemetryChart(
    demoChartRise,
    [
      { data: lRise, color: COLORS.leader },
      { data: fRise, color: COLORS.follower },
    ],
    idx,
    -riseLim,
    riseLim
  );
  drawTelemetryChart(
    demoChartTilt,
    [
      { data: lTilt, color: COLORS.leader },
      { data: fTilt, color: COLORS.follower },
    ],
    idx,
    -tiltLim,
    tiltLim
  );
  drawTelemetryChart(
    demoChartKnee,
    [
      { data: lKnee, color: COLORS.leader },
      { data: fKnee, color: COLORS.follower },
      { data: stab, color: COLORS.stability, dashed: true },
    ],
    idx,
    40,
    185
  );

  document.getElementById("demo-val-rise-l").textContent = `L: ${fmt(row.leader_rise_fall_pct, 1, "%")}`;
  document.getElementById("demo-val-rise-f").textContent = `F: ${fmt(row.follower_rise_fall_pct, 1, "%")}`;
  document.getElementById("demo-val-tilt-l").textContent = `L: ${fmt(row.leader_shoulder_tilt_deg, 1, "°")}`;
  document.getElementById("demo-val-tilt-f").textContent = `F: ${fmt(row.follower_shoulder_tilt_deg, 1, "°")}`;
  document.getElementById("demo-val-knee-l").textContent = `L-Kn: ${fmt(row.leader_avg_knee_deg, 1, "°")}`;
  document.getElementById("demo-val-knee-f").textContent = `F-Kn: ${fmt(row.follower_avg_knee_deg, 1, "°")}`;
  document.getElementById("demo-val-stab").textContent = `Score: ${fmt(row.frame_stability_score, 1, "")}`;
  demoTimeReadout.textContent = `Frame ${idx + 1} / ${demoRows.length} · ${(row.time_sec || 0).toFixed(2)}s`;
}

function bindChartScrub(canvas) {
  canvas.addEventListener("click", (ev) => {
    if (!demoRows.length) return;
    const rect = canvas.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (ev.clientX - rect.left - 38) / Math.max(10, rect.width - 50)));
    const targetIdx = Math.round(frac * (demoRows.length - 1));
    demoFrameIdx = targetIdx;
    const targetSec = demoRows[targetIdx].time_sec || 0;
    if (Number.isFinite(demoVideo.duration) && demoVideo.duration > 0) {
      demoVideo.currentTime = Math.min(demoVideo.duration, targetSec);
    }
    redrawDemoCharts();
  });
}

[demoChartRise, demoChartTilt, demoChartKnee].forEach(bindChartScrub);

demoVideo.addEventListener("timeupdate", () => {
  if (!demoRows.length) return;
  const t = demoVideo.currentTime;
  const maxT = demoRows[demoRows.length - 1].time_sec || 3.0;
  demoFrameIdx = Math.min(demoRows.length - 1, Math.round((t / Math.max(0.01, maxT)) * (demoRows.length - 1)));
  redrawDemoCharts();
});

// Source & speed buttons
const btnSrcDashboard = document.getElementById("btn-src-dashboard");
const btnSrcRaw = document.getElementById("btn-src-raw");
const btnSpeedHalf = document.getElementById("btn-speed-half");
const btnSpeedNormal = document.getElementById("btn-speed-normal");

function switchDemoSource(src, activeBtn, inactiveBtn) {
  const prevTime = demoVideo.currentTime;
  const wasPlaying = !demoVideo.paused;
  demoVideo.src = src;
  demoVideo.addEventListener(
    "loadedmetadata",
    () => {
      demoVideo.currentTime = Math.min(prevTime, demoVideo.duration || prevTime);
      if (wasPlaying) demoVideo.play().catch(() => {});
    },
    { once: true }
  );
  activeBtn.classList.add("active");
  inactiveBtn.classList.remove("active");
}

btnSrcDashboard.addEventListener("click", () =>
  switchDemoSource("./analysis_output/5_dancesport_dashboard_with_audio.mp4", btnSrcDashboard, btnSrcRaw)
);
btnSrcRaw.addEventListener("click", () =>
  switchDemoSource("./waltz_sample.mp4", btnSrcRaw, btnSrcDashboard)
);

btnSpeedHalf.addEventListener("click", () => {
  demoVideo.playbackRate = 0.5;
  btnSpeedHalf.classList.add("active");
  btnSpeedNormal.classList.remove("active");
});
btnSpeedNormal.addEventListener("click", () => {
  demoVideo.playbackRate = 1.0;
  btnSpeedNormal.classList.add("active");
  btnSpeedHalf.classList.remove("active");
});

const btnTogglePdf = document.getElementById("btn-toggle-pdf");
const pdfPreviewWrap = document.getElementById("pdf-preview-wrap");
btnTogglePdf.addEventListener("click", () => {
  const isOpen = pdfPreviewWrap.classList.toggle("open");
  btnTogglePdf.textContent = isOpen ? "PDF 미리보기 닫기" : "A4 PDF 리포트 미리보기";
});

async function loadDemoData() {
  try {
    const res = await fetch("./analysis_output/3_biomechanics.csv");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const csvText = await res.text();
    demoRows = parseCSV(csvText);

    document.getElementById("demo-kpi-stability").textContent = fmt(
      meanOf(validNums(demoRows, "frame_stability_score")),
      1,
      " 점"
    );
    document.getElementById("demo-kpi-tilt").textContent = fmt(
      meanOf(validNums(demoRows, "leader_shoulder_tilt_deg", true)),
      1,
      "°"
    );
    document.getElementById("demo-kpi-knee").textContent = fmt(
      meanOf(validNums(demoRows, "leader_avg_knee_deg")),
      1,
      "°"
    );
    document.getElementById("demo-kpi-sync").textContent = fmt(
      meanOf(validNums(demoRows, "rise_sync_diff_pct")),
      2,
      " %"
    );

    renderSummaryTable(document.getElementById("demo-summary-tbody"), demoRows);
    renderFeedbackList(document.getElementById("demo-feedback-list"), buildCoachingFeedback(demoRows));
    renderWdsfJudgingPanel(demoRows);
    redrawDemoCharts();
  } catch (err) {
    document.getElementById("demo-feedback-list").innerHTML =
      `<li class="feedback-item">데모 CSV를 불러오지 못했습니다 (${err.message}). 로컬 서버 또는 Vercel 배포 환경에서 열어주세요.</li>`;
  }
}

// ============================================================================
// TAB 2: In-Browser AI Pose Analysis (MediaPipe Pose Landmarker)
// ============================================================================
const liveVideo = document.getElementById("live-video");
const liveCanvas = document.getElementById("live-overlay-canvas");
const liveStatusText = document.getElementById("live-status-text");
const liveProgressFill = document.getElementById("live-progress-fill");
const liveFrameReadout = document.getElementById("live-frame-readout");
const btnLivePick = document.getElementById("btn-live-pick");
const liveVideoInput = document.getElementById("live-video-input");
const btnLiveStart = document.getElementById("btn-live-start");
const btnLiveStop = document.getElementById("btn-live-stop");
const btnLiveUseSample = document.getElementById("btn-live-use-sample");
const btnLiveExportCsv = document.getElementById("btn-live-export-csv");
const liveDropzone = document.getElementById("live-dropzone");

let poseLandmarker = null;
let liveRunning = false;
let liveRows = [];
let liveBaseComL = null;
let liveBaseComF = null;
let liveObjectUrl = null;

function angleDeg2D(a, v, b) {
  if (!a || !v || !b) return NaN;
  const v1x = a.x - v.x;
  const v1y = a.y - v.y;
  const v2x = b.x - v.x;
  const v2y = b.y - v.y;
  const n1 = Math.hypot(v1x, v1y);
  const n2 = Math.hypot(v2x, v2y);
  if (n1 < 1e-5 || n2 < 1e-5) return NaN;
  const cos = Math.max(-1, Math.min(1, (v1x * v2x + v1y * v2y) / (n1 * n2)));
  return (Math.acos(cos) * 180) / Math.PI;
}

function extractMediaPipeBiomech(landmarks, baseComRef) {
  const ls = landmarks[11];
  const rs = landmarks[12];
  const lh = landmarks[23];
  const rh = landmarks[24];
  const shMid = { x: 0.5 * (ls.x + rs.x), y: 0.5 * (ls.y + rs.y) };
  const hipMid = { x: 0.5 * (lh.x + rh.x), y: 0.5 * (lh.y + rh.y) };
  const com = { x: 0.6 * hipMid.x + 0.4 * shMid.x, y: 0.6 * hipMid.y + 0.4 * shMid.y };

  const comYNorm = 1.0 - com.y;
  const base = baseComRef ?? comYNorm;
  const riseFall = (comYNorm - base) * 100.0;

  const shDx = Math.max(1e-5, Math.abs(rs.x - ls.x));
  const shDy = rs.y - ls.y;
  const shoulderTilt = (Math.atan2(shDy, shDx) * 180) / Math.PI;

  const torsoDx = Math.abs(shMid.x - hipMid.x);
  const torsoDy = Math.max(1e-5, hipMid.y - shMid.y);
  const spineLean = (Math.atan2(torsoDx, torsoDy) * 180) / Math.PI;

  const lKnee = angleDeg2D(landmarks[23], landmarks[25], landmarks[27]);
  const rKnee = angleDeg2D(landmarks[24], landmarks[26], landmarks[28]);
  const avgKnee = meanOf([lKnee, rKnee].filter(Number.isFinite));

  const lElbow = angleDeg2D(landmarks[11], landmarks[13], landmarks[15]);
  const rElbow = angleDeg2D(landmarks[12], landmarks[14], landmarks[16]);
  const avgElbow = meanOf([lElbow, rElbow].filter(Number.isFinite));

  const shW = Math.hypot(rs.x - ls.x, rs.y - ls.y);
  const wrW = Math.hypot(landmarks[16].x - landmarks[15].x, landmarks[16].y - landmarks[15].y);
  const frameOpen = shW > 0.01 ? wrW / shW : NaN;

  return { com, comYNorm, riseFall, shoulderTilt, spineLean, avgKnee, avgElbow, frameOpen };
}

function redrawLiveCharts() {
  const cRise = document.getElementById("live-chart-rise");
  const cTilt = document.getElementById("live-chart-tilt");
  const cKnee = document.getElementById("live-chart-knee");
  if (!liveRows.length) return;

  const idx = liveRows.length - 1;
  const last = liveRows[idx];
  const lRise = liveRows.map((r) => r.leader_rise_fall_pct);
  const fRise = liveRows.map((r) => r.follower_rise_fall_pct);
  const lTilt = liveRows.map((r) => r.leader_shoulder_tilt_deg);
  const fTilt = liveRows.map((r) => r.follower_shoulder_tilt_deg);
  const lKnee = liveRows.map((r) => r.leader_avg_knee_deg);
  const fKnee = liveRows.map((r) => r.follower_avg_knee_deg);
  const stab = liveRows.map((r) => r.frame_stability_score);

  drawTelemetryChart(cRise, [{ data: lRise, color: COLORS.leader }, { data: fRise, color: COLORS.follower }], idx, -12, 12);
  drawTelemetryChart(cTilt, [{ data: lTilt, color: COLORS.leader }, { data: fTilt, color: COLORS.follower }], idx, -50, 50);
  drawTelemetryChart(
    cKnee,
    [
      { data: lKnee, color: COLORS.leader },
      { data: fKnee, color: COLORS.follower },
      { data: stab, color: COLORS.stability, dashed: true },
    ],
    idx,
    40,
    185
  );

  document.getElementById("live-val-rise-l").textContent = `L: ${fmt(last.leader_rise_fall_pct, 1, "%")}`;
  document.getElementById("live-val-rise-f").textContent = `F: ${fmt(last.follower_rise_fall_pct, 1, "%")}`;
  document.getElementById("live-val-tilt-l").textContent = `L: ${fmt(last.leader_shoulder_tilt_deg, 1, "°")}`;
  document.getElementById("live-val-tilt-f").textContent = `F: ${fmt(last.follower_shoulder_tilt_deg, 1, "°")}`;
  document.getElementById("live-val-knee-l").textContent = `L-Kn: ${fmt(last.leader_avg_knee_deg, 1, "°")}`;
  document.getElementById("live-val-knee-f").textContent = `F-Kn: ${fmt(last.follower_avg_knee_deg, 1, "°")}`;
  document.getElementById("live-val-stab").textContent = `Score: ${fmt(last.frame_stability_score, 1, "")}`;
}

function drawPoseOverlay(poses) {
  const vw = liveVideo.videoWidth || 1280;
  const vh = liveVideo.videoHeight || 720;
  if (liveCanvas.width !== vw || liveCanvas.height !== vh) {
    liveCanvas.width = vw;
    liveCanvas.height = vh;
  }
  const ctx = liveCanvas.getContext("2d");
  ctx.clearRect(0, 0, vw, vh);

  const comPts = [];
  poses.forEach((lm, idx) => {
    const color = idx === 0 ? "#38bdf8" : "#fb7185";
    ctx.strokeStyle = color;
    ctx.lineWidth = Math.max(2.5, vw / 360);
    for (const [a, b] of MP_EDGES) {
      const pa = lm[a];
      const pb = lm[b];
      if (!pa || !pb) continue;
      ctx.beginPath();
      ctx.moveTo(pa.x * vw, pa.y * vh);
      ctx.lineTo(pb.x * vw, pb.y * vh);
      ctx.stroke();
    }
    ctx.fillStyle = "#ffffff";
    for (const k of [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]) {
      const p = lm[k];
      if (!p) continue;
      ctx.beginPath();
      ctx.arc(p.x * vw, p.y * vh, Math.max(3.5, vw / 280), 0, Math.PI * 2);
      ctx.fill();
    }
    const shM = { x: 0.5 * (lm[11].x + lm[12].x), y: 0.5 * (lm[11].y + lm[12].y) };
    const hpM = { x: 0.5 * (lm[23].x + lm[24].x), y: 0.5 * (lm[23].y + lm[24].y) };
    const cx = (0.6 * hpM.x + 0.4 * shM.x) * vw;
    const cy = (0.6 * hpM.y + 0.4 * shM.y) * vh;
    comPts.push({ x: cx, y: cy });
    ctx.fillStyle = "#facc15";
    ctx.beginPath();
    ctx.arc(cx, cy, Math.max(5.5, vw / 180), 0, Math.PI * 2);
    ctx.fill();
  });

  if (comPts.length >= 2) {
    ctx.strokeStyle = "#5eead4";
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.moveTo(comPts[0].x, comPts[0].y);
    ctx.lineTo(comPts[1].x, comPts[1].y);
    ctx.stroke();
  }
}

async function ensurePoseLandmarker() {
  if (poseLandmarker) return poseLandmarker;
  liveStatusText.textContent = "MediaPipe Pose AI 모델 로딩 중... (최초 1회 약 3~5초 소요)";
  const visionMod = await import("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14");
  const fileset = await visionMod.FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
  );
  poseLandmarker = await visionMod.PoseLandmarker.createFromOptions(fileset, {
    baseOptions: {
      modelAssetPath:
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
      delegate: "GPU",
    },
    runningMode: "VIDEO",
    numPoses: 2,
    minPoseDetectionConfidence: 0.45,
    minPosePresenceConfidence: 0.45,
    minTrackingConfidence: 0.45,
  });
  return poseLandmarker;
}

function loadLiveVideoSource(url, label) {
  liveRunning = false;
  liveRows = [];
  liveBaseComL = null;
  liveBaseComF = null;
  liveVideo.src = url;
  liveVideo.load();
  btnLiveStart.disabled = false;
  btnLiveExportCsv.disabled = true;
  liveProgressFill.style.width = "0%";
  liveFrameReadout.textContent = "분석 프레임: 0";
  liveStatusText.textContent = `영상 준비 완료: ${label} — [AI 포즈 분석 시작] 버튼을 눌러 실행하세요.`;
}

btnLivePick.addEventListener("click", () => liveVideoInput.click());
liveVideoInput.addEventListener("change", () => {
  const file = liveVideoInput.files?.[0];
  if (!file) return;
  if (liveObjectUrl) URL.revokeObjectURL(liveObjectUrl);
  liveObjectUrl = URL.createObjectURL(file);
  loadLiveVideoSource(liveObjectUrl, file.name);
});

liveDropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  liveDropzone.classList.add("dragover");
});
liveDropzone.addEventListener("dragleave", () => liveDropzone.classList.remove("dragover"));
liveDropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  liveDropzone.classList.remove("dragover");
  const file = e.dataTransfer?.files?.[0];
  if (file && file.type.startsWith("video/")) {
    if (liveObjectUrl) URL.revokeObjectURL(liveObjectUrl);
    liveObjectUrl = URL.createObjectURL(file);
    loadLiveVideoSource(liveObjectUrl, file.name);
  }
});

btnLiveUseSample.addEventListener("click", () => {
  loadLiveVideoSource("./waltz_sample.mp4", "waltz_sample.mp4 (내장 샘플)");
});

btnLiveStart.addEventListener("click", async () => {
  try {
    btnLiveStart.disabled = true;
    btnLiveStop.disabled = false;
    btnLiveExportCsv.disabled = true;
    liveRows = [];
    liveBaseComL = null;
    liveBaseComF = null;

    const landmarker = await ensurePoseLandmarker();
    liveRunning = true;
    liveVideo.currentTime = 0;
    await liveVideo.play();
    liveStatusText.textContent = "실시간 AI 포즈 분석 진행 중...";

    let lastTimestampMs = -1;
    const step = () => {
      if (!liveRunning) return;
      if (liveVideo.ended || liveVideo.paused) {
        liveRunning = false;
        btnLiveStart.disabled = false;
        btnLiveStop.disabled = true;
        btnLiveExportCsv.disabled = liveRows.length === 0;
        liveProgressFill.style.width = "100%";
        liveStatusText.textContent = `분석 완료: 총 ${liveRows.length} 프레임 생체역학 지표 추출 완료`;
        renderFeedbackList(document.getElementById("live-feedback-list"), buildCoachingFeedback(liveRows));
        return;
      }

      const nowMs = Math.round(liveVideo.currentTime * 1000);
      if (nowMs > lastTimestampMs && liveVideo.readyState >= 2) {
        lastTimestampMs = nowMs;
        const result = landmarker.detectForVideo(liveVideo, performance.now());
        // Sort poses left-to-right for consistent Leader / Follower slot assignment
        const poses = (result.landmarks || []).slice().sort((a, b) => a[11].x - b[11].x);
        drawPoseOverlay(poses);

        const bL = poses[0] ? extractMediaPipeBiomech(poses[0], liveBaseComL) : null;
        const bF = poses[1] ? extractMediaPipeBiomech(poses[1], liveBaseComF) : null;
        if (bL && liveBaseComL === null) liveBaseComL = bL.comYNorm;
        if (bF && liveBaseComF === null) liveBaseComF = bF.comYNorm;

        const syncDiff = bL && bF ? Math.abs(bL.riseFall - bF.riseFall) : NaN;
        const meanTilt = meanOf([bL?.shoulderTilt, bF?.shoulderTilt].filter(Number.isFinite).map(Math.abs));
        const meanSpine = meanOf([bL?.spineLean, bF?.spineLean].filter(Number.isFinite));
        const stab = Number.isFinite(meanTilt)
          ? Math.max(
              0,
              Math.min(
                100,
                100 - Math.min(35, meanTilt * 1.8) - Math.min(35, Math.max(0, (meanSpine || 0) - 5) * 1.5) - Math.min(25, (syncDiff || 0) * 2)
              )
            )
          : NaN;

        liveRows.push({
          frame: liveRows.length,
          time_sec: Number(liveVideo.currentTime.toFixed(3)),
          leader_rise_fall_pct: bL ? Number(bL.riseFall.toFixed(3)) : NaN,
          leader_shoulder_tilt_deg: bL ? Number(bL.shoulderTilt.toFixed(2)) : NaN,
          leader_spine_lean_deg: bL ? Number(bL.spineLean.toFixed(2)) : NaN,
          leader_avg_knee_deg: bL ? Number(bL.avgKnee.toFixed(2)) : NaN,
          leader_avg_elbow_deg: bL ? Number(bL.avgElbow.toFixed(2)) : NaN,
          leader_frame_open_ratio: bL ? Number(bL.frameOpen.toFixed(3)) : NaN,
          follower_rise_fall_pct: bF ? Number(bF.riseFall.toFixed(3)) : NaN,
          follower_shoulder_tilt_deg: bF ? Number(bF.shoulderTilt.toFixed(2)) : NaN,
          follower_spine_lean_deg: bF ? Number(bF.spineLean.toFixed(2)) : NaN,
          follower_avg_knee_deg: bF ? Number(bF.avgKnee.toFixed(2)) : NaN,
          follower_avg_elbow_deg: bF ? Number(bF.avgElbow.toFixed(2)) : NaN,
          follower_frame_open_ratio: bF ? Number(bF.frameOpen.toFixed(3)) : NaN,
          rise_sync_diff_pct: Number.isFinite(syncDiff) ? Number(syncDiff.toFixed(3)) : NaN,
          frame_stability_score: Number.isFinite(stab) ? Number(stab.toFixed(2)) : NaN,
        });

        liveFrameReadout.textContent = `분석 프레임: ${liveRows.length} (${liveVideo.currentTime.toFixed(2)}s)`;
        if (liveVideo.duration > 0) {
          liveProgressFill.style.width = `${Math.min(100, (liveVideo.currentTime / liveVideo.duration) * 100).toFixed(1)}%`;
        }
        if (liveRows.length % 2 === 0) redrawLiveCharts();
      }
      requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  } catch (err) {
    liveRunning = false;
    btnLiveStart.disabled = false;
    btnLiveStop.disabled = true;
    liveStatusText.textContent = `오류: ${err.message}`;
  }
});

btnLiveStop.addEventListener("click", () => {
  liveRunning = false;
  liveVideo.pause();
  btnLiveStart.disabled = false;
  btnLiveStop.disabled = true;
  btnLiveExportCsv.disabled = liveRows.length === 0;
  liveStatusText.textContent = `중지됨 (${liveRows.length} 프레임 수집됨)`;
  if (liveRows.length) {
    renderFeedbackList(document.getElementById("live-feedback-list"), buildCoachingFeedback(liveRows));
  }
});

btnLiveExportCsv.addEventListener("click", () => {
  if (!liveRows.length) return;
  const headers = Object.keys(liveRows[0]);
  const csvLines = [headers.join(",")].concat(
    liveRows.map((r) => headers.map((h) => (Number.isFinite(r[h]) ? r[h] : "")).join(","))
  );
  const blob = new Blob([csvLines.join("\n")], { type: "text/csv;charset=utf-8;" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "browser_biomechanics.csv";
  a.click();
});

document.getElementById("btn-live-print").addEventListener("click", () => window.print());

// ============================================================================
// TAB 3: Local Pipeline CSV Report Viewer
// ============================================================================
let csvRows = [];
const csvDropzone = document.getElementById("csv-dropzone");
const csvFileInput = document.getElementById("csv-file-input");

function redrawCsvCharts() {
  if (!csvRows.length) return;
  const lRise = csvRows.map((r) => r.leader_rise_fall_pct);
  const fRise = csvRows.map((r) => r.follower_rise_fall_pct);
  const lTilt = csvRows.map((r) => r.leader_shoulder_tilt_deg);
  const fTilt = csvRows.map((r) => r.follower_shoulder_tilt_deg);
  const lKnee = csvRows.map((r) => r.leader_avg_knee_deg);
  const fKnee = csvRows.map((r) => r.follower_avg_knee_deg);
  const stab = csvRows.map((r) => r.frame_stability_score);

  const riseMax = Math.max(6, ...lRise.concat(fRise).filter(Number.isFinite).map(Math.abs));
  const tiltMax = Math.max(20, ...lTilt.concat(fTilt).filter(Number.isFinite).map(Math.abs));

  drawTelemetryChart(
    document.getElementById("csv-chart-rise"),
    [{ data: lRise, color: COLORS.leader }, { data: fRise, color: COLORS.follower }],
    -1,
    -Math.ceil(riseMax),
    Math.ceil(riseMax)
  );
  drawTelemetryChart(
    document.getElementById("csv-chart-tilt"),
    [{ data: lTilt, color: COLORS.leader }, { data: fTilt, color: COLORS.follower }],
    -1,
    -Math.min(70, Math.ceil(tiltMax)),
    Math.min(70, Math.ceil(tiltMax))
  );
  drawTelemetryChart(
    document.getElementById("csv-chart-knee"),
    [
      { data: lKnee, color: COLORS.leader },
      { data: fKnee, color: COLORS.follower },
      { data: stab, color: COLORS.stability, dashed: true },
    ],
    -1,
    40,
    185
  );
}

function handleCsvFile(file) {
  const reader = new FileReader();
  reader.onload = () => {
    csvRows = parseCSV(String(reader.result || ""));
    document.getElementById("csv-meta-info").textContent = `${file.name} · ${csvRows.length} 프레임`;
    document.getElementById("csv-kpi-stability").textContent = fmt(
      meanOf(validNums(csvRows, "frame_stability_score")),
      1,
      " 점"
    );
    document.getElementById("csv-kpi-tilt").textContent = fmt(
      meanOf(validNums(csvRows, "leader_shoulder_tilt_deg", true)),
      1,
      "°"
    );
    document.getElementById("csv-kpi-knee").textContent = fmt(
      meanOf(validNums(csvRows, "leader_avg_knee_deg")),
      1,
      "°"
    );
    document.getElementById("csv-kpi-sync").textContent = fmt(
      meanOf(validNums(csvRows, "rise_sync_diff_pct")),
      2,
      " %"
    );
    renderSummaryTable(document.getElementById("csv-summary-tbody"), csvRows);
    renderFeedbackList(document.getElementById("csv-feedback-list"), buildCoachingFeedback(csvRows));
    redrawCsvCharts();
  };
  reader.readAsText(file, "utf-8");
}

document.getElementById("btn-csv-pick").addEventListener("click", () => csvFileInput.click());
csvFileInput.addEventListener("change", () => {
  if (csvFileInput.files?.[0]) handleCsvFile(csvFileInput.files[0]);
});
csvDropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  csvDropzone.classList.add("dragover");
});
csvDropzone.addEventListener("dragleave", () => csvDropzone.classList.remove("dragover"));
csvDropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  csvDropzone.classList.remove("dragover");
  if (e.dataTransfer?.files?.[0]) handleCsvFile(e.dataTransfer.files[0]);
});
document.getElementById("btn-csv-print").addEventListener("click", () => window.print());

// ============================================================================
// WDSF AJS Judging Sheet Engine (1:1 Mirror of wdsf_judging.py DANCE_RULES)
// ============================================================================
const DANCE_RULES = {
  Waltz: {
    tilt: [[3.0, 9.5], [5.0, 8.5], [7.5, 7.0], [10.5, 5.5]],
    elbow: [[7.0, 9.5], [11.0, 8.5], [16.0, 7.0], [22.0, 5.5]],
    cv: [[10.0, 9.5], [16.0, 8.5], [23.0, 7.0], [32.0, 5.5]],
  },
  Tango: {
    tilt: [[2.5, 9.5], [4.5, 8.5], [7.0, 7.0], [10.0, 5.5]],
    elbow: [[6.5, 9.5], [10.0, 8.5], [15.0, 7.0], [21.0, 5.5]],
    cv: [[9.0, 9.5], [15.0, 8.5], [22.0, 7.0], [30.0, 5.5]],
  },
  Rumba: {
    tilt: [[4.5, 9.5], [7.0, 8.5], [10.0, 7.0], [14.0, 5.5]],
    elbow: [[12.0, 9.5], [18.0, 8.5], [25.0, 7.0], [34.0, 5.5]],
    cv: [[18.0, 9.5], [28.0, 8.5], [40.0, 7.0], [55.0, 5.5]],
  },
  ChaChaCha: {
    tilt: [[5.0, 9.5], [8.0, 8.5], [11.5, 7.0], [15.5, 5.5]],
    elbow: [[14.0, 9.5], [20.0, 8.5], [28.0, 7.0], [38.0, 5.5]],
    cv: [[20.0, 9.5], [30.0, 8.5], [42.0, 7.0], [58.0, 5.5]],
  },
};

function sampleStd(arr) {
  if (arr.length < 2) return NaN;
  const m = meanOf(arr);
  return Math.sqrt(arr.reduce((acc, v) => acc + (v - m) ** 2, 0) / (arr.length - 1));
}

function pickNums(rows, candidates) {
  for (const col of candidates) {
    const vals = validNums(rows, col);
    if (vals.length) return vals;
  }
  return [];
}

function scoreFromThreshold(value, thresholds) {
  if (!Number.isFinite(value)) return NaN;
  for (const [limit, score] of thresholds) {
    if (value <= limit) return score;
  }
  return 4.0;
}

function pairAvg(a, b) {
  const vals = [a, b].filter(Number.isFinite);
  if (!vals.length) return NaN;
  return Number((vals.reduce((x, y) => x + y, 0) / vals.length).toFixed(2));
}

let lastWdsfRows = [];
const judgeFinalScores = ["", "", "", "", ""];
const wdsfCoupleInput = document.getElementById("wdsf-couple-input");
const wdsfDanceSelect = document.getElementById("wdsf-dance-select");

function updateJudgeSummary() {
  const nums = judgeFinalScores.map((s) => Number(s)).filter((n) => Number.isFinite(n) && n > 0);
  const sumEl = document.getElementById("wdsf-judge-sum");
  const bandEl = document.getElementById("wdsf-score-band");
  if (!nums.length) {
    sumEl.textContent = "대기";
    bandEl.textContent = "아래 심판 최종란에 점수 입력";
    return;
  }
  const total = nums.reduce((a, b) => a + b, 0);
  sumEl.textContent = total.toFixed(2);
  bandEl.textContent = `${nums.length}/5 항목 입력 · 평균 ${(total / nums.length).toFixed(2)}`;
}

function renderWdsfJudgingPanel(rows) {
  if (!rows || !rows.length || !wdsfDanceSelect) return;
  const coupleId = (wdsfCoupleInput?.value || "C-001").trim() || "C-001";
  const danceStyle = wdsfDanceSelect.value || "Waltz";
  const rules = DANCE_RULES[danceStyle] || DANCE_RULES.Waltz;

  const lTiltStd = sampleStd(pickNums(rows, ["Leader_torso_tilt_deg", "leader_spine_lean_deg"]));
  const fTiltStd = sampleStd(pickNums(rows, ["Follower_torso_tilt_deg", "follower_spine_lean_deg"]));
  const lElbowStd = pairAvg(
    sampleStd(pickNums(rows, ["Leader_left_elbow_deg", "leader_left_elbow_deg", "leader_avg_elbow_deg"])),
    sampleStd(pickNums(rows, ["Leader_right_elbow_deg", "leader_right_elbow_deg", "leader_avg_elbow_deg"]))
  );
  const fElbowStd = pairAvg(
    sampleStd(pickNums(rows, ["Follower_left_elbow_deg", "follower_left_elbow_deg", "follower_avg_elbow_deg"])),
    sampleStd(pickNums(rows, ["Follower_right_elbow_deg", "follower_right_elbow_deg", "follower_avg_elbow_deg"]))
  );

  const distVals = pickNums(rows, ["couple_center_dist_px", "couple_distance_px"]);
  const distMean = meanOf(distVals);
  const distCv = Number.isFinite(distMean) && distMean > 0 ? (sampleStd(distVals) / distMean) * 100.0 : NaN;

  const tqBalance = pairAvg(scoreFromThreshold(lTiltStd, rules.tilt), scoreFromThreshold(fTiltStd, rules.tilt));
  const tqFrame = pairAvg(scoreFromThreshold(lElbowStd, rules.elbow), scoreFromThreshold(fElbowStd, rules.elbow));
  const tqAiTotal = pairAvg(tqBalance, tqFrame);
  const psAiScore = scoreFromThreshold(distCv, rules.cv);

  document.getElementById("wdsf-score-tq-bal").textContent = fmt(tqBalance, 2);
  document.getElementById("wdsf-score-tq-frm").textContent = fmt(tqFrame, 2);
  document.getElementById("wdsf-score-tq-total").textContent = fmt(tqAiTotal, 2);
  document.getElementById("wdsf-score-ps").textContent = fmt(psAiScore, 2);
  document.getElementById("wdsf-band-subtitle").textContent =
    `커플 ${coupleId} · 종목 ${danceStyle} 기준 | AI 참고 점수 — TQ ${fmt(tqAiTotal, 2)}점 · PS ${fmt(psAiScore, 2)}점`;

  lastWdsfRows = [
    {
      Couple_ID: coupleId,
      Dance: danceStyle,
      WDSF_Criterion: "1. Technical Quality (TQ)",
      Sub_Item: "Balance & Posture (축 안정성)",
      AI_Metric: `L:${fmt(lTiltStd, 1, "°")} / F:${fmt(fTiltStd, 1, "°")}`,
      AI_Ref_Score: Number.isFinite(tqBalance) ? String(tqBalance) : "",
      Notes: "회전 중 코어·하체 지지 확인",
    },
    {
      Couple_ID: coupleId,
      Dance: danceStyle,
      WDSF_Criterion: "1. Technical Quality (TQ)",
      Sub_Item: "Frame & Hold (팔꿈치 유지)",
      AI_Metric: `L:${fmt(lElbowStd, 1, "°")} / F:${fmt(fElbowStd, 1, "°")}`,
      AI_Ref_Score: Number.isFinite(tqFrame) ? String(tqFrame) : "",
      Notes: `TQ AI 종합 참고: ${fmt(tqAiTotal, 2)}점`,
    },
    {
      Couple_ID: coupleId,
      Dance: danceStyle,
      WDSF_Criterion: "2. Movement to Music (MM)",
      Sub_Item: "Timing & Musicality (박자·음악성)",
      AI_Metric: "수동 심사",
      AI_Ref_Score: "",
      Notes: "오디오 재생과 함께 템포·강약 평가",
    },
    {
      Couple_ID: coupleId,
      Dance: danceStyle,
      WDSF_Criterion: "3. Partnering Skill (PS)",
      Sub_Item: "Connection & Distance (연결감)",
      AI_Metric: `중심거리 CV ${fmt(distCv, 1, "%")}`,
      AI_Ref_Score: Number.isFinite(psAiScore) ? String(psAiScore) : "",
      Notes: "클로즈 홀드 간격 유지·리드/팔로우",
    },
    {
      Couple_ID: coupleId,
      Dance: danceStyle,
      WDSF_Criterion: "4. Choreography & Presentation (CP)",
      Sub_Item: "Floorcraft & Expression (안무·표현)",
      AI_Metric: "수동 심사",
      AI_Ref_Score: "",
      Notes: "공간 활용, 시선, 종목 캐릭터 표현",
    },
  ];

  const tbody = document.getElementById("wdsf-sheet-tbody");
  tbody.innerHTML = lastWdsfRows
    .map(
      (r, idx) => `
      <tr>
        <td><strong>${r.WDSF_Criterion}</strong></td>
        <td>${r.Sub_Item}</td>
        <td class="num">${r.AI_Metric}</td>
        <td class="num">${r.AI_Ref_Score || "—"}</td>
        <td>
          <input
            type="number"
            min="0"
            max="10"
            step="0.25"
            placeholder="0~10"
            value="${judgeFinalScores[idx]}"
            data-judge-idx="${idx}"
            class="field-input"
            style="width:76px; padding:4px 8px;"
            aria-label="${r.Sub_Item} 심판 최종 점수"
          />
        </td>
        <td>${r.Notes}</td>
      </tr>`
    )
    .join("");

  tbody.querySelectorAll("input[data-judge-idx]").forEach((inp) => {
    inp.addEventListener("input", () => {
      const i = Number(inp.dataset.judgeIdx);
      judgeFinalScores[i] = inp.value;
      updateJudgeSummary();
    });
  });
  updateJudgeSummary();
}

wdsfDanceSelect?.addEventListener("change", () => renderWdsfJudgingPanel(demoRows));
wdsfCoupleInput?.addEventListener("input", () => renderWdsfJudgingPanel(demoRows));

document.getElementById("btn-wdsf-download")?.addEventListener("click", () => {
  if (!lastWdsfRows.length) return;
  const header = "Couple_ID,Dance,WDSF_Criterion,Sub_Item,AI_Metric,AI_Ref_Score(10),Judge_Final_Score(10),Notes";
  const esc = (s) => `"${String(s ?? "").replace(/"/g, '""')}"`;
  const lines = [header].concat(
    lastWdsfRows.map((r, idx) =>
      [
        r.Couple_ID,
        r.Dance,
        r.WDSF_Criterion,
        r.Sub_Item,
        r.AI_Metric,
        r.AI_Ref_Score,
        judgeFinalScores[idx] || "",
        r.Notes,
      ]
        .map(esc)
        .join(",")
    )
  );
  const blob = new Blob(["\uFEFF" + lines.join("\n")], { type: "text/csv;charset=utf-8;" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `7_wdsf_judging_sheet_${lastWdsfRows[0].Couple_ID}_${lastWdsfRows[0].Dance}.csv`;
  a.click();
});

window.addEventListener("resize", () => {
  redrawDemoCharts();
  redrawLiveCharts();
  redrawCsvCharts();
});

// Initialize Demo Tab
loadDemoData();
