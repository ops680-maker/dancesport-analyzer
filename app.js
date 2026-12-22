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
    return [
      {
        title: "데이터 대기 중",
        body: "분석 데이터가 비어 있습니다. 영상 분석을 실행하거나 유효한 3_biomechanics.csv 파일을 업로드하면 생체역학 지표 기반 상세 코칭 피드백이 자동 생성됩니다.",
        drill: "추천 절차: 상단 탭에서 샘플 영상 분석을 실행하거나 로컬 파이프라인 산출물을 업로드해 보세요.",
      },
    ];
  }

  const stabVals = validNums(rows, "frame_stability_score");
  const stab = meanOf(stabVals);
  const stabMin = stabVals.length ? Math.min(...stabVals) : NaN;
  const stabStd = sampleStd(stabVals);

  const lTilt = meanOf(validNums(rows, "leader_shoulder_tilt_deg", true));
  const fTilt = meanOf(validNums(rows, "follower_shoulder_tilt_deg", true));
  const lSpine = meanOf(validNums(rows, "leader_spine_lean_deg"));
  const fSpine = meanOf(validNums(rows, "follower_spine_lean_deg"));
  const lSpineStd = sampleStd(validNums(rows, "leader_spine_lean_deg"));
  const fSpineStd = sampleStd(validNums(rows, "follower_spine_lean_deg"));

  const lKnee = meanOf(validNums(rows, "leader_avg_knee_deg"));
  const fKnee = meanOf(validNums(rows, "follower_avg_knee_deg"));
  const lElbow = meanOf(validNums(rows, "leader_avg_elbow_deg"));
  const fElbow = meanOf(validNums(rows, "follower_avg_elbow_deg"));
  const lOpen = meanOf(validNums(rows, "leader_frame_open_ratio"));
  const fOpen = meanOf(validNums(rows, "follower_frame_open_ratio"));

  const lRiseAmp = rangeOf(validNums(rows, "leader_rise_fall_pct"));
  const fRiseAmp = rangeOf(validNums(rows, "follower_rise_fall_pct"));
  const syncDiff = meanOf(validNums(rows, "rise_sync_diff_pct"));
  const distVals = pickNums(rows, ["couple_center_dist_px", "couple_distance_px"]);
  const distMean = meanOf(distVals);
  const distCv = Number.isFinite(distMean) && distMean > 0 ? (sampleStd(distVals) / distMean) * 100.0 : NaN;
  const lSpeed = meanOf(validNums(rows, "leader_com_speed_px_s"));
  const fSpeed = meanOf(validNums(rows, "follower_com_speed_px_s"));

  const cards = [];

  // 1. 종합 프레임 안정성 & 밸런스
  if (Number.isFinite(stab)) {
    if (stab >= 80) {
      cards.push({
        title: "종합 프레임 안정성 및 코어 밸런스",
        body: `전체 ${rows.length}프레임 기준 종합 프레임 안정성이 평균 ${stab.toFixed(1)}점(최저 ${fmt(stabMin, 1)}점, 편차 ±${fmt(stabStd, 1)})으로 매우 우수합니다. 체중 이동과 방향 전환 구간에서도 상체 중심축이 흔들리지 않아 심판 시선에서 안정적인 탑라인 인상을 제공합니다.`,
        drill: "추천 드릴: 현재 코어 지지력을 유지한 상태에서 보폭과 회전 가속도를 10~15% 확장하며 후반부 피로 구간 안정성을 점검하세요.",
      });
    } else if (stab >= 60) {
      cards.push({
        title: "종합 프레임 안정성 및 전환 구간 제어",
        body: `전체 ${rows.length}프레임 기준 평균 안정성은 ${stab.toFixed(1)}점(최저 ${fmt(stabMin, 1)}점, 편차 ±${fmt(stabStd, 1)})으로 기본 홀드는 양호하지만, 회전·전환 순간에 미세한 상체 흔들림이 나타납니다. 이는 스텝 착지 직전 골반보다 상체가 먼저 기울어지거나 어깨 라인이 긴장될 때 주로 발생합니다.`,
        drill: "추천 드릴: 분당 28마디 느린 템포로 1스텝마다 2초 정지하며 골반 위 흉곽 수직 정렬을 확인하는 슬로우 밸런스 워크(8마디 × 3세트)를 권장합니다.",
      });
    } else {
      cards.push({
        title: "종합 프레임 안정성 집중 교정",
        body: `평균 프레임 안정성이 ${stab.toFixed(1)}점(최저 ${fmt(stabMin, 1)}점)으로 스웨이 제어와 상체 축 고정이 최우선 개선 과제입니다. 발목·무릎의 추진력과 상체 홀드가 분리되지 못하면 회전 시 원심력에 의해 프레임이 쉽게 무너질 수 있습니다.`,
        drill: "추천 드릴: 커플 홀드 전 솔로 스탠딩 포이즈(10초 정지 × 5회)로 복횡근 브레이싱을 고정한 뒤, 클로즈드 체인지 기본 스텝부터 천천히 연결하세요.",
      });
    }
  }

  // 2. 어깨 수평 및 상체 홀드 (Leader / Follower 개별 진단)
  if (Number.isFinite(lTilt) || Number.isFinite(fTilt)) {
    const levelGood = (!Number.isFinite(lTilt) || lTilt <= 6) && (!Number.isFinite(fTilt) || fTilt <= 8);
    cards.push({
      title: "어깨 수평 라인 및 상체 홀드 (Leader · Follower)",
      body: levelGood
        ? `어깨 기울기 절대 평균이 리더 ${fmt(lTilt, 1, "°")}, 팔로워 ${fmt(fTilt, 1, "°")}로 양측 모두 이상적인 수평 탑라인을 형성했습니다. 회전 시에도 어깨가 들리지 않아 우아하고 넓어 보이는 프로포션을 유지하고 있습니다.`
        : `평균 어깨 기울기가 리더 ${fmt(lTilt, 1, "°")}, 팔로워 ${fmt(fTilt, 1, "°")}로 측정되어 수평 프레임 보정이 필요합니다. 리더가 팔 힘으로 리드하려 하면 승모근이 수축하며 어깨가 들리기 쉽고, 팔로워는 상체 쉐이프를 과도하게 꺾을 때 좌우 어깨 편차가 커집니다.`,
      drill: "추천 드릴: 리더는 견갑골을 아래·바깥쪽으로 내린 채 양 팔꿈치를 지면과 수평하게 유지하고, 팔로워는 어깨를 꺾는 대신 흉추 신전(가슴을 위로 열기)과 목선 연장으로 쉐이프를 만드세요.",
    });
  }

  // 3. 척추 수직 정렬 (Poise)
  if (Number.isFinite(lSpine) || Number.isFinite(fSpine)) {
    const poiseGood = (!Number.isFinite(lSpine) || lSpine <= 8) && (!Number.isFinite(fSpine) || fSpine <= 10);
    cards.push({
      title: "상체 축 정렬(Poise) 및 척추 수직도",
      body: poiseGood
        ? `상체 축 기울기가 리더 ${fmt(lSpine, 1, "°")}(변동 ±${fmt(lSpineStd, 1, "°")}), 팔로워 ${fmt(fSpine, 1, "°")}(변동 ±${fmt(fSpineStd, 1, "°")})로 골반-흉곽-머리가 일직선상에 매우 안정적으로 정렬되어 있습니다. 중심축 변동이 적어 피봇과 스핀 동작에서 높은 제어력을 발휘할 수 있는 구조입니다.`
        : `상체 축 기울기가 리더 ${fmt(lSpine, 1, "°")}(±${fmt(lSpineStd, 1, "°")}), 팔로워 ${fmt(fSpine, 1, "°")}(±${fmt(fSpineStd, 1, "°")})로 전후 또는 좌우 쏠림이 감지됩니다. 상체가 중심보다 앞서 기울어지면 파트너의 공간을 침범해 커넥션이 무거워질 수 있습니다.`,
      drill: "추천 드릴: 벽면에 뒤통수·견갑골·천골을 가볍게 대는 1분 포이즈 정렬 후, 전진 스텝 시 가슴이 아닌 골반·하복부가 먼저 이동하는 힙 리드(Hip Lead) 감각을 반복 연습하세요.",
    });
  }

  // 4. Rise & Fall 리듬 및 무릎 드라이브
  if (Number.isFinite(lRiseAmp) && Number.isFinite(lKnee)) {
    cards.push({
      title: "Rise & Fall 수직 리듬 및 하체 무릎 드라이브",
      body: lRiseAmp < 2.0
        ? `Rise & Fall 수직 진폭이 ${lRiseAmp.toFixed(2)}%로 다소 평탄하며, 평균 무릎 각도는 리더 ${lKnee.toFixed(1)}°·팔로워 ${fmt(fKnee, 1, "°")}입니다. 로어링(Lowering) 구간의 하체 압축이 얕으면 스윙 추진력과 스탠다드 종목 특유의 파동감이 충분히 드러나지 않습니다.`
        : `Rise & Fall 진폭이 리더 ${lRiseAmp.toFixed(2)}%·팔로워 ${fmt(fRiseAmp, 2, "%")}, 평균 무릎 각도가 리더 ${lKnee.toFixed(1)}°·팔로워 ${fmt(fKnee, 1, "°")}로 자연스러운 수직 파동이 형성되었습니다. 상승 정점에서 무릎을 급격히 잠그지 않고 탄성을 유지하면 하강 전환이 훨씬 부드러워집니다.`,
      drill: "추천 드릴: 1박 준비에서 무릎·발목을 10~15° 더 깊게 압축한 뒤 2박 바디 라이즈 → 3박 풋 라이즈 → 3박 끝 지연 하강(Delayed Lowering) 순서로 카운트를 분해 연습하세요.",
    });
  }

  // 5. 팔꿈치 홀드 및 프레임 확장성
  if (Number.isFinite(lElbow) && Number.isFinite(lOpen)) {
    cards.push({
      title: "팔꿈치 홀드 각도 및 프레임 확장성(Frame Openness)",
      body: `평균 팔꿈치 각도는 리더 ${lElbow.toFixed(1)}°·팔로워 ${fmt(fElbow, 1, "°")}, 어깨 대비 팔 펼침(프레임 확장 비율)은 리더 ${lOpen.toFixed(2)}x·팔로워 ${fmt(fOpen, 2, "x")}입니다. 플로어에서 존재감 있는 실루엣을 만들려면 팔을 억지로 뻗기보다 등 근육(광배근·전거근)으로 팔꿈치 무게를 떠받쳐 일정한 아치형 텐션을 유지하는 것이 핵심입니다.`,
      drill: "추천 드릴: 밴드나 가벼운 타월을 양손에 쥐고 팔꿈치가 몸통 선보다 뒤로 빠지지 않도록 고정한 채 좌우 로테이션을 20회 실시해 프레임 탄성을 강화하세요.",
    });
  }

  // 6. 커플 커넥션, 호흡 동기화 및 주간 훈련 처방
  if (Number.isFinite(syncDiff)) {
    const syncGood = syncDiff <= 2.5 && (!Number.isFinite(distCv) || distCv <= 12.0);
    cards.push({
      title: "커플 호흡 동기화 · 커넥션 및 실전 훈련 처방",
      body: syncGood
        ? `커플 Rise & Fall 동기화 오차 ${syncDiff.toFixed(2)}%, 중심 거리 변동률(CV) ${fmt(distCv, 1, "%")}, 평균 이동 속도(리더 ${fmt(lSpeed, 1)} / 팔로워 ${fmt(fSpeed, 1)} px/s)로 두 선수의 리듬 일치도와 콘택트 안정성이 매우 뛰어납니다. 현재의 호흡을 유지하면서 다이내믹한 완급 조절을 더하면 WDSF 심사에서 높은 PS·MM 점수를 기대할 수 있습니다.`
        : `커플 Rise 동기화 오차 ${syncDiff.toFixed(2)}%, 중심 거리 변동률(CV) ${fmt(distCv, 1, "%")}(속도 L:${fmt(lSpeed, 1)} / F:${fmt(fSpeed, 1)} px/s)로 이동 전환 구간에서 파트너 간 간격 변화가 발생합니다. 리드 신호 전달과 팔로워의 반응 타이밍이 미세하게 어긋날 때 거리 CV가 증가합니다.`,
      drill: "추천 드릴: 음악 없이 메트로놈('1-2-3-and')에 맞춰 눈을 감거나 시선을 고정한 채 우측 바디 콘택트 압력을 일정하게 유지하는 8마디 동기화 드릴 후, 1분 30초 실전 루틴을 재촬영해 비교하세요.",
    });
  }

  return cards.length
    ? cards
    : [
        {
          title: "검출 데이터 부족",
          body: "충분한 키포인트가 검출되지 않아 상세 코칭 리포트를 생성할 수 없습니다. 전신이 모두 보이는 영상으로 다시 시도해 주세요.",
          drill: "추천 점검: 카메라 거리, 밝은 조명, 의상-배경 대비를 확인하세요.",
        },
      ];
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
    .map((item, i) => {
      if (typeof item === "string") {
        return `<li class="feedback-item"><span class="feedback-idx">0${i + 1}</span>${item}</li>`;
      }
      return `
        <li class="feedback-item">
          <div class="feedback-head">
            <span class="feedback-idx">0${i + 1}</span>
            <strong class="feedback-title">${item.title}</strong>
          </div>
          <p class="feedback-body">${item.body}</p>
          ${item.drill ? `<p class="feedback-drill">${item.drill}</p>` : ""}
        </li>`;
    })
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
