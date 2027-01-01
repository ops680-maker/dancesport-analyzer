/**
 * Dancesport Biomechanics Analyzer — Interactive Web App
 * Supports:
 *   1. Preloaded 6-stage Python pipeline demo with video-synced telemetry charts
 *   2. In-browser real-time AI Pose Analysis using MediaPipe Tasks Vision (WebGL/WASM)
 *   3. Local 3_biomechanics.csv drag-and-drop report viewer
 */

import { DancerTracker, samplePointColor, sampleTorsoColor, swapRoles, toIsotropic } from "./pose-math.js?v=20270101f";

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

function evaluateTorsoTilt(vals, roleLabel) {
  if (!vals.length) return [];
  const meanV = meanOf(vals);
  const stdV = vals.length > 1 ? sampleStd(vals) : 0;
  const minV = Math.min(...vals);
  const maxV = Math.max(...vals);
  const absMax = Math.max(Math.abs(minV), Math.abs(maxV));
  const sign = (v) => `${v >= 0 ? "+" : ""}${v.toFixed(1)}°`;
  const cards = [];

  if (stdV < 3.5) {
    cards.push({
      title: `${roleLabel} 축 안정성 우수`,
      body: `상체 기울기 변동 폭(표준편차 ${stdV.toFixed(1)}°, 범위 ${sign(minV)}~${sign(maxV)})이 매우 안정적입니다. 회전과 이동 중에도 척추 중립(Vertical Alignment)과 코어 중심축이 흔들리지 않고 유지되고 있습니다.`,
      drill: "추천 발전 방향: 이 안정감을 기반으로 음악의 강약에 맞춰 상체를 조금 더 입체적으로 여는 표현(Shape)과 자연스러운 스웨이(Sway)를 더해 보시면 우아함이 한층 살아납니다.",
    });
  } else if (stdV < 7.0) {
    cards.push({
      title: `${roleLabel} 자연스러운 스웨이와 리듬`,
      body: `적절한 기울기 변화(${sign(minV)}~${sign(maxV)}, 표준편차 ${stdV.toFixed(1)}°)가 나타나고 있어 동작에 역동성과 흐름이 잘 느껴집니다.`,
      drill: `교정 체크: 기울기가 최대치(${absMax.toFixed(1)}°)에 도달할 때 목과 어깨만 따로 꺾이지 않고, 골반과 갈비뼈가 하나의 라인으로 길게 늘어나며(Stretch) 이동하는지 대시보드 영상에서 점검해 보세요.`,
    });
  } else {
    cards.push({
      title: `${roleLabel} 상체 흔들림 집중 교정`,
      body: `기울기 변동 폭(표준편차 ${stdV.toFixed(1)}°, 최대 ${absMax.toFixed(1)}°)이 다소 크게 측정되었습니다. 일반적으로 회전 시 하체 추진력이 부족하거나 코어(복압)가 풀릴 때 상체를 과하게 젖히며 균형을 잡는 보상 작용이 나타납니다.`,
      drill: "추천 연습: 거울 앞에서 파트너 없이 두 발을 어깨너비로 벌리고, 정수리가 천장으로 당겨지는 느낌(Axial Elongation)을 유지한 채 제자리에서 천천히 1/4턴씩 도는 '코어 축 고정 드릴'을 10회 반복해 보세요.",
    });
  }

  if (Math.abs(meanV) > 4.0) {
    const side = meanV > 0 ? "오른쪽" : "왼쪽";
    const oppSide = meanV > 0 ? "왼쪽" : "오른쪽";
    cards.push({
      title: `${roleLabel} 좌우 중심 편향 체크`,
      body: `분석 구간 전체에서 평균적으로 ${side}으로 ${Math.abs(meanV).toFixed(1)}° 기울어진 경향이 관찰됩니다. 촬영 각도의 영향일 수도 있으나, 평소 ${side} 옆구리가 수축되거나 ${side} 발에 체중이 더 오래 머무는 습관이 있을 수 있습니다.`,
      drill: `교정 팁: 홀드를 잡기 전 어드레스 단계에서 양발의 볼(Ball)에 체중이 50:50으로 균등하게 실렸는지 확인하고, ${oppSide} 옆구리를 길게 세우는 감각을 의식해 보세요.`,
    });
  }
  return cards;
}

function evaluateElbow(vals, sideLabel) {
  if (!vals.length) return [];
  const meanV = meanOf(vals);
  const stdV = vals.length > 1 ? sampleStd(vals) : 0;
  const minV = Math.min(...vals);
  const maxV = Math.max(...vals);
  const cards = [];

  if (stdV < 8.0) {
    cards.push({
      title: `${sideLabel} 프레임 고정 양호`,
      body: `각도 변동(표준편차 ${stdV.toFixed(1)}°)이 적어 회전과 전환 과정에서도 팔의 프레임이 매우 탄탄하게 유지됩니다. 손끝의 힘에 의존하지 않고 등 근육(광배근)과 견갑골을 통해 상체와 팔이 하나로 연결되어 움직이는 좋은 패턴입니다.`,
      drill: "유지 팁: 현재의 안정적인 텐션을 유지하면서 호흡이 굳거나 승모근이 올라가지 않도록 이완감을 함께 챙겨 주세요.",
    });
  } else if (stdV < 15.0) {
    cards.push({
      title: `${sideLabel} 프레임 소폭 흔들림`,
      body: `동작 전환 시 ${sideLabel} 각도가 ${minV.toFixed(1)}°~${maxV.toFixed(1)}° 범위(표준편차 ${stdV.toFixed(1)}°)로 소폭 변합니다. 회전 초입이나 마무리 구간에서 팔꿈치 높이가 살짝 내려가면서 홀드가 느슨해질 수 있습니다.`,
      drill: "교정 팁: 팔꿈치를 억지로 들어 올리기보다 겨드랑이 아래에 커다란 공을 끼운 듯한 공간을 유지하며 등 뒤로 넓게 펼쳐 주세요.",
    });
  } else {
    cards.push({
      title: `${sideLabel} 프레임 풀림 주의`,
      body: `${sideLabel}의 각도 변화(표준편차 ${stdV.toFixed(1)}°, 범위 ${minV.toFixed(1)}°~${maxV.toFixed(1)}°)가 큰 편입니다. 리드나 팔로우를 할 때 몸통(센터)보다 팔이 먼저 움직이거나, 손으로 파트너를 당기고 미는 습관이 있을 때 흔히 나타납니다.`,
      drill: "추천 연습: 밴드나 수건을 양손으로 가볍게 잡고 팔꿈치 각도를 고정한 채, 오직 가슴과 골반의 회전으로만 방향을 바꾸는 연습을 해 보시면 개선에 큰 도움이 됩니다.",
    });
  }

  if (meanV < 80.0) {
    cards.push({
      title: `${sideLabel} 과도한 굽힘`,
      body: `평균 각도(${meanV.toFixed(1)}°)가 다소 좁게 형성되어 있어 상체 라인이 답답해 보이거나 파트너와의 호흡 공간이 좁아질 수 있습니다.`,
      drill: "교정 팁: 어깨의 긴장을 풀어 아래로 내리고, 팔꿈치를 몸통 바깥쪽 및 앞쪽으로 조금 더 넓게 열어 부드러운 아치형 프레임을 만들어 보세요.",
    });
  } else if (meanV > 145.0) {
    cards.push({
      title: `${sideLabel} 과도한 펴짐`,
      body: `평균 각도(${meanV.toFixed(1)}°)가 많이 펴져 있어 팔이 직선으로 잠기거나(Lock), 리드의 미세한 신호를 흡수·전달하기 어려울 수 있습니다.`,
      drill: "교정 팁: 팔꿈치에 10~15° 정도의 여유 있는 곡선을 주어 탄력적이고 유연한 연결감을 유지하는 것이 좋습니다.",
    });
  }
  return cards;
}

function evaluateCoupleDistance(vals) {
  if (!vals.length) return [];
  const meanD = meanOf(vals);
  const stdD = vals.length > 1 ? sampleStd(vals) : 0;
  const minD = Math.min(...vals);
  const maxD = Math.max(...vals);
  const cvPct = meanD > 0 ? (stdD / meanD) * 100.0 : 0;

  if (cvPct < 12.0) {
    return [
      {
        title: "커플 연결감 및 간격 유지 우수",
        body: `두 사람 골반 중심 거리의 변동률(CV)이 ${cvPct.toFixed(1)}%로 매우 낮게 유지됩니다. 회전 중 원심력이 발생하는 구간에서도 서로의 중심을 놓치지 않고 일정한 클로즈 홀드 간격과 호흡을 안정적으로 공유하고 있다는 의미입니다.`,
        drill: "추천 발전 방향: 현재의 연결감(Connection)을 바탕으로 스텝의 보폭(Drive)과 스피드를 점진적으로 키워 나가시면 완성도가 더욱 높아집니다.",
      },
    ];
  }
  if (cvPct < 25.0) {
    return [
      {
        title: "커플 간격 조절 양호",
        body: `동작 전환에 따라 두 사람의 중심 거리가 자연스럽게 조절되고 있습니다(변동률 CV ${cvPct.toFixed(1)}%, 범위 ${minD.toFixed(1)}~${maxD.toFixed(1)}px). 빠른 회전이나 방향 전환(Pivot/Check) 직후 일시적으로 중심이 멀어졌다 다시 붙는 구간이 있는지 대시보드 영상에서 확인해 보세요.`,
        drill: "교정 팁: 회전을 시작하기 전 두 사람의 우측 골반과 갈비뼈 접촉면의 압력을 일정하게 유지하는 데 집중해 보시면 훨씬 매끄러운 연결이 만들어집니다.",
      },
    ];
  }
  return [
    {
      title: "홀드 벌어짐 및 중심 이탈 주의",
      body: `두 사람 중심 거리의 변동률(CV)이 ${cvPct.toFixed(1)}%(${minD.toFixed(1)}~${maxD.toFixed(1)}px)로 크게 측정되었습니다. 회전 시 발생하는 원심력을 서로의 코어로 버티지 못해 간격이 벌어지거나, 반대로 중심이 쏠려 과하게 밀착되는 구간이 반복될 때 나타납니다.`,
      drill: "추천 연습: '슬로우 템포 홀드 연결 드릴'로 평소보다 20% 느린 음악에 맞춰 상체 프레임과 접촉 압력이 절대 끊어지지 않도록 의식하며 베이직 스텝을 밟아 보세요.",
    },
  ];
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

  const cards = [];
  cards.push(...evaluateTorsoTilt(pickNums(rows, ["Leader_torso_tilt_deg", "leader_spine_lean_deg"]), "리더"));
  cards.push(...evaluateTorsoTilt(pickNums(rows, ["Follower_torso_tilt_deg", "follower_spine_lean_deg"]), "팔로워"));
  cards.push(...evaluateElbow(pickNums(rows, ["leader_avg_elbow_deg", "Leader_left_elbow_deg"]), "리더 팔꿈치"));
  cards.push(...evaluateElbow(pickNums(rows, ["follower_avg_elbow_deg", "Follower_left_elbow_deg"]), "팔로워 팔꿈치"));
  cards.push(...evaluateCoupleDistance(pickNums(rows, ["couple_center_dist_px", "couple_distance_px"])));

  const lRiseAmp = rangeOf(validNums(rows, "leader_rise_fall_pct"));
  const lKnee = meanOf(validNums(rows, "leader_avg_knee_deg"));
  const fKnee = meanOf(validNums(rows, "follower_avg_knee_deg"));
  const syncDiff = meanOf(validNums(rows, "rise_sync_diff_pct"));
  if (Number.isFinite(lRiseAmp) && Number.isFinite(lKnee)) {
    cards.push({
      title: "Rise & Fall 수직 리듬 및 하체 무릎 드라이브",
      body: `수직 리듬 진폭 ${lRiseAmp.toFixed(2)}%, 평균 무릎 각도 리더 ${lKnee.toFixed(1)}°·팔로워 ${fmt(fKnee, 1, "°")}, 커플 Rise 동기화 오차 ${fmt(syncDiff, 2, "%")}로 측정되었습니다. 상승 정점(3박)에서 무릎을 과도하게 잠그지 않고 부드러운 탄성을 유지하는 것이 핵심입니다.`,
      drill: "추천 연습: 1박 로어링(Lowering) 압축 → 2박 바디 라이즈 → 3박 풋 라이즈 → 3박 끝 지연 하강(Delayed Lowering) 순서로 카운트를 분해 연습하세요.",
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

function _metricBadgeHtml(label, tone) {
  return `<span class="consult-rating ${tone}">${label}</span>`;
}

function renderSummaryTable(tbodyEl, rows) {
  const lRiseAmp = rangeOf(validNums(rows, "leader_rise_fall_pct"));
  const fRiseAmp = rangeOf(validNums(rows, "follower_rise_fall_pct"));
  const lShTilt = meanOf(validNums(rows, "leader_shoulder_tilt_deg", true));
  const fShTilt = meanOf(validNums(rows, "follower_shoulder_tilt_deg", true));

  const lSpineVals = validNums(rows, "leader_spine_lean_deg");
  const fSpineVals = validNums(rows, "follower_spine_lean_deg");
  const lSpineMean = meanOf(lSpineVals);
  const fSpineMean = meanOf(fSpineVals);
  const lSpineSd = lSpineVals.length > 1 ? sampleStd(lSpineVals) : NaN;
  const fSpineSd = fSpineVals.length > 1 ? sampleStd(fSpineVals) : NaN;

  const lKnee = meanOf(validNums(rows, "leader_avg_knee_deg"));
  const fKnee = meanOf(validNums(rows, "follower_avg_knee_deg"));
  const lElbow = meanOf(validNums(rows, "leader_avg_elbow_deg"));
  const fElbow = meanOf(validNums(rows, "follower_avg_elbow_deg"));
  const lOpen = meanOf(validNums(rows, "leader_frame_open_ratio"));
  const fOpen = meanOf(validNums(rows, "follower_frame_open_ratio"));
  const lSpeed = meanOf(validNums(rows, "leader_com_speed_px_s"));
  const fSpeed = meanOf(validNums(rows, "follower_com_speed_px_s"));

  const distVals = pickNums(rows, ["couple_distance_px", "couple_center_dist_px"]);
  const distMean = meanOf(distVals);
  const distCv = distVals.length > 1 && distMean > 0 ? (sampleStd(distVals) / distMean) * 100 : NaN;
  const syncMean = meanOf(validNums(rows, "rise_sync_diff_pct"));

  const riseMax = Math.max(lRiseAmp || 0, fRiseAmp || 0);
  const riseJudge = !Number.isFinite(lRiseAmp)
    ? "--"
    : riseMax >= 4.0
    ? `${_metricBadgeHtml("우수", "excellent")} 진폭 ≥ 4%`
    : riseMax >= 2.0
    ? `${_metricBadgeHtml("양호", "good")} 진폭 2~4%`
    : `${_metricBadgeHtml("주의", "caution")} 진폭 부족`;

  const maxSpine = Math.max(Math.abs(lSpineMean || 0), Math.abs(fSpineMean || 0));
  const spineJudge = !Number.isFinite(lSpineMean)
    ? "--"
    : maxSpine <= 6.0
    ? `${_metricBadgeHtml("우수", "excellent")} ≤ 6° 안정`
    : maxSpine <= 10.0
    ? `${_metricBadgeHtml("양호", "good")} ≤ 10°`
    : `${_metricBadgeHtml("주의", "caution")} 축 보정 권장`;

  const kneeJudge = !Number.isFinite(lKnee)
    ? "--"
    : lKnee >= 135 && lKnee <= 165
    ? `${_metricBadgeHtml("우수", "excellent")} 135°~165°`
    : lKnee > 165
    ? `${_metricBadgeHtml("주의", "caution")} 로어링 부족`
    : `${_metricBadgeHtml("양호", "good")} 깊은 굴곡`;

  const elbowJudge = !Number.isFinite(lElbow)
    ? "--"
    : lElbow >= 100 && lElbow <= 145
    ? `${_metricBadgeHtml("우수", "excellent")} 100°~145°`
    : `${_metricBadgeHtml("주의", "caution")} 100°~145° 권장`;

  const distJudge = !Number.isFinite(distCv)
    ? "--"
    : distCv < 12
    ? `${_metricBadgeHtml("우수", "excellent")} CV ${distCv.toFixed(1)}%`
    : distCv < 25
    ? `${_metricBadgeHtml("양호", "good")} CV ${distCv.toFixed(1)}%`
    : `${_metricBadgeHtml("개선", "focus")} CV ${distCv.toFixed(1)}%`;

  const syncJudge = !Number.isFinite(syncMean)
    ? "--"
    : syncMean <= 1.0
    ? `${_metricBadgeHtml("우수", "excellent")} ≤ 1.0%`
    : syncMean <= 2.5
    ? `${_metricBadgeHtml("양호", "good")} ≤ 2.5%`
    : `${_metricBadgeHtml("주의", "caution")} 리듬 편차`;

  const fmtMeanSd = (m, sd, unit) =>
    Number.isFinite(m)
      ? `${m.toFixed(1)}${unit}${Number.isFinite(sd) ? ` (±${sd.toFixed(1)})` : ""}`
      : "--";

  const metrics = [
    ["Rise & Fall 진폭 (%)", fmt(lRiseAmp, 2, "%"), fmt(fRiseAmp, 2, "%"), riseJudge],
    ["상체 축 기울기 (평균±SD)", fmtMeanSd(lSpineMean, lSpineSd, "°"), fmtMeanSd(fSpineMean, fSpineSd, "°"), spineJudge],
    ["어깨 기울기 (2D |°|)", fmt(lShTilt, 1, "°"), fmt(fShTilt, 1, "°"), `<span class="kpi-note">카메라 각도 영향</span>`],
    ["무릎 굴곡 평균 (°)", fmt(lKnee, 1, "°"), fmt(fKnee, 1, "°"), kneeJudge],
    ["팔꿈치 홀드 각도 (°)", fmt(lElbow, 1, "°"), fmt(fElbow, 1, "°"), elbowJudge],
    ["프레임 확장 비율", fmt(lOpen, 2, "x"), fmt(fOpen, 2, "x"), `<span class="kpi-note">어깨폭 대비 팔폭</span>`],
    ["평균 이동 속도 (px/s)", fmt(lSpeed, 1, ""), fmt(fSpeed, 1, ""), `<span class="kpi-note">Δ ${Number.isFinite(lSpeed) && Number.isFinite(fSpeed) ? Math.abs(lSpeed - fSpeed).toFixed(1) : "--"} px/s</span>`],
    ["커플 중심거리 · 동기화", Number.isFinite(distMean) ? `${distMean.toFixed(0)} px` : "--", fmt(syncMean, 2, "% 오차"), `${distJudge} · ${syncJudge}`],
  ];
  tbodyEl.innerHTML = metrics
    .map(
      ([label, lVal, fVal, judge]) =>
        `<tr><td>${label}</td><td class="num">${lVal}</td><td class="num">${fVal}</td><td>${judge}</td></tr>`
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
function drawTelemetryChart(canvas, seriesList, currentIdx, yMin, yMax, options = {}) {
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

  // Optional biomechanical ideal target band shading
  if (Array.isArray(options.targetBand) && options.targetBand.length === 2) {
    const [bLow, bHigh] = options.targetBand;
    const clampedHigh = Math.max(yMin, Math.min(yMax, bHigh));
    const clampedLow = Math.max(yMin, Math.min(yMax, bLow));
    if (clampedHigh > clampedLow) {
      const yTop = padT + plotH - ((clampedHigh - yMin) / ySpan) * plotH;
      const yBot = padT + plotH - ((clampedLow - yMin) / ySpan) * plotH;
      ctx.fillStyle = "rgba(21, 111, 69, 0.08)";
      ctx.fillRect(padL, yTop, plotW, Math.max(1, yBot - yTop));
    }
  }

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

  // Optional zero reference line
  if (options.zeroLine && yMin < 0 && yMax > 0) {
    const zy = padT + plotH - ((0 - yMin) / ySpan) * plotH;
    ctx.beginPath();
    ctx.setLineDash([3, 3]);
    ctx.strokeStyle = "rgba(24, 24, 27, 0.25)";
    ctx.moveTo(padL, zy);
    ctx.lineTo(padL + plotW, zy);
    ctx.stroke();
    ctx.setLineDash([]);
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
// Role-Based Auth & Sub-Admin Phone Approval System
//   - Guest (비로그인): Tab 1 (샘플 분석 대시보드) 전용
//   - Master Admin (정관리자): 전체 탭 + Tab 4 (정관리자 관리: 부관리자 전화번호 승인/차단/삭제)
//   - Sub-Admin (부관리자): 정관리자가 전화번호를 승인(approved)한 경우에만 로그인 및 본 프로그램 이용 가능
// ============================================================================
const AUTH_STORE_KEY = "dancesport_auth_store_v1";
const AUTH_SESSION_KEY = "dancesport_auth_session_v1";

function escapeHtmlAuth(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function normalizePhone(raw) {
  return String(raw ?? "").replace(/\D/g, "");
}

function formatPhone(raw) {
  const d = normalizePhone(raw);
  if (d.length === 11) return `${d.slice(0, 3)}-${d.slice(3, 7)}-${d.slice(7)}`;
  if (d.length === 10) {
    if (d.startsWith("02")) return `${d.slice(0, 2)}-${d.slice(2, 6)}-${d.slice(6)}`;
    return `${d.slice(0, 3)}-${d.slice(3, 6)}-${d.slice(6)}`;
  }
  return String(raw ?? "").trim();
}

function getDefaultAuthStore() {
  return {
    master: {
      id: "admin",
      name: "정관리자",
      phone: "",
      pinHash: null, // null = no master PIN has been set on this browser yet
    },
    subAdmins: [],
  };
}

// PINs are stored as salted PBKDF2 hashes. This only keeps them from being readable
// in this browser's storage; it is not access control, which needs a server.
const PIN_ITERATIONS = 210000;
const LEGACY_DEFAULT_PIN = "1234"; // published by earlier versions, never accepted

const toHex = (bytes) => Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");

async function derivePin(pin, saltHex) {
  const salt = Uint8Array.from(saltHex.match(/../g), (h) => parseInt(h, 16));
  const key = await crypto.subtle.importKey("raw", new TextEncoder().encode(pin), "PBKDF2", false, ["deriveBits"]);
  const bits = await crypto.subtle.deriveBits(
    { name: "PBKDF2", hash: "SHA-256", salt, iterations: PIN_ITERATIONS },
    key,
    256
  );
  return toHex(new Uint8Array(bits));
}

async function hashPin(pin) {
  const salt = toHex(crypto.getRandomValues(new Uint8Array(16)));
  return { salt, hash: await derivePin(pin, salt) };
}

async function verifyPin(account, pin) {
  if (account?.pinHash) return (await derivePin(pin, account.pinHash.salt)) === account.pinHash.hash;
  return Boolean(account?.pin) && String(account.pin) === pin;
}

function isMasterConfigured(store) {
  return Boolean(store.master.pinHash || store.master.pin);
}

// Replaces readable PINs saved by earlier versions (or old backups) with hashes.
async function hashStoredPins(store) {
  for (const account of [store.master, ...store.subAdmins]) {
    if (!account.pin) continue;
    account.pinHash = await hashPin(String(account.pin));
    delete account.pin;
  }
  return store;
}

async function migrateAuthStore() {
  const store = loadAuthStore();
  if (![store.master, ...store.subAdmins].some((a) => a.pin)) return;
  saveAuthStore(await hashStoredPins(store));
}

function loadAuthStore() {
  try {
    const raw = localStorage.getItem(AUTH_STORE_KEY);
    if (!raw) {
      const def = getDefaultAuthStore();
      localStorage.setItem(AUTH_STORE_KEY, JSON.stringify(def));
      return def;
    }
    const parsed = JSON.parse(raw);
    const def = getDefaultAuthStore();
    const legacyPin = String(parsed?.master?.pin ?? "");
    return {
      master: {
        id: parsed?.master?.id || def.master.id,
        name: parsed?.master?.name || def.master.name,
        phone: normalizePhone(parsed?.master?.phone || def.master.phone) || def.master.phone,
        pinHash: parsed?.master?.pinHash || null,
        ...(legacyPin && legacyPin !== LEGACY_DEFAULT_PIN ? { pin: legacyPin } : {}),
      },
      subAdmins: Array.isArray(parsed?.subAdmins) ? parsed.subAdmins : [],
    };
  } catch {
    return getDefaultAuthStore();
  }
}

function saveAuthStore(store) {
  localStorage.setItem(AUTH_STORE_KEY, JSON.stringify(store));
}

function loadSession() {
  try {
    const raw = localStorage.getItem(AUTH_SESSION_KEY);
    if (!raw) return null;
    const sess = JSON.parse(raw);
    if (!sess || !sess.role) return null;
    // Re-verify sub-admin approval status in case master revoked/deleted it
    if (sess.role === "sub") {
      const store = loadAuthStore();
      const found = store.subAdmins.find(
        (u) => normalizePhone(u.phone) === normalizePhone(sess.phone) && u.status === "approved"
      );
      if (!found) {
        localStorage.removeItem(AUTH_SESSION_KEY);
        return null;
      }
      return { role: "sub", name: found.name, phone: found.phone };
    }
    if (sess.role === "master") {
      const store = loadAuthStore();
      if (!isMasterConfigured(store)) return null;
      return { role: "master", name: store.master.name, phone: store.master.phone };
    }
    return null;
  } catch {
    return null;
  }
}

function saveSession(sess) {
  if (!sess) {
    localStorage.removeItem(AUTH_SESSION_KEY);
  } else {
    localStorage.setItem(AUTH_SESSION_KEY, JSON.stringify(sess));
  }
}

let currentSession = loadSession();
let pendingTargetTab = null;
let pendingDeepLinkCallback = null;

function isAuthorized() {
  currentSession = loadSession();
  return Boolean(currentSession && (currentSession.role === "master" || currentSession.role === "sub"));
}

function isMaster() {
  currentSession = loadSession();
  return Boolean(currentSession && currentSession.role === "master");
}

function showInlineMsg(el, text, type = "error") {
  if (!el) return;
  if (!text) {
    el.textContent = "";
    el.className = "auth-msg hidden";
    return;
  }
  el.textContent = text;
  el.className = `auth-msg ${type}`;
}

// ============================================================================
// Tab Switching (Auth-Gated)
// ============================================================================
const tabButtons = document.querySelectorAll(".nav-tab");
const tabPanels = {
  demo: document.getElementById("panel-demo"),
  live: document.getElementById("panel-live"),
  csv: document.getElementById("panel-csv"),
  admin: document.getElementById("panel-admin"),
};
const mainHero = document.getElementById("main-hero");
const mainWorkspace = document.getElementById("main-workspace");
const btnBrandHome = document.getElementById("btn-brand-home");

function showHomeScreen() {
  mainHero?.classList.remove("hidden");
  mainWorkspace?.classList.add("hidden");
  btnBrandHome?.classList.add("is-home");
  tabButtons.forEach((b) => {
    b.classList.remove("active");
    b.setAttribute("aria-selected", "false");
  });
  Object.values(tabPanels).forEach((el) => el?.classList.remove("active"));
  window.scrollTo({ top: 0, behavior: "smooth" });
}

function activateTab(target) {
  if (target === "home") {
    showHomeScreen();
    return;
  }
  if (!tabPanels[target]) return;
  if (target === "admin" && !isMaster()) {
    openAuthModal("master", "정관리자 계정으로 로그인해야 전체 관리 화면에 접근할 수 있습니다.");
    return;
  }
  if ((target === "live" || target === "csv") && !isAuthorized()) {
    pendingTargetTab = target;
    openAuthModal(
      "sub",
      "브라우저 분석 AI 코칭 요약 및 내 영상 전문 심판위원 동작 해설·나레이션은 정관리자 또는 전화번호 승인된 부관리자 로그인 후 이용할 수 있습니다."
    );
    return;
  }

  mainHero?.classList.add("hidden");
  mainWorkspace?.classList.remove("hidden");
  btnBrandHome?.classList.remove("is-home");

  tabButtons.forEach((b) => {
    const active = b.dataset.tab === target;
    b.classList.toggle("active", active);
    b.setAttribute("aria-selected", String(active));
  });
  Object.entries(tabPanels).forEach(([key, el]) => {
    if (el) el.classList.toggle("active", key === target);
  });

  window.scrollTo({ top: 0, behavior: "instant" });
  if (target === "demo" && typeof redrawDemoCharts === "function") redrawDemoCharts();
  if (target === "live" && typeof redrawLiveCharts === "function") redrawLiveCharts();
  if (target === "csv" && typeof redrawCsvCharts === "function") redrawCsvCharts();
  if (target === "admin") renderAdminPanel();
}

tabButtons.forEach((btn) => {
  btn.addEventListener("click", () => {
    activateTab(btn.dataset.tab);
  });
});

btnBrandHome?.addEventListener("click", () => showHomeScreen());
btnBrandHome?.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    showHomeScreen();
  }
});

document.getElementById("btn-hero-demo")?.addEventListener("click", () => {
  activateTab("demo");
});

document.getElementById("btn-hero-live")?.addEventListener("click", () => {
  activateTab("live");
});

document.getElementById("btn-index-demo")?.addEventListener("click", () => activateTab("demo"));
document.getElementById("btn-index-live")?.addEventListener("click", () => activateTab("live"));
document.getElementById("btn-index-csv")?.addEventListener("click", () => activateTab("csv"));

// 3-Corner Switcher Bar directly below video (Demo & Live tabs)
document.querySelectorAll(".subcorner-btn[data-corner-group]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const group = btn.dataset.cornerGroup;
    const corner = btn.dataset.corner;
    document.querySelectorAll(`.subcorner-btn[data-corner-group="${group}"]`).forEach((b) => {
      const active = b.dataset.corner === corner;
      b.classList.toggle("active", active);
      b.setAttribute("aria-selected", String(active));
    });
    document.querySelectorAll(`.subcorner-panel[data-corner-group="${group}"]`).forEach((p) => {
      p.classList.toggle("active", p.dataset.corner === corner);
    });
  });
});

// ============================================================================
// Auth Modal & Master Admin UI Controls
// ============================================================================
const authModal = document.getElementById("auth-modal");
const authModalMsg = document.getElementById("auth-modal-msg");
const authRoleBadge = document.getElementById("auth-role-badge");
const btnOpenAuth = document.getElementById("btn-open-auth");
const btnBannerLogin = document.getElementById("btn-banner-login");
const btnLogout = document.getElementById("btn-logout");
const sampleModeBanner = document.getElementById("sample-mode-banner");
const tabBtnLive = document.getElementById("tab-btn-live");
const tabBtnCsv = document.getElementById("tab-btn-csv");
const tabBtnAdmin = document.getElementById("tab-btn-admin");
const adminPendingBadge = document.getElementById("admin-pending-badge");

const authModeTabs = document.querySelectorAll(".modal-tab[data-auth-mode]");
const formLoginMaster = document.getElementById("form-login-master");
const formLoginSub = document.getElementById("form-login-sub");
const formApplySub = document.getElementById("form-apply-sub");

function setAuthModalMode(mode) {
  const needsSetup = !isMasterConfigured(loadAuthStore());
  document.getElementById("master-setup-note")?.classList.toggle("hidden", !needsSetup);
  const confirmField = document.getElementById("login-master-pin2-field");
  confirmField?.classList.toggle("hidden", !needsSetup);
  const confirmInput = document.getElementById("login-master-pin2");
  if (confirmInput) confirmInput.required = needsSetup;
  const masterSubmit = document.getElementById("btn-login-master-submit");
  if (masterSubmit) masterSubmit.textContent = needsSetup ? "비밀번호 설정하고 시작" : "정관리자로 로그인";
  authModeTabs.forEach((t) => t.classList.toggle("active", t.dataset.authMode === mode));
  formLoginMaster?.classList.toggle("hidden", mode !== "master");
  formLoginSub?.classList.toggle("hidden", mode !== "sub");
  formApplySub?.classList.toggle("hidden", mode !== "apply");
}

function openAuthModal(defaultMode = "master", noticeMsg = "") {
  setAuthModalMode(defaultMode);
  if (noticeMsg) {
    showInlineMsg(authModalMsg, noticeMsg, "error");
  } else {
    showInlineMsg(authModalMsg, "");
  }
  authModal?.classList.remove("hidden");
}

function closeAuthModal() {
  authModal?.classList.add("hidden");
  showInlineMsg(authModalMsg, "");
}

function updateAuthUI() {
  currentSession = loadSession();
  const store = loadAuthStore();
  const pendingCount = store.subAdmins.filter((u) => u.status === "pending").length;
  const authed = Boolean(currentSession);
  const master = currentSession?.role === "master";

  if (authRoleBadge) {
    authRoleBadge.classList.remove("master", "sub");
    if (master) {
      authRoleBadge.textContent = `정관리자 · ${currentSession.name}`;
      authRoleBadge.classList.add("master");
    } else if (authed) {
      authRoleBadge.textContent = `부관리자 · ${currentSession.name} (${formatPhone(currentSession.phone)})`;
      authRoleBadge.classList.add("sub");
    } else {
      authRoleBadge.textContent = "샘플 모드";
    }
  }

  btnOpenAuth?.classList.toggle("hidden", authed);
  btnLogout?.classList.toggle("hidden", !authed);
  sampleModeBanner?.classList.toggle("hidden", authed);

  if (tabBtnLive) {
    tabBtnLive.classList.toggle("locked", !authed);
    tabBtnLive.textContent = authed ? "내 영상 분석" : "🔒 내 영상 분석";
  }
  if (tabBtnCsv) {
    tabBtnCsv.classList.toggle("locked", !authed);
    tabBtnCsv.textContent = authed ? "CSV 뷰어" : "🔒 CSV 뷰어";
  }
  if (tabBtnAdmin) {
    tabBtnAdmin.classList.toggle("hidden", !master);
  }
  if (adminPendingBadge) {
    adminPendingBadge.textContent = String(pendingCount);
    adminPendingBadge.classList.toggle("hidden", !master || pendingCount === 0);
  }

  // If logged out or revoked while viewing a protected tab, return to demo tab
  const activeTabBtn = document.querySelector(".nav-tab.active");
  const activeTabKey = activeTabBtn?.dataset.tab || "home";
  if ((activeTabKey === "live" || activeTabKey === "csv") && !authed) {
    showHomeScreen();
  } else if (activeTabKey === "admin" && !master) {
    showHomeScreen();
  }

  if (master) {
    renderAdminPanel();
  }
}

function renderAdminPanel() {
  const store = loadAuthStore();
  const list = store.subAdmins;
  const total = list.length;
  const pending = list.filter((u) => u.status === "pending").length;
  const approved = list.filter((u) => u.status === "approved").length;
  const rejected = list.filter((u) => u.status === "rejected").length;

  const setTxt = (id, val) => {
    const el = document.getElementById(id);
    if (el) el.textContent = String(val);
  };
  setTxt("admin-kpi-total", total);
  setTxt("admin-kpi-pending", pending);
  setTxt("admin-kpi-approved", approved);
  setTxt("admin-kpi-rejected", rejected);

  if (adminPendingBadge) {
    adminPendingBadge.textContent = String(pending);
    adminPendingBadge.classList.toggle("hidden", !isMaster() || pending === 0);
  }

  const masterPhoneInput = document.getElementById("master-edit-phone");
  const masterNameInput = document.getElementById("master-edit-name");
  if (masterPhoneInput && !masterPhoneInput.value) {
    masterPhoneInput.value = formatPhone(store.master.phone);
  }
  if (masterNameInput && !masterNameInput.value) {
    masterNameInput.value = store.master.name;
  }

  const tbody = document.getElementById("admin-sub-tbody");
  if (!tbody) return;
  if (!list.length) {
    tbody.innerHTML = '<tr><td colspan="6">등록되거나 승인 신청된 부관리자가 없습니다.</td></tr>';
    return;
  }

  const statusMeta = {
    pending: { label: "승인 대기", cls: "pending" },
    approved: { label: "승인 완료", cls: "approved" },
    rejected: { label: "차단 / 거절", cls: "rejected" },
  };

  // Sort pending first, then approved, then rejected
  const order = { pending: 0, approved: 1, rejected: 2 };
  const sorted = [...list].sort((a, b) => (order[a.status] ?? 9) - (order[b.status] ?? 9));

  tbody.innerHTML = sorted
    .map((u) => {
      const meta = statusMeta[u.status] || statusMeta.pending;
      const dateStr = u.createdAt ? new Date(u.createdAt).toLocaleString("ko-KR") : "-";
      const phoneDisp = formatPhone(u.phone);
      const approveBtn =
        u.status !== "approved"
          ? `<button class="btn btn-primary" type="button" data-admin-action="approve" data-phone="${escapeHtmlAuth(u.phone)}">승인</button>`
          : "";
      const rejectBtn =
        u.status !== "rejected"
          ? `<button class="btn" type="button" data-admin-action="reject" data-phone="${escapeHtmlAuth(u.phone)}">차단</button>`
          : "";
      const deleteBtn = `<button class="btn" type="button" data-admin-action="delete" data-phone="${escapeHtmlAuth(u.phone)}">삭제</button>`;

      return `<tr>
        <td><strong>${escapeHtmlAuth(u.name)}</strong></td>
        <td><code>${escapeHtmlAuth(phoneDisp)}</code></td>
        <td>${escapeHtmlAuth(u.memo || "-")}</td>
        <td>${escapeHtmlAuth(dateStr)}</td>
        <td><span class="status-pill ${meta.cls}">${meta.label}</span></td>
        <td><div class="btn-group">${approveBtn}${rejectBtn}${deleteBtn}</div></td>
      </tr>`;
    })
    .join("");
}

function handlePostLoginRedirect(defaultTab = "live") {
  closeAuthModal();
  updateAuthUI();
  const nextTab = pendingTargetTab || defaultTab;
  pendingTargetTab = null;
  activateTab(nextTab);
  if (typeof pendingDeepLinkCallback === "function") {
    const cb = pendingDeepLinkCallback;
    pendingDeepLinkCallback = null;
    cb();
  }
}

// Modal open/close & tab switches
btnOpenAuth?.addEventListener("click", () => openAuthModal("master"));
btnBannerLogin?.addEventListener("click", () => openAuthModal("sub"));
document.getElementById("btn-close-auth")?.addEventListener("click", closeAuthModal);
authModal?.addEventListener("click", (e) => {
  if (e.target === authModal) closeAuthModal();
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && authModal && !authModal.classList.contains("hidden")) {
    closeAuthModal();
  }
});

authModeTabs.forEach((t) => {
  t.addEventListener("click", () => {
    setAuthModalMode(t.dataset.authMode);
    showInlineMsg(authModalMsg, "");
  });
});

// 1. Master Admin Login
formLoginMaster?.addEventListener("submit", async (e) => {
  e.preventDefault();
  const idOrPhone = (document.getElementById("login-master-id")?.value || "").trim();
  const pin = (document.getElementById("login-master-pin")?.value || "").trim();
  const store = loadAuthStore();

  if (!isMasterConfigured(store)) {
    const pin2 = (document.getElementById("login-master-pin2")?.value || "").trim();
    if (idOrPhone.toLowerCase() !== store.master.id.toLowerCase()) {
      showInlineMsg(authModalMsg, `처음 설정할 때는 아이디에 ${store.master.id} 을(를) 입력해 주세요.`, "error");
      return;
    }
    if (pin.length < 6 || pin === "123456" || pin !== pin2) {
      showInlineMsg(authModalMsg, "추측하기 어려운 6자리 이상 비밀번호를 두 칸에 똑같이 입력해 주세요.", "error");
      return;
    }
    store.master.pinHash = await hashPin(pin);
    saveAuthStore(store);
    saveSession({ role: "master", name: store.master.name, phone: store.master.phone });
    formLoginMaster.reset();
    handlePostLoginRedirect("live");
    return;
  }

  const normInputPhone = normalizePhone(idOrPhone);
  const idMatch =
    idOrPhone.toLowerCase() === store.master.id.toLowerCase() ||
    (normInputPhone.length >= 9 && normInputPhone === normalizePhone(store.master.phone));

  if (!idMatch || !(await verifyPin(store.master, pin))) {
    showInlineMsg(authModalMsg, "정관리자 아이디(또는 전화번호)와 비밀번호가 일치하지 않습니다.", "error");
    return;
  }

  saveSession({ role: "master", name: store.master.name, phone: store.master.phone });
  formLoginMaster.reset();
  handlePostLoginRedirect("live");
});

// 2. Sub-Admin Login (Approved Phone Only)
formLoginSub?.addEventListener("submit", async (e) => {
  e.preventDefault();
  const phone = normalizePhone(document.getElementById("login-sub-phone")?.value || "");
  const pin = (document.getElementById("login-sub-pin")?.value || "").trim();

  if (phone.length < 9) {
    showInlineMsg(authModalMsg, "올바른 전화번호(숫자 9자리 이상)를 입력해 주세요.", "error");
    return;
  }

  const store = loadAuthStore();
  const user = store.subAdmins.find((u) => normalizePhone(u.phone) === phone);
  if (!user) {
    showInlineMsg(
      authModalMsg,
      "등록되지 않은 전화번호입니다. 먼저 [부관리자 신청] 탭에서 전화번호 승인 신청을 진행해 주세요.",
      "error"
    );
    return;
  }

  if (user.status === "pending") {
    showInlineMsg(
      authModalMsg,
      "정관리자의 전화번호 승인 대기 중입니다. 승인 완료 후 로그인해 주세요.",
      "error"
    );
    return;
  }

  if (user.status === "rejected") {
    showInlineMsg(
      authModalMsg,
      "정관리자에 의해 승인이 거절(차단)된 전화번호입니다. 정관리자에게 문의해 주세요.",
      "error"
    );
    return;
  }

  if (!(await verifyPin(user, pin))) {
    showInlineMsg(authModalMsg, "비밀번호(PIN)가 일치하지 않습니다.", "error");
    return;
  }

  saveSession({ role: "sub", name: user.name, phone: user.phone });
  formLoginSub.reset();
  handlePostLoginRedirect("live");
});

// 3. Sub-Admin Registration Request
formApplySub?.addEventListener("submit", async (e) => {
  e.preventDefault();
  const name = (document.getElementById("apply-sub-name")?.value || "").trim();
  const phone = normalizePhone(document.getElementById("apply-sub-phone")?.value || "");
  const pin = (document.getElementById("apply-sub-pin")?.value || "").trim();
  const memo = (document.getElementById("apply-sub-memo")?.value || "").trim();

  if (!name) {
    showInlineMsg(authModalMsg, "이름을 입력해 주세요.", "error");
    return;
  }
  if (phone.length < 9) {
    showInlineMsg(authModalMsg, "올바른 전화번호(숫자 9자리 이상)를 입력해 주세요.", "error");
    return;
  }
  if (pin.length < 4) {
    showInlineMsg(authModalMsg, "비밀번호(PIN)는 4자리 이상 입력해 주세요.", "error");
    return;
  }

  const store = loadAuthStore();
  if (phone === normalizePhone(store.master.phone)) {
    showInlineMsg(authModalMsg, "정관리자 전화번호는 부관리자로 신청할 수 없습니다.", "error");
    return;
  }

  const existing = store.subAdmins.find((u) => normalizePhone(u.phone) === phone);
  if (existing) {
    if (existing.status === "approved") {
      showInlineMsg(authModalMsg, "이미 승인된 전화번호입니다. [부관리자 로그인] 탭에서 로그인해 주세요.", "success");
    } else if (existing.status === "pending") {
      showInlineMsg(authModalMsg, "이미 승인 대기 중인 전화번호입니다. 정관리자 승인을 기다려 주세요.", "error");
    } else {
      showInlineMsg(authModalMsg, "차단된 전화번호입니다. 정관리자에게 재승인을 요청해 주세요.", "error");
    }
    return;
  }

  store.subAdmins.push({
    id: `sub_${Date.now()}`,
    name,
    phone,
    pinHash: await hashPin(pin),
    memo,
    status: "pending",
    createdAt: new Date().toISOString(),
    approvedAt: null,
  });
  saveAuthStore(store);
  formApplySub.reset();
  showInlineMsg(
    authModalMsg,
    `${name} (${formatPhone(phone)}) 부관리자 신청을 이 기기에 저장했습니다. 정관리자가 이 기기의 이 브라우저에서 승인하면 로그인할 수 있습니다.`,
    "success"
  );
});

// Logout
btnLogout?.addEventListener("click", () => {
  saveSession(null);
  if (typeof stopCamera === "function") stopCamera(true);
  if (typeof stopScreenCapture === "function") stopScreenCapture(true);
  if (typeof window.speechSynthesis !== "undefined") {
    window.speechSynthesis.cancel();
  }
  updateAuthUI();
  showHomeScreen();
});

// Master Admin Panel: Direct Add (Instant Approve)
document.getElementById("admin-direct-add-form")?.addEventListener("submit", async (e) => {
  e.preventDefault();
  if (!isMaster()) return;
  const msgEl = document.getElementById("admin-add-msg");
  const name = (document.getElementById("admin-add-name")?.value || "").trim();
  const phone = normalizePhone(document.getElementById("admin-add-phone")?.value || "");
  const pin = (document.getElementById("admin-add-pin")?.value || "").trim();
  const memo = (document.getElementById("admin-add-memo")?.value || "").trim();

  if (!name || phone.length < 9 || pin.length < 4) {
    showInlineMsg(msgEl, "이름, 올바른 전화번호(9자리 이상), 4자리 이상 비밀번호를 입력해 주세요.", "error");
    return;
  }

  const form = e.target;
  const pinHash = await hashPin(pin);
  const store = loadAuthStore();
  const existing = store.subAdmins.find((u) => normalizePhone(u.phone) === phone);
  if (existing) {
    existing.name = name;
    existing.pinHash = pinHash;
    delete existing.pin;
    existing.memo = memo;
    existing.status = "approved";
    existing.approvedAt = new Date().toISOString();
    showInlineMsg(msgEl, `${name} (${formatPhone(phone)}) 정보를 업데이트하고 즉시 승인했습니다.`, "success");
  } else {
    store.subAdmins.push({
      id: `sub_${Date.now()}`,
      name,
      phone,
      pinHash,
      memo,
      status: "approved",
      createdAt: new Date().toISOString(),
      approvedAt: new Date().toISOString(),
    });
    showInlineMsg(msgEl, `${name} (${formatPhone(phone)}) 부관리자를 즉시 승인 등록했습니다.`, "success");
  }

  saveAuthStore(store);
  form.reset();
  renderAdminPanel();
});

// Master Admin Panel: Table Action Buttons (Approve / Reject / Delete)
document.getElementById("admin-sub-tbody")?.addEventListener("click", (e) => {
  if (!isMaster()) return;
  const btn = e.target.closest("button[data-admin-action]");
  if (!btn) return;
  const action = btn.dataset.adminAction;
  const phone = normalizePhone(btn.dataset.phone);
  const store = loadAuthStore();
  const idx = store.subAdmins.findIndex((u) => normalizePhone(u.phone) === phone);
  if (idx === -1) return;

  if (action === "approve") {
    store.subAdmins[idx].status = "approved";
    store.subAdmins[idx].approvedAt = new Date().toISOString();
  } else if (action === "reject") {
    store.subAdmins[idx].status = "rejected";
  } else if (action === "delete") {
    store.subAdmins.splice(idx, 1);
  }

  saveAuthStore(store);
  renderAdminPanel();
});

// Master Admin Panel: Update Master Credentials
document.getElementById("admin-master-creds-form")?.addEventListener("submit", async (e) => {
  e.preventDefault();
  if (!isMaster()) return;
  const msgEl = document.getElementById("admin-master-msg");
  const phone = normalizePhone(document.getElementById("master-edit-phone")?.value || "");
  const pin = (document.getElementById("master-edit-pin")?.value || "").trim();
  const pin2 = (document.getElementById("master-edit-pin2")?.value || "").trim();
  const name = (document.getElementById("master-edit-name")?.value || "").trim();

  if (phone.length < 9) {
    showInlineMsg(msgEl, "올바른 정관리자 전화번호를 입력해 주세요.", "error");
    return;
  }
  if (pin.length < 6 || pin !== pin2) {
    showInlineMsg(msgEl, "새 비밀번호가 6자리 이상이며 확인 입력과 동일해야 합니다.", "error");
    return;
  }
  if (!name) {
    showInlineMsg(msgEl, "정관리자 표기명을 입력해 주세요.", "error");
    return;
  }

  const pinHash = await hashPin(pin);
  const store = loadAuthStore();
  store.master.phone = phone;
  store.master.pinHash = pinHash;
  delete store.master.pin;
  store.master.name = name;
  saveAuthStore(store);
  saveSession({ role: "master", name, phone });

  const pinEl = document.getElementById("master-edit-pin");
  const pin2El = document.getElementById("master-edit-pin2");
  if (pinEl) pinEl.value = "";
  if (pin2El) pin2El.value = "";

  updateAuthUI();
  showInlineMsg(msgEl, "정관리자 계정 정보가 저장되었습니다.", "success");
});

// Master Admin Panel: Backup / Restore JSON
document.getElementById("btn-admin-export-json")?.addEventListener("click", () => {
  if (!isMaster()) return;
  const store = loadAuthStore();
  const blob = new Blob([JSON.stringify(store, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `dancesport_admin_backup_${new Date().toISOString().slice(0, 10)}.json`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});

const adminImportInput = document.getElementById("admin-import-input");
document.getElementById("btn-admin-import-json")?.addEventListener("click", () => {
  if (!isMaster()) return;
  adminImportInput?.click();
});

adminImportInput?.addEventListener("change", async (e) => {
  if (!isMaster()) return;
  const file = e.target.files?.[0];
  if (!file) return;
  const msgEl = document.getElementById("admin-add-msg");
  try {
    const text = await file.text();
    const parsed = JSON.parse(text);
    if (!parsed || !Array.isArray(parsed.subAdmins)) {
      throw new Error("올바른 백업 JSON 형식이 아닙니다.");
    }
    const current = loadAuthStore();
    const backupPin = parsed.master?.pin;
    const hasBackupMaster =
      parsed.master?.pinHash || (backupPin && String(backupPin) !== LEGACY_DEFAULT_PIN);
    const nextStore = await hashStoredPins({
      master: hasBackupMaster ? parsed.master : current.master,
      subAdmins: parsed.subAdmins,
    });
    saveAuthStore(nextStore);
    renderAdminPanel();
    showInlineMsg(msgEl, `승인 목록 ${nextStore.subAdmins.length}건을 복원했습니다.`, "success");
  } catch (err) {
    showInlineMsg(msgEl, `복원 실패: ${err.message}`, "error");
  } finally {
    adminImportInput.value = "";
  }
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
    riseLim,
    { zeroLine: true }
  );
  drawTelemetryChart(
    demoChartTilt,
    [
      { data: lTilt, color: COLORS.leader },
      { data: fTilt, color: COLORS.follower },
    ],
    idx,
    -tiltLim,
    tiltLim,
    { targetBand: [-8, 8], zeroLine: true }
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
    185,
    { targetBand: [135, 165] }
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
  if (demoVideo.paused && demoVideo.currentTime === 0 && demoFrameIdx > 0) return;
  const t = demoVideo.currentTime;
  const maxT = demoRows[demoRows.length - 1].time_sec || 3.0;
  demoFrameIdx = Math.min(demoRows.length - 1, Math.round((t / Math.max(0.01, maxT)) * (demoRows.length - 1)));
  redrawDemoCharts();
});

// Source, frame-step & speed buttons
const btnSrcDashboard = document.getElementById("btn-src-dashboard");
const btnSrcRaw = document.getElementById("btn-src-raw");
const btnStepPrev = document.getElementById("btn-step-prev");
const btnStepNext = document.getElementById("btn-step-next");
const btnSpeedQuarter = document.getElementById("btn-speed-quarter");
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

function setDemoSpeed(rate, activeBtn) {
  demoVideo.playbackRate = rate;
  [btnSpeedQuarter, btnSpeedHalf, btnSpeedNormal].forEach((b) => {
    if (!b) return;
    b.classList.toggle("active", b === activeBtn);
    b.classList.toggle("btn-toggle", b === activeBtn);
  });
}

btnSpeedQuarter?.addEventListener("click", () => setDemoSpeed(0.25, btnSpeedQuarter));
btnSpeedHalf.addEventListener("click", () => setDemoSpeed(0.5, btnSpeedHalf));
btnSpeedNormal.addEventListener("click", () => setDemoSpeed(1.0, btnSpeedNormal));

function stepDemoFrame(delta) {
  if (!demoRows.length) return;
  demoVideo.pause();
  demoFrameIdx = Math.max(0, Math.min(demoRows.length - 1, demoFrameIdx + delta));
  const targetSec = demoRows[demoFrameIdx].time_sec || 0;
  if (Number.isFinite(demoVideo.duration) && demoVideo.duration > 0) {
    demoVideo.currentTime = Math.min(demoVideo.duration, targetSec);
  }
  redrawDemoCharts();
}

btnStepPrev?.addEventListener("click", () => stepDemoFrame(-1));
btnStepNext?.addEventListener("click", () => stepDemoFrame(1));

const btnTogglePdf = document.getElementById("btn-toggle-pdf");
const pdfPreviewWrap = document.getElementById("pdf-preview-wrap");
btnTogglePdf.addEventListener("click", () => {
  const isOpen = pdfPreviewWrap.classList.toggle("open");
  btnTogglePdf.textContent = isOpen ? "PDF 미리보기 닫기" : "A4 PDF 미리보기";
  if (isOpen) {
    document.getElementById("btn-demo-corner-report")?.click();
    pdfPreviewWrap.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }
});

function _applyKpiBadge(badgeId, text, tone) {
  const el = document.getElementById(badgeId);
  if (!el) return;
  el.textContent = text;
  el.className = `kpi-badge ${tone}`;
}

async function loadDemoData() {
  try {
    const res = await fetch("./analysis_output/3_biomechanics.csv");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const csvText = await res.text();
    demoRows = parseCSV(csvText);

    const stabMean = meanOf(validNums(demoRows, "frame_stability_score"));
    const lSpine = meanOf(validNums(demoRows, "leader_spine_lean_deg"));
    const fSpine = meanOf(validNums(demoRows, "follower_spine_lean_deg"));
    const lKnee = meanOf(validNums(demoRows, "leader_avg_knee_deg"));
    const fKnee = meanOf(validNums(demoRows, "follower_avg_knee_deg"));
    const syncMean = meanOf(validNums(demoRows, "rise_sync_diff_pct"));

    // 1. Frame Stability
    const stabEl = document.getElementById("demo-kpi-stability");
    stabEl.textContent = fmt(stabMean, 1, " 점");
    if (Number.isFinite(stabMean)) {
      if (stabMean >= 80) {
        stabEl.className = "kpi-value stability";
        _applyKpiBadge("demo-kpi-stability-badge", "우수", "excellent");
      } else if (stabMean >= 65) {
        stabEl.className = "kpi-value leader";
        _applyKpiBadge("demo-kpi-stability-badge", "양호", "good");
      } else {
        stabEl.className = "kpi-value caution";
        _applyKpiBadge("demo-kpi-stability-badge", "주의", "caution");
      }
    }

    // 2. Spine Lean (L / F) — immune to oblique 2D shoulder foreshortening
    const tiltEl = document.getElementById("demo-kpi-tilt");
    tiltEl.textContent = Number.isFinite(lSpine) ? `${lSpine.toFixed(1)}° / ${fmt(fSpine, 1, "°")}` : "--";
    const maxSpine = Math.max(Math.abs(lSpine || 0), Math.abs(fSpine || 0));
    if (Number.isFinite(lSpine)) {
      if (maxSpine <= 6.0) {
        _applyKpiBadge("demo-kpi-tilt-badge", "축 안정", "excellent");
      } else if (maxSpine <= 10.0) {
        _applyKpiBadge("demo-kpi-tilt-badge", "양호", "good");
      } else {
        _applyKpiBadge("demo-kpi-tilt-badge", "보정 권장", "caution");
      }
      const tiltNote = document.getElementById("demo-kpi-tilt-note");
      if (tiltNote) tiltNote.textContent = `L ${lSpine.toFixed(1)}° · F ${fmt(fSpine, 1, "°")} (권장 ≤ 8°)`;
    }

    // 3. Knee Flexion Drive (L / F)
    const kneeEl = document.getElementById("demo-kpi-knee");
    kneeEl.textContent = Number.isFinite(lKnee) ? `${lKnee.toFixed(1)}° / ${fmt(fKnee, 1, "°")}` : "--";
    if (Number.isFinite(lKnee)) {
      if (lKnee >= 135 && lKnee <= 165) {
        kneeEl.className = "kpi-value stability";
        _applyKpiBadge("demo-kpi-knee-badge", "적정 탄성", "excellent");
      } else if (lKnee > 165) {
        kneeEl.className = "kpi-value caution";
        _applyKpiBadge("demo-kpi-knee-badge", "로어링 부족", "caution");
      } else {
        kneeEl.className = "kpi-value leader";
        _applyKpiBadge("demo-kpi-knee-badge", "깊은 굴곡", "good");
      }
      const kneeNote = document.getElementById("demo-kpi-knee-note");
      if (kneeNote) kneeNote.textContent = `권장 135°~165° · L/F 차 ${Number.isFinite(fKnee) ? Math.abs(lKnee - fKnee).toFixed(1) : "--"}°`;
    }

    // 4. Couple Rise Sync Error (semantic color based on actual performance)
    const syncEl = document.getElementById("demo-kpi-sync");
    syncEl.textContent = fmt(syncMean, 2, " %");
    if (Number.isFinite(syncMean)) {
      if (syncMean <= 1.0) {
        syncEl.className = "kpi-value stability";
        _applyKpiBadge("demo-kpi-sync-badge", "동기화 우수", "excellent");
      } else if (syncMean <= 2.5) {
        syncEl.className = "kpi-value leader";
        _applyKpiBadge("demo-kpi-sync-badge", "양호", "good");
      } else {
        syncEl.className = "kpi-value follower";
        _applyKpiBadge("demo-kpi-sync-badge", "편차 주의", "focus");
      }
    }

    renderSummaryTable(document.getElementById("demo-summary-tbody"), demoRows);
    renderFeedbackList(document.getElementById("demo-feedback-list"), buildCoachingFeedback(demoRows));
    renderWdsfJudgingPanel(demoRows);
    if (typeof demoAnalysisCorner !== "undefined") demoAnalysisCorner.update(demoRows);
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
let liveLastPoses = [];
let liveObjectUrl = null;
const liveTracker = new DancerTracker();
const btnLiveSwap = document.getElementById("btn-live-swap-roles");
const colorProbe = document.createElement("canvas");

function torsoColors(poses) {
  const vw = liveVideo.videoWidth;
  const vh = liveVideo.videoHeight;
  if (!poses.length || !vw || !vh) return [];
  try {
    colorProbe.width = 160;
    colorProbe.height = Math.max(1, Math.round((160 * vh) / vw));
    const ctx = colorProbe.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(liveVideo, 0, 0, colorProbe.width, colorProbe.height);
    const image = ctx.getImageData(0, 0, colorProbe.width, colorProbe.height);
    return poses.map((lm) => sampleTorsoColor(image, lm));
  } catch {
    return [];
  }
}

function sampleFrameColorAt(normX, normY) {
  const vw = liveVideo.videoWidth;
  const vh = liveVideo.videoHeight;
  if (!vw || !vh || liveVideo.readyState < 2) return null;
  try {
    colorProbe.width = 160;
    colorProbe.height = Math.max(1, Math.round((160 * vh) / vw));
    const ctx = colorProbe.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(liveVideo, 0, 0, colorProbe.width, colorProbe.height);
    const image = ctx.getImageData(0, 0, colorProbe.width, colorProbe.height);
    return samplePointColor(image, normX, normY);
  } catch {
    return null;
  }
}

function resetLiveRoles() {
  liveTracker.reset();
  if (btnLiveSwap) btnLiveSwap.disabled = true;
}

btnLiveSwap?.addEventListener("click", () => {
  if (!liveRows.length) return;
  swapRoles(liveRows);
  liveTracker.swap();
  [liveBaseComL, liveBaseComF] = [liveBaseComF, liveBaseComL];
  liveLastPoses = [liveLastPoses[1] ?? null, liveLastPoses[0] ?? null];
  drawPoseOverlay(liveLastPoses);
  redrawLiveCharts();
  if (!liveRunning) {
    renderFeedbackList(document.getElementById("live-feedback-list"), buildCoachingFeedback(liveRows));
    liveAnalysisCorner.update(liveRows);
  }
  liveStatusText.textContent = "리더와 팔로워를 서로 바꿨습니다. 지금까지의 분석 수치에도 반영되었습니다.";
});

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

function extractMediaPipeBiomech(rawLandmarks, baseComRef, aspect) {
  const landmarks = toIsotropic(rawLandmarks, aspect);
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

const btnPickLeader = document.getElementById("btn-pick-leader");
const btnPickFollower = document.getElementById("btn-pick-follower");
const btnClearTargets = document.getElementById("btn-clear-targets");
const liveTargetHint = document.getElementById("live-target-hint");
const liveTimelineTrack = document.getElementById("live-timeline-track");
const liveTimelineSelection = document.getElementById("live-timeline-selection");
const liveTimelinePlayhead = document.getElementById("live-timeline-playhead");
const liveRangeStartInput = document.getElementById("live-range-start");
const liveRangeEndInput = document.getElementById("live-range-end");
const liveRangeReadout = document.getElementById("live-range-readout");
const btnMarkStart = document.getElementById("btn-mark-start");
const btnMarkEnd = document.getElementById("btn-mark-end");
const btnRangeReset = document.getElementById("btn-range-reset");

let liveAnchors = [null, null]; // [{ x, y } | null, { x, y } | null] in normalized 0..1 video coords
let livePickSlot = null; // 0 = Leader, 1 = Follower, null = idle
let liveRangeStartSec = 0;
let liveRangeEndSec = 0;

function formatMmSs(sec) {
  if (!Number.isFinite(sec) || sec < 0) return "00:00.0";
  const m = Math.floor(sec / 60);
  const s = sec - m * 60;
  return `${String(m).padStart(2, "0")}:${s < 10 ? "0" : ""}${s.toFixed(1)}`;
}

function drawTargetCrosshair(ctx, x, y, color, label, vw) {
  const r = Math.max(14, vw / 64);
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = Math.max(2, vw / 480);
  ctx.beginPath();
  ctx.arc(x, y, r, 0, Math.PI * 2);
  ctx.stroke();

  ctx.beginPath();
  ctx.moveTo(x - r - 6, y);
  ctx.lineTo(x - r * 0.45, y);
  ctx.moveTo(x + r * 0.45, y);
  ctx.lineTo(x + r + 6, y);
  ctx.moveTo(x, y - r - 6);
  ctx.lineTo(x, y - r * 0.45);
  ctx.moveTo(x, y + r * 0.45);
  ctx.lineTo(x, y + r + 6);
  ctx.stroke();

  ctx.font = `700 ${Math.max(12, Math.round(vw / 72))}px "JetBrains Mono", sans-serif`;
  const tagW = ctx.measureText(label).width + 10;
  const tagH = Math.max(18, Math.round(vw / 54));
  ctx.fillStyle = color;
  ctx.fillRect(x + r + 4, y - tagH / 2, tagW, tagH);
  ctx.fillStyle = "#ffffff";
  ctx.fillText(label, x + r + 9, y + tagH * 0.28);
  ctx.restore();
}

function sampleClientPathAt(pts, t) {
  if (!Array.isArray(pts) || !pts.length) return null;
  if (pts.length === 1 || t <= pts[0].t) return { x: pts[0].x, y: pts[0].y };
  const last = pts[pts.length - 1];
  if (t >= last.t) return { x: last.x, y: last.y };
  for (let i = 0; i < pts.length - 1; i++) {
    const a = pts[i];
    const b = pts[i + 1];
    if (t >= a.t && t <= b.t) {
      const f = (t - a.t) / Math.max(1e-5, b.t - a.t);
      return { x: a.x + (b.x - a.x) * f, y: a.y + (b.y - a.y) * f };
    }
  }
  return { x: last.x, y: last.y };
}

function drawPoseOverlay(poses = []) {
  const vw = liveVideo.videoWidth || 1280;
  const vh = liveVideo.videoHeight || 720;
  if (liveCanvas.width !== vw || liveCanvas.height !== vh) {
    liveCanvas.width = vw;
    liveCanvas.height = vh;
  }
  const ctx = liveCanvas.getContext("2d");
  ctx.clearRect(0, 0, vw, vh);

  const curT = liveVideo.currentTime || 0;

  // 1) Draw user-recorded movement paths (동선 가이드)
  [0, 1].forEach((idx) => {
    const pts = livePaths[idx];
    if (!pts || !pts.length) return;
    const color = idx === 0 ? "#38bdf8" : "#fb7185";
    const prefix = idx === 0 ? "L" : "F";
    ctx.save();
    ctx.globalAlpha = liveRunning ? 0.45 : 0.92;
    if (pts.length >= 2) {
      ctx.strokeStyle = color;
      ctx.lineWidth = Math.max(2.5, vw / 420);
      ctx.setLineDash([8, 6]);
      ctx.beginPath();
      ctx.moveTo(pts[0].x * vw, pts[0].y * vh);
      for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i].x * vw, pts[i].y * vh);
      ctx.stroke();
      ctx.setLineDash([]);
    }
    const dotR = Math.max(5.5, vw / 210);
    const fontSize = Math.max(11, Math.round(vw / 92));
    ctx.font = `700 ${fontSize}px system-ui, sans-serif`;
    pts.forEach((p, i) => {
      const px = p.x * vw;
      const py = p.y * vh;
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(px, py, dotR, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 2;
      ctx.stroke();
      if (!liveRunning) {
        const tag = `${prefix}${i + 1} (${formatMmSs(p.t)})`;
        ctx.fillStyle = "rgba(20, 24, 31, 0.78)";
        const tw = ctx.measureText(tag).width + 8;
        ctx.fillRect(px + dotR + 3, py - fontSize * 0.75, tw, fontSize + 4);
        ctx.fillStyle = "#ffffff";
        ctx.fillText(tag, px + dotR + 7, py + fontSize * 0.15);
      }
    });
    ctx.restore();
  });

  // 2) Draw live floor trajectory trails (실시간 이동 동선 궤적)
  [0, 1].forEach((idx) => {
    const trail = liveTrailPts[idx];
    if (!trail || trail.length < 2) return;
    const color = idx === 0 ? "#38bdf8" : "#fb7185";
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = Math.max(3, vw / 360);
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.globalAlpha = 0.65;
    ctx.beginPath();
    ctx.moveTo(trail[0].x * vw, trail[0].y * vh);
    for (let i = 1; i < trail.length; i++) {
      ctx.lineTo(trail[i].x * vw, trail[i].y * vh);
    }
    ctx.stroke();
    ctx.restore();
  });

  // 3) Draw tracked dancer skeletons & crosshairs
  const comPts = [];
  const drawnSlots = [false, false];
  poses.forEach((lm, idx) => {
    if (!lm) return;
    drawnSlots[idx] = true;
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
    const cxNorm = 0.6 * hpM.x + 0.4 * shM.x;
    const cyNorm = 0.6 * hpM.y + 0.4 * shM.y;
    const cx = cxNorm * vw;
    const cy = cyNorm * vh;
    comPts.push({ x: cx, y: cy });
    if (liveRunning) {
      liveTrailPts[idx].push({ x: cxNorm, y: cyNorm });
      if (liveTrailPts[idx].length > 180) liveTrailPts[idx].shift();
    }
    ctx.fillStyle = "#facc15";
    ctx.beginPath();
    ctx.arc(cx, cy, Math.max(5.5, vw / 180), 0, Math.PI * 2);
    ctx.fill();

    // Live tracking crosshair follows the locked dancer
    drawTargetCrosshair(ctx, cx, cy, color, idx === 0 ? "L 추적" : "F 추적", vw);
  });

  // 4) Before/between pose frames, show interpolated path guide or single-point anchor
  [0, 1].forEach((idx) => {
    if (drawnSlots[idx]) return;
    const color = idx === 0 ? "#38bdf8" : "#fb7185";
    const prefix = idx === 0 ? "L" : "F";
    if (livePaths[idx]?.length) {
      const g = sampleClientPathAt(livePaths[idx], curT);
      if (g) drawTargetCrosshair(ctx, g.x * vw, g.y * vh, color, `${prefix} 동선`, vw);
    } else if (liveAnchors[idx]) {
      const pt = liveAnchors[idx];
      drawTargetCrosshair(ctx, pt.x * vw, pt.y * vh, color, `${prefix} 지정`, vw);
    }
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

const btnPrecisionMode = document.getElementById("btn-precision-mode");
const precisionPickBar = document.getElementById("precision-pick-bar");
const btnPathLeader = document.getElementById("btn-path-leader");
const btnPathFollower = document.getElementById("btn-path-follower");
const btnPathUndo = document.getElementById("btn-path-undo");
const btnPathClear = document.getElementById("btn-path-clear");
const liveTimeStartInput = document.getElementById("live-time-start-input");
const liveTimeEndInput = document.getElementById("live-time-end-input");
const btnApplyRange = document.getElementById("btn-apply-range");
const btnAnalyzeRange = document.getElementById("btn-analyze-range");

let livePaths = [[], []]; // Array<{ t, x, y, color }> per slot (0=Leader, 1=Follower)
let livePathHistory = []; // Stack of { slot, t } for undo
let livePathPickSlot = null; // 0 | 1 | null
let liveTrailPts = [[], []]; // Live tracked COM trajectory points during analysis

function parseTimeInput(raw) {
  const s = String(raw || "").trim();
  if (!s) return NaN;
  if (s.includes(":")) {
    const parts = s.split(":").map((p) => Number(p.trim()));
    if (parts.some((n) => !Number.isFinite(n) || n < 0)) return NaN;
    if (parts.length === 2) return parts[0] * 60 + parts[1];
    if (parts.length === 3) return parts[0] * 3600 + parts[1] * 60 + parts[2];
    return NaN;
  }
  const n = Number(s);
  return Number.isFinite(n) && n >= 0 ? n : NaN;
}

function updateTargetHintUI() {
  const span = liveTargetHint?.querySelector("span:first-child");
  const lPts = livePaths[0].length;
  const fPts = livePaths[1].length;
  const hasL = lPts > 0 || Boolean(liveAnchors[0]);
  const hasF = fPts > 0 || Boolean(liveAnchors[1]);

  if (btnPathLeader) btnPathLeader.textContent = `🔵 리더 동선 찍기 (${lPts}점)`;
  if (btnPathFollower) btnPathFollower.textContent = `🔴 팔로워 동선 찍기 (${fPts}점)`;
  if (btnPathUndo) btnPathUndo.disabled = livePathHistory.length === 0;
  if (btnPathClear) btnPathClear.disabled = lPts === 0 && fPts === 0;

  if (span) {
    if (livePathPickSlot === 0) {
      span.innerHTML = `🧭 <strong>리더 동선 찍기 (${lPts}점)</strong> — 타임라인을 이동하며 영상 위 리더 위치를 차례로 클릭하세요.`;
    } else if (livePathPickSlot === 1) {
      span.innerHTML = `🧭 <strong>팔로워 동선 찍기 (${fPts}점)</strong> — 타임라인을 이동하며 영상 위 팔로워 위치를 차례로 클릭하세요.`;
    } else if (livePickSlot === 0) {
      span.innerHTML = "🎯 <strong>리더(청색)</strong> 선수의 몸통을 영상 위에서 클릭하세요.";
    } else if (livePickSlot === 1) {
      span.innerHTML = "🎯 <strong>팔로워(적색)</strong> 선수의 몸통을 영상 위에서 클릭하세요.";
    } else if (lPts > 0 || fPts > 0) {
      const parts = [];
      if (lPts > 0) parts.push(`리더 ${lPts}점`);
      if (fPts > 0) parts.push(`팔로워 ${fPts}점`);
      span.innerHTML = `🧭 <strong>동선 정밀추적 준비 완료 (${parts.join(" · ")})</strong> — 지정한 이동 경로와 의상색을 따라 단독 추적합니다.`;
    } else if (hasL && hasF) {
      span.innerHTML = `<strong>지정한 리더·팔로워 커플만 단독 추적</strong> (다른 커플·관중 무시) — 분석을 시작하면 지정된 두 선수만 따라갑니다.`;
    } else if (hasL) {
      span.innerHTML = `<strong>지정한 리더만 단독 추적</strong> (다른 커플·관중 무시) — 팔로워도 함께 보려면 🎯 팔로워 추적점을 추가 지정하세요.`;
    } else if (hasF) {
      span.innerHTML = `<strong>지정한 팔로워만 단독 추적</strong> (다른 커플·관중 무시) — 리더도 함께 보려면 🎯 리더 추적점을 추가 지정하세요.`;
    } else {
      span.innerHTML =
        "추적점 미지정 (자동 추적) — 혼잡한 대회 영상은 <strong>🧭 동선 정밀추적</strong>으로 리더·팔로워 이동 동선을 지정하세요.";
    }
  }
  btnPickLeader?.classList.toggle("active", livePickSlot === 0);
  btnPickLeader?.classList.toggle("btn-toggle", livePickSlot === 0);
  btnPickFollower?.classList.toggle("active", livePickSlot === 1);
  btnPickFollower?.classList.toggle("btn-toggle", livePickSlot === 1);
  btnPrecisionMode?.classList.toggle("active", Boolean(precisionPickBar && !precisionPickBar.classList.contains("hidden")));
  btnPathLeader?.classList.toggle("active", livePathPickSlot === 0);
  btnPathLeader?.classList.toggle("btn-toggle", livePathPickSlot === 0);
  btnPathLeader?.classList.toggle("has-points", lPts > 0);
  btnPathFollower?.classList.toggle("active", livePathPickSlot === 1);
  btnPathFollower?.classList.toggle("btn-toggle", livePathPickSlot === 1);
  btnPathFollower?.classList.toggle("has-points", fPts > 0);
  liveCanvas.classList.toggle("picking", livePickSlot !== null || livePathPickSlot !== null);
}

function setPickMode(slot) {
  livePathPickSlot = null;
  if (livePickSlot === slot) {
    livePickSlot = null;
  } else {
    livePickSlot = slot;
    if (!liveVideo.paused && !liveVideo.srcObject) liveVideo.pause();
  }
  updateTargetHintUI();
}

function setPathPickMode(slot) {
  livePickSlot = null;
  if (livePathPickSlot === slot) {
    livePathPickSlot = null;
  } else {
    livePathPickSlot = slot;
    if (!liveVideo.paused && !liveVideo.srcObject) liveVideo.pause();
  }
  updateTargetHintUI();
}

btnPickLeader?.addEventListener("click", () => setPickMode(0));
btnPickFollower?.addEventListener("click", () => setPickMode(1));

btnPrecisionMode?.addEventListener("click", () => {
  if (!precisionPickBar) return;
  const willOpen = precisionPickBar.classList.contains("hidden");
  precisionPickBar.classList.toggle("hidden", !willOpen);
  if (willOpen) {
    livePickSlot = null;
    livePathPickSlot = 0;
    if (!liveVideo.paused && !liveVideo.srcObject) liveVideo.pause();
  } else {
    livePathPickSlot = null;
  }
  updateTargetHintUI();
});

btnPathLeader?.addEventListener("click", () => setPathPickMode(0));
btnPathFollower?.addEventListener("click", () => setPathPickMode(1));

btnPathUndo?.addEventListener("click", () => {
  const last = livePathHistory.pop();
  if (!last) return;
  const arr = livePaths[last.slot];
  const idx = arr.findIndex((p) => Math.abs(p.t - last.t) < 0.02);
  if (idx >= 0) arr.splice(idx, 1);
  else if (arr.length) arr.pop();
  updateTargetHintUI();
  drawPoseOverlay(liveRunning ? liveLastPoses : []);
});

btnPathClear?.addEventListener("click", () => {
  livePaths = [[], []];
  livePathHistory = [];
  liveTrailPts = [[], []];
  livePathPickSlot = null;
  updateTargetHintUI();
  drawPoseOverlay(liveRunning ? liveLastPoses : []);
});

btnClearTargets?.addEventListener("click", () => {
  liveAnchors = [null, null];
  livePaths = [[], []];
  livePathHistory = [];
  liveTrailPts = [[], []];
  livePickSlot = null;
  livePathPickSlot = null;
  updateTargetHintUI();
  drawPoseOverlay(liveRunning ? liveLastPoses : []);
});

liveCanvas?.addEventListener("click", (ev) => {
  if (livePickSlot === null && livePathPickSlot === null) return;
  const rect = liveCanvas.getBoundingClientRect();
  const vw = liveVideo.videoWidth || rect.width || 16;
  const vh = liveVideo.videoHeight || rect.height || 9;
  const boxAspect = rect.width / Math.max(1, rect.height);
  const vidAspect = vw / Math.max(1, vh);
  let drawW = rect.width;
  let drawH = rect.height;
  let offX = 0;
  let offY = 0;
  if (vidAspect > boxAspect) {
    drawH = rect.width / vidAspect;
    offY = (rect.height - drawH) / 2;
  } else {
    drawW = rect.height * vidAspect;
    offX = (rect.width - drawW) / 2;
  }
  const normX = Math.max(0, Math.min(1, (ev.clientX - rect.left - offX) / Math.max(1, drawW)));
  const normY = Math.max(0, Math.min(1, (ev.clientY - rect.top - offY) / Math.max(1, drawH)));
  const sampledColor = sampleFrameColorAt(normX, normY);

  if (livePathPickSlot !== null) {
    const slot = livePathPickSlot;
    const t = Number((liveVideo.currentTime || 0).toFixed(2));
    const arr = livePaths[slot];
    const existingIdx = arr.findIndex((p) => Math.abs(p.t - t) < 0.25);
    const point = { t, x: normX, y: normY, color: sampledColor };
    if (existingIdx >= 0) {
      arr[existingIdx] = point;
    } else {
      arr.push(point);
      arr.sort((a, b) => a.t - b.t);
    }
    livePathHistory.push({ slot, t });
    if (liveRunning) {
      liveTracker.seedPath(slot, livePaths[slot], vidAspect);
    }
  } else if (livePickSlot !== null) {
    const slot = livePickSlot;
    liveAnchors[slot] = { x: normX, y: normY, color: sampledColor };
    if (liveRunning) {
      liveTracker.seedAnchor(slot, normX, normY, vidAspect, liveVideo.currentTime || 0, sampledColor);
    }
    livePickSlot = null;
  }
  updateTargetHintUI();
  drawPoseOverlay(liveRunning ? liveLastPoses : []);
});

const timelineHandleA = document.getElementById("timeline-handle-a");
const timelineHandleB = document.getElementById("timeline-handle-b");

function updateLiveTimelineUI() {
  const dur = Number.isFinite(liveVideo.duration) && liveVideo.duration > 0 ? liveVideo.duration : 0;
  const enabled = dur > 0 && !liveVideo.srcObject;
  [
    liveRangeStartInput,
    liveRangeEndInput,
    liveTimeStartInput,
    liveTimeEndInput,
    btnApplyRange,
    btnMarkStart,
    btnMarkEnd,
    btnRangeReset,
    btnAnalyzeRange,
    timelineHandleA,
    timelineHandleB,
  ].forEach((el) => {
    if (el) el.disabled = !enabled;
  });
  if (!enabled) {
    if (liveRangeReadout) liveRangeReadout.textContent = "영상을 불러오면 구간 선택이 활성화됩니다";
    if (liveTimelineSelection) {
      liveTimelineSelection.style.left = "0%";
      liveTimelineSelection.style.width = "100%";
    }
    if (timelineHandleA) timelineHandleA.style.left = "0%";
    if (timelineHandleB) timelineHandleB.style.left = "100%";
    if (liveTimelinePlayhead) liveTimelinePlayhead.style.left = "0%";
    return;
  }
  liveRangeStartSec = Math.max(0, Math.min(liveRangeStartSec, dur));
  liveRangeEndSec = Math.max(liveRangeStartSec + 0.2, Math.min(liveRangeEndSec || dur, dur));
  const startPct = (liveRangeStartSec / dur) * 100;
  const endPct = (liveRangeEndSec / dur) * 100;
  const playPct = Math.max(0, Math.min(100, ((liveVideo.currentTime || 0) / dur) * 100));
  if (liveTimelineSelection) {
    liveTimelineSelection.style.left = `${startPct.toFixed(2)}%`;
    liveTimelineSelection.style.width = `${Math.max(0.5, endPct - startPct).toFixed(2)}%`;
  }
  if (timelineHandleA) timelineHandleA.style.left = `${startPct.toFixed(2)}%`;
  if (timelineHandleB) timelineHandleB.style.left = `${endPct.toFixed(2)}%`;
  if (liveTimelinePlayhead) liveTimelinePlayhead.style.left = `${playPct.toFixed(2)}%`;
  if (liveRangeStartInput) liveRangeStartInput.value = String(Math.round((liveRangeStartSec / dur) * 1000));
  if (liveRangeEndInput) liveRangeEndInput.value = String(Math.round((liveRangeEndSec / dur) * 1000));
  if (liveTimeStartInput && document.activeElement !== liveTimeStartInput) {
    liveTimeStartInput.value = formatMmSs(liveRangeStartSec);
  }
  if (liveTimeEndInput && document.activeElement !== liveTimeEndInput) {
    liveTimeEndInput.value = formatMmSs(liveRangeEndSec);
  }
  const isFull = liveRangeStartSec <= 0.1 && liveRangeEndSec >= dur - 0.1;
  const segLen = Math.max(0, liveRangeEndSec - liveRangeStartSec);
  if (liveRangeReadout) {
    liveRangeReadout.textContent = `${isFull ? "전체" : "선택 구간"} ${formatMmSs(liveRangeStartSec)} ~ ${formatMmSs(liveRangeEndSec)} (${segLen.toFixed(1)}초)`;
  }
}

let timelineDragMode = null; // "a" | "b" | "range" | null
let timelineDragOriginX = 0;
let timelineDragInitStart = 0;
let timelineDragInitEnd = 0;

function trackClientXToSec(clientX) {
  const dur = Number.isFinite(liveVideo.duration) && liveVideo.duration > 0 ? liveVideo.duration : 0;
  if (!dur || !liveTimelineTrack) return 0;
  const rect = liveTimelineTrack.getBoundingClientRect();
  const frac = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(1, rect.width)));
  return frac * dur;
}

function startTimelineDrag(mode, ev, captureEl) {
  const dur = Number.isFinite(liveVideo.duration) && liveVideo.duration > 0 ? liveVideo.duration : 0;
  if (!dur || liveVideo.srcObject) return;
  ev.preventDefault();
  ev.stopPropagation();
  timelineDragMode = mode;
  timelineDragOriginX = ev.clientX;
  timelineDragInitStart = liveRangeStartSec;
  timelineDragInitEnd = liveRangeEndSec || dur;
  captureEl.classList.add("dragging");
  try {
    captureEl.setPointerCapture(ev.pointerId);
  } catch {}
}

function moveTimelineDrag(ev) {
  if (!timelineDragMode) return;
  const dur = Number.isFinite(liveVideo.duration) && liveVideo.duration > 0 ? liveVideo.duration : 0;
  if (!dur || !liveTimelineTrack) return;
  if (timelineDragMode === "a") {
    const sec = trackClientXToSec(ev.clientX);
    liveRangeStartSec = Math.max(0, Math.min(sec, Math.max(0, liveRangeEndSec - 0.3)));
    liveVideo.currentTime = liveRangeStartSec;
  } else if (timelineDragMode === "b") {
    const sec = trackClientXToSec(ev.clientX);
    liveRangeEndSec = Math.min(dur, Math.max(sec, Math.min(dur, liveRangeStartSec + 0.3)));
    liveVideo.currentTime = liveRangeEndSec;
  } else if (timelineDragMode === "range") {
    const rect = liveTimelineTrack.getBoundingClientRect();
    const deltaSec = ((ev.clientX - timelineDragOriginX) / Math.max(1, rect.width)) * dur;
    const span = timelineDragInitEnd - timelineDragInitStart;
    const nextStart = Math.max(0, Math.min(dur - span, timelineDragInitStart + deltaSec));
    liveRangeStartSec = nextStart;
    liveRangeEndSec = nextStart + span;
    liveVideo.currentTime = liveRangeStartSec;
  }
  updateLiveTimelineUI();
}

function endTimelineDrag(ev, captureEl) {
  if (!timelineDragMode) return;
  timelineDragMode = null;
  captureEl.classList.remove("dragging");
  try {
    captureEl.releasePointerCapture(ev.pointerId);
  } catch {}
}

[
  [timelineHandleA, "a"],
  [timelineHandleB, "b"],
  [liveTimelineSelection, "range"],
].forEach(([el, mode]) => {
  if (!el) return;
  el.addEventListener("pointerdown", (ev) => startTimelineDrag(mode, ev, el));
  el.addEventListener("pointermove", moveTimelineDrag);
  el.addEventListener("pointerup", (ev) => endTimelineDrag(ev, el));
  el.addEventListener("pointercancel", (ev) => endTimelineDrag(ev, el));
});

function applyTypedRange(seekToStart = true) {
  const dur = Number.isFinite(liveVideo.duration) && liveVideo.duration > 0 ? liveVideo.duration : 0;
  if (!dur) return;
  const parsedA = parseTimeInput(liveTimeStartInput?.value);
  const parsedB = parseTimeInput(liveTimeEndInput?.value);
  if (Number.isFinite(parsedA)) {
    liveRangeStartSec = Math.max(0, Math.min(parsedA, dur - 0.3));
  }
  if (Number.isFinite(parsedB)) {
    liveRangeEndSec = Math.max(liveRangeStartSec + 0.3, Math.min(parsedB, dur));
  }
  if (seekToStart) {
    liveVideo.currentTime = liveRangeStartSec;
  }
  updateLiveTimelineUI();
}

btnApplyRange?.addEventListener("click", () => applyTypedRange(true));
[liveTimeStartInput, liveTimeEndInput].forEach((inp) => {
  inp?.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter") {
      ev.preventDefault();
      applyTypedRange(true);
    }
  });
});

btnAnalyzeRange?.addEventListener("click", () => {
  applyTypedRange(false);
  if (!btnLiveStart.disabled) btnLiveStart.click();
});

function initLiveTimelineRange() {
  if (Number.isFinite(liveVideo.duration) && liveVideo.duration > 0) {
    if (!liveRangeEndSec || liveRangeEndSec > liveVideo.duration) {
      liveRangeStartSec = 0;
      liveRangeEndSec = liveVideo.duration;
    }
  }
  updateLiveTimelineUI();
}

liveVideo.addEventListener("loadedmetadata", () => {
  if (Number.isFinite(liveVideo.duration) && liveVideo.duration > 0) {
    liveRangeStartSec = 0;
    liveRangeEndSec = liveVideo.duration;
  }
  updateLiveTimelineUI();
  drawPoseOverlay([]);
});
liveVideo.addEventListener("durationchange", initLiveTimelineRange);
liveVideo.addEventListener("canplay", initLiveTimelineRange);

liveVideo.addEventListener("timeupdate", () => {
  const dur = Number.isFinite(liveVideo.duration) && liveVideo.duration > 0 ? liveVideo.duration : 0;
  if (dur > 0 && liveTimelinePlayhead) {
    liveTimelinePlayhead.style.left = `${Math.max(0, Math.min(100, (liveVideo.currentTime / dur) * 100)).toFixed(2)}%`;
  }
  if (!liveRunning && (livePaths[0].length || livePaths[1].length)) {
    drawPoseOverlay([]);
  }
});

liveVideo.addEventListener("seeked", () => {
  if (!liveRunning && (livePaths[0].length || livePaths[1].length || liveAnchors[0] || liveAnchors[1])) {
    drawPoseOverlay([]);
  }
});

liveTimelineTrack?.addEventListener("click", (ev) => {
  if (ev.target === timelineHandleA || ev.target === timelineHandleB || ev.target === liveTimelineSelection) return;
  const dur = Number.isFinite(liveVideo.duration) && liveVideo.duration > 0 ? liveVideo.duration : 0;
  if (!dur || liveVideo.srcObject) return;
  liveVideo.currentTime = trackClientXToSec(ev.clientX);
  updateLiveTimelineUI();
});

liveRangeStartInput?.addEventListener("input", () => {
  const dur = liveVideo.duration || 0;
  if (!dur) return;
  const val = (Number(liveRangeStartInput.value) / 1000) * dur;
  liveRangeStartSec = Math.min(val, Math.max(0, liveRangeEndSec - 0.3));
  liveVideo.currentTime = liveRangeStartSec;
  updateLiveTimelineUI();
});

liveRangeEndInput?.addEventListener("input", () => {
  const dur = liveVideo.duration || 0;
  if (!dur) return;
  const val = (Number(liveRangeEndInput.value) / 1000) * dur;
  liveRangeEndSec = Math.max(val, Math.min(dur, liveRangeStartSec + 0.3));
  liveVideo.currentTime = liveRangeEndSec;
  updateLiveTimelineUI();
});

btnMarkStart?.addEventListener("click", () => {
  const dur = liveVideo.duration || 0;
  if (!dur) return;
  const cur = Math.max(0, Math.min(liveVideo.currentTime || 0, Math.max(0, dur - 0.3)));
  liveRangeStartSec = cur;
  if (liveRangeEndSec <= liveRangeStartSec + 0.3) {
    liveRangeEndSec = dur;
  }
  updateLiveTimelineUI();
});

btnMarkEnd?.addEventListener("click", () => {
  const dur = liveVideo.duration || 0;
  if (!dur) return;
  const cur = Math.max(0.3, Math.min(liveVideo.currentTime || dur, dur));
  liveRangeEndSec = cur;
  if (liveRangeStartSec >= liveRangeEndSec - 0.3) {
    liveRangeStartSec = 0;
  }
  updateLiveTimelineUI();
});

btnRangeReset?.addEventListener("click", () => {
  const dur = liveVideo.duration || 0;
  if (!dur) return;
  liveRangeStartSec = 0;
  liveRangeEndSec = dur;
  updateLiveTimelineUI();
});

async function ensurePoseLandmarker() {
  if (poseLandmarker) return poseLandmarker;
  liveStatusText.textContent = "정밀 AI 자세 인식 모델(Full) 로딩 중... (최초 1회 약 3~6초 소요)";
  const visionMod = await import("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14");
  const fileset = await visionMod.FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
  );
  const fullUrl =
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task";
  const liteUrl =
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task";
  const commonOpts = {
    runningMode: "VIDEO",
    numPoses: 6,
    minPoseDetectionConfidence: 0.35,
    minPosePresenceConfidence: 0.35,
    minTrackingConfidence: 0.35,
  };
  try {
    poseLandmarker = await visionMod.PoseLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: fullUrl, delegate: "GPU" },
      ...commonOpts,
    });
  } catch {
    poseLandmarker = await visionMod.PoseLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: liteUrl, delegate: "GPU" },
      ...commonOpts,
    });
  }
  return poseLandmarker;
}

function loadLiveVideoSource(url, label) {
  if (typeof stopCamera === "function") stopCamera(true);
  liveRunning = false;
  liveRows = [];
  liveBaseComL = null;
  liveBaseComF = null;
  resetLiveRoles();
  liveVideo.srcObject = null;
  liveVideo.src = url;
  liveVideo.controls = true;
  liveVideo.load();
  btnLiveStart.disabled = false;
  btnLiveExportCsv.disabled = true;
  if (btnLiveExportVideo) btnLiveExportVideo.disabled = true;
  liveProgressFill.style.width = "0%";
  liveFrameReadout.textContent = "분석 프레임: 0";
  closeYouTubeEmbed();
  stopScreenCapture(true);
  liveStatusText.textContent = `영상 준비 완료: ${label} — [AI 포즈 분석 시작] 버튼을 눌러 실행하세요.`;
}

const youtubeEmbedBox = document.getElementById("youtube-embed-box");
const youtubeIframe = document.getElementById("youtube-iframe");
const btnYtCapture = document.getElementById("btn-yt-capture");
const btnYtClose = document.getElementById("btn-yt-close");
let screenCaptureStream = null;

function extractYouTubeVideoId(parsed) {
  const host = parsed.hostname.toLowerCase().replace(/^www\./, "").replace(/^m\./, "");
  let id = "";
  if (host === "youtu.be") {
    id = parsed.pathname.split("/").filter(Boolean)[0] || "";
  } else if (host === "youtube.com" || host === "youtube-nocookie.com") {
    if (parsed.pathname === "/watch") {
      id = parsed.searchParams.get("v") || "";
    } else {
      const m = parsed.pathname.match(/^\/(shorts|embed|live|v)\/([a-zA-Z0-9_-]{6,})/);
      if (m) id = m[2];
    }
  }
  return /^[a-zA-Z0-9_-]{6,20}$/.test(id) ? id : "";
}

function closeYouTubeEmbed() {
  if (youtubeIframe) youtubeIframe.src = "";
  youtubeEmbedBox?.classList.add("hidden");
}

function stopScreenCapture(silent = false) {
  if (screenCaptureStream) {
    screenCaptureStream.getTracks().forEach((t) => t.stop());
    screenCaptureStream = null;
    if (liveVideo.srcObject) liveVideo.srcObject = null;
    if (!silent) {
      liveStatusText.textContent = "유튜브 화면 캡처 연결이 종료되었습니다.";
    }
  }
}

btnYtClose?.addEventListener("click", () => {
  closeYouTubeEmbed();
  stopScreenCapture(true);
  liveStatusText.textContent = "유튜브 플레이어를 닫았습니다. 다른 영상 파일이나 링크를 선택해 주세요.";
});

btnYtCapture?.addEventListener("click", async () => {
  if (!navigator.mediaDevices || typeof navigator.mediaDevices.getDisplayMedia !== "function") {
    liveStatusText.textContent =
      "현재 브라우저(모바일 등)에서는 화면 캡처 API를 지원하지 않습니다. PC Chrome/Edge에서 이용하거나 MP4 파일을 업로드해 주세요.";
    return;
  }
  try {
    if (typeof stopCamera === "function") stopCamera(true);
    stopScreenCapture(true);
    const stream = await navigator.mediaDevices.getDisplayMedia({
      video: { frameRate: { ideal: 30, max: 30 } },
      audio: false,
      preferCurrentTab: true,
    });
    screenCaptureStream = stream;
    const videoTrack = stream.getVideoTracks()[0];
    if (videoTrack) {
      videoTrack.addEventListener("ended", () => {
        if (liveRunning) {
          btnLiveStop.click();
        }
        stopScreenCapture(false);
      });
    }
    if (liveObjectUrl) {
      URL.revokeObjectURL(liveObjectUrl);
      liveObjectUrl = null;
    }
    liveVideo.removeAttribute("src");
    liveVideo.srcObject = stream;
    liveVideo.controls = false;
    await liveVideo.play();
    btnLiveStart.disabled = false;
    liveStatusText.textContent =
      "유튜브 화면 캡처 연결 완료! 위 유튜브 영상을 재생한 뒤 [AI 포즈 분석 시작] 버튼을 누르고, 분석이 끝나면 [중지]를 눌러 코칭·심판 해설을 생성하세요.";
  } catch (err) {
    liveStatusText.textContent = `화면 캡처 연결 취소 또는 오류: ${err.message}`;
  }
});

function normalizeMediaUrl(rawInput, kind = "video") {
  let trimmed = (rawInput || "").trim();
  if (!trimmed) {
    return { error: "링크 주소(URL)를 입력해 주세요." };
  }

  // Allow relative local URLs (e.g. ./waltz_sample.mp4)
  if (trimmed.startsWith("./") || trimmed.startsWith("/")) {
    return { url: trimmed, converted: false, label: trimmed };
  }

  // Auto-prepend https:// when user pastes bare domain (e.g. youtu.be/... or www.youtube.com/...)
  if (!/^https?:\/\//i.test(trimmed) && /^[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}(\/|$)/.test(trimmed)) {
    trimmed = `https://${trimmed}`;
  }

  let parsed;
  try {
    parsed = new URL(trimmed);
  } catch {
    return { error: "올바른 URL 형식이 아닙니다. https:// 로 시작하는 주소를 입력해 주세요." };
  }

  const host = parsed.hostname.toLowerCase();
  if (kind === "video" && (host.includes("youtube.com") || host === "youtu.be" || host.includes("youtube-nocookie.com"))) {
    const ytId = extractYouTubeVideoId(parsed);
    if (!ytId) {
      return {
        error: "유튜브 영상 ID를 찾을 수 없습니다. (예: https://www.youtube.com/watch?v=... 또는 https://youtu.be/...)",
      };
    }
    return {
      kind: "youtube",
      videoId: ytId,
      embedUrl: `https://www.youtube.com/embed/${ytId}?rel=0`,
      url: parsed.toString(),
      converted: true,
      label: `YouTube (${ytId})`,
    };
  }

  // GitHub blob -> raw.githubusercontent.com (supports CORS directly)
  const ghBlob = trimmed.match(/^https?:\/\/github\.com\/([^/]+)\/([^/]+)\/blob\/(.+)$/i);
  if (ghBlob) {
    const rawUrl = `https://raw.githubusercontent.com/${ghBlob[1]}/${ghBlob[2]}/${ghBlob[3]}`;
    return { url: rawUrl, converted: true, label: `GitHub Raw (${ghBlob[2]})` };
  }

  // Google Sheets -> CSV export URL
  const sheetsMatch = trimmed.match(/docs\.google\.com\/spreadsheets\/d\/([a-zA-Z0-9_-]+)/);
  if (sheetsMatch && kind === "csv") {
    const gidMatch = trimmed.match(/[#&?]gid=(\d+)/);
    const gidParam = gidMatch ? `&gid=${gidMatch[1]}` : "";
    const exportUrl = `https://docs.google.com/spreadsheets/d/${sheetsMatch[1]}/export?format=csv${gidParam}`;
    return { url: exportUrl, converted: true, label: `Google Sheets (${sheetsMatch[1].slice(0, 8)}...)` };
  }

  // Google Drive file share URL -> direct download URL
  const driveMatch =
    trimmed.match(/drive\.google\.com\/file\/d\/([a-zA-Z0-9_-]+)/) ||
    trimmed.match(/drive\.google\.com\/open\?id=([a-zA-Z0-9_-]+)/);
  if (driveMatch) {
    const directUrl = `https://drive.google.com/uc?export=download&id=${driveMatch[1]}`;
    return { url: directUrl, converted: true, label: `Google Drive (${driveMatch[1].slice(0, 8)}...)` };
  }

  // Dropbox share link -> direct raw/dl stream
  if (host.includes("dropbox.com")) {
    parsed.searchParams.delete("dl");
    if (kind === "video") parsed.searchParams.set("raw", "1");
    else parsed.searchParams.set("dl", "1");
    return { url: parsed.toString(), converted: true, label: `Dropbox (${parsed.pathname.split("/").pop() || "file"})` };
  }

  const tail = parsed.pathname.split("/").filter(Boolean).pop() || host;
  return { url: parsed.toString(), converted: false, label: decodeURIComponent(tail) };
}

function loadLiveVideoFromUrl(rawUrl) {
  const res = normalizeMediaUrl(rawUrl, "video");
  if (res.error) {
    liveStatusText.textContent = `안내: ${res.error}`;
    return;
  }

  // YouTube embed mode + tab/screen capture workflow
  if (res.kind === "youtube") {
    if (typeof stopCamera === "function") stopCamera(true);
    stopScreenCapture(true);
    if (liveObjectUrl) {
      URL.revokeObjectURL(liveObjectUrl);
      liveObjectUrl = null;
    }
    liveRunning = false;
    liveRows = [];
    liveBaseComL = null;
    liveBaseComF = null;
    resetLiveRoles();
    liveVideo.srcObject = null;
    liveVideo.removeAttribute("src");
    liveVideo.load();
    btnLiveStart.disabled = true;
    btnLiveExportCsv.disabled = true;
    if (btnLiveExportVideo) btnLiveExportVideo.disabled = true;
    liveProgressFill.style.width = "0%";
    liveFrameReadout.textContent = "분석 프레임: 0";

    if (youtubeIframe) youtubeIframe.src = res.embedUrl;
    youtubeEmbedBox?.classList.remove("hidden");
    liveStatusText.textContent = `유튜브 영상 연결 완료 (${res.label}): 내장 플레이어에서 재생할 수 있으며, [유튜브 화면 캡처로 AI 분석 연결] 버튼을 누르면 실시간 스켈레톤·코칭·심판 해설 분석을 실행할 수 있습니다.`;
    return;
  }

  closeYouTubeEmbed();
  stopScreenCapture(true);
  if (liveObjectUrl) {
    URL.revokeObjectURL(liveObjectUrl);
    liveObjectUrl = null;
  }
  const resolvedUrl = new URL(res.url, window.location.href);
  if (resolvedUrl.origin !== window.location.origin) {
    liveVideo.crossOrigin = "anonymous";
  } else {
    liveVideo.removeAttribute("crossorigin");
  }
  liveStatusText.textContent = `링크 연결 중: ${res.label} ...`;
  btnLiveStart.disabled = true;

  const onLoaded = () => {
    cleanup();
    btnLiveStart.disabled = false;
    liveStatusText.textContent = `링크 영상 연결 완료: ${res.label}${res.converted ? " (자동 변환)" : ""} — [AI 포즈 분석 시작] 버튼을 눌러 실행하세요.`;
  };
  const onError = () => {
    cleanup();
    btnLiveStart.disabled = true;
    liveStatusText.textContent =
      "링크 영상을 불러오지 못했습니다. 해당 주소가 직접 재생 가능한 MP4/WebM 파일이고 CORS(Access-Control-Allow-Origin)를 허용하는지 확인하거나, 로컬 파일로 업로드해 주세요.";
  };
  const cleanup = () => {
    liveVideo.removeEventListener("loadeddata", onLoaded);
    liveVideo.removeEventListener("error", onError);
  };

  liveVideo.addEventListener("loadeddata", onLoaded, { once: true });
  liveVideo.addEventListener("error", onError, { once: true });
  if (typeof stopCamera === "function") stopCamera(true);
  liveRunning = false;
  liveRows = [];
  liveBaseComL = null;
  liveBaseComF = null;
  resetLiveRoles();
  liveVideo.srcObject = null;
  liveVideo.controls = true;
  liveVideo.src = res.url;
  liveVideo.load();
  btnLiveExportCsv.disabled = true;
  if (btnLiveExportVideo) btnLiveExportVideo.disabled = true;
  liveProgressFill.style.width = "0%";
  liveFrameReadout.textContent = "분석 프레임: 0";
}

btnLivePick.addEventListener("click", () => liveVideoInput.click());
liveVideoInput.addEventListener("change", () => {
  const file = liveVideoInput.files?.[0];
  if (!file) return;
  if (liveObjectUrl) URL.revokeObjectURL(liveObjectUrl);
  liveObjectUrl = URL.createObjectURL(file);
  loadLiveVideoSource(liveObjectUrl, file.name);
});

const liveUrlInput = document.getElementById("live-url-input");
document.getElementById("btn-live-load-url")?.addEventListener("click", () => {
  loadLiveVideoFromUrl(liveUrlInput?.value || "");
});
liveUrlInput?.addEventListener("keydown", (e) => {
  if (e.key === "Enter") {
    e.preventDefault();
    loadLiveVideoFromUrl(liveUrlInput.value);
  }
});
document.getElementById("btn-live-fill-sample-url")?.addEventListener("click", () => {
  const sampleUrl = new URL("./waltz_sample.mp4", window.location.href).href;
  if (liveUrlInput) liveUrlInput.value = sampleUrl;
  loadLiveVideoFromUrl(sampleUrl);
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

// ============================================================================
// Camera & Video Recording (Webcam/Mobile + Skeleton Overlay Export)
// ============================================================================
const btnCamToggle = document.getElementById("btn-cam-toggle");
const btnRecStart = document.getElementById("btn-rec-start");
const btnRecStop = document.getElementById("btn-rec-stop");
const btnCamFlip = document.getElementById("btn-cam-flip");
const btnRecDownload = document.getElementById("btn-rec-download");
const chkRecAudio = document.getElementById("chk-rec-audio");
const recBadge = document.getElementById("rec-badge");
const recTimerEl = document.getElementById("rec-timer");
const chkRecordOverlay = document.getElementById("chk-record-overlay");
const btnLiveExportVideo = document.getElementById("btn-live-export-video");

let camStream = null;
let camFacingMode = "environment";
let camRecorder = null;
let camChunks = [];
let camRecTimerId = null;
let camRecStartedAt = 0;
let lastRawRecordedBlob = null;
let lastRawRecordedExt = "webm";

let overlayRecordCanvas = null;
let overlayRecorder = null;
let overlayChunks = [];
let lastOverlayBlob = null;
let lastOverlayExt = "webm";

function pickSupportedRecorderMime(withAudio = true) {
  if (typeof MediaRecorder === "undefined") return "";
  const candidates = withAudio
    ? [
        "video/mp4;codecs=avc1.42E01E,mp4a.40.2",
        "video/webm;codecs=vp9,opus",
        "video/webm;codecs=vp8,opus",
        "video/webm",
        "video/mp4",
      ]
    : [
        "video/mp4;codecs=avc1.42E01E",
        "video/webm;codecs=vp9",
        "video/webm;codecs=vp8",
        "video/webm",
        "video/mp4",
      ];
  for (const mime of candidates) {
    if (MediaRecorder.isTypeSupported(mime)) return mime;
  }
  return "";
}

function formatRecDuration(ms) {
  const totalSec = Math.max(0, Math.floor(ms / 1000));
  const mm = String(Math.floor(totalSec / 60)).padStart(2, "0");
  const ss = String(totalSec % 60).padStart(2, "0");
  return `${mm}:${ss}`;
}

function updateRecTimerUI(isRecording, elapsedMs = 0) {
  if (!recBadge || !recTimerEl) return;
  recBadge.classList.toggle("active", isRecording);
  recTimerEl.textContent = isRecording ? `REC ${formatRecDuration(elapsedMs)}` : `대기 ${formatRecDuration(elapsedMs)}`;
}

function stopCamera(silent = false) {
  if (camRecorder && camRecorder.state !== "inactive") {
    try {
      camRecorder.stop();
    } catch {
      // ignore
    }
  }
  if (camRecTimerId) {
    clearInterval(camRecTimerId);
    camRecTimerId = null;
  }
  if (camStream) {
    camStream.getTracks().forEach((t) => t.stop());
    camStream = null;
  }
  if (liveVideo.srcObject) {
    liveVideo.srcObject = null;
  }
  if (btnCamToggle) {
    btnCamToggle.textContent = "카메라 켜기 (웹캠·모바일)";
    btnCamToggle.classList.remove("active");
  }
  if (btnRecStart) btnRecStart.disabled = true;
  if (btnRecStop) btnRecStop.disabled = true;
  if (btnCamFlip) btnCamFlip.disabled = true;
  updateRecTimerUI(false, 0);
  if (!silent) {
    liveStatusText.textContent = "카메라가 종료되었습니다.";
  }
}

async function startCamera() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    liveStatusText.textContent = "오류: 현재 브라우저는 카메라 접근(getUserMedia)을 지원하지 않습니다. HTTPS(Vercel) 또는 localhost 환경에서 실행해 주세요.";
    return;
  }
  stopCamera(true);
  liveRunning = false;
  const ctx = liveCanvas.getContext("2d");
  ctx.clearRect(0, 0, liveCanvas.width, liveCanvas.height);

  const wantAudio = Boolean(chkRecAudio?.checked);
  const videoConstraints = {
    facingMode: { ideal: camFacingMode },
    width: { ideal: 1280 },
    height: { ideal: 720 },
  };

  try {
    camStream = await navigator.mediaDevices.getUserMedia({ video: videoConstraints, audio: wantAudio });
  } catch (err) {
    // Fallback to video-only if microphone permission or device failed
    if (wantAudio) {
      try {
        camStream = await navigator.mediaDevices.getUserMedia({ video: videoConstraints, audio: false });
        liveStatusText.textContent = "안내: 마이크 접근이 불가해 영상 전용으로 카메라를 연결했습니다.";
      } catch (err2) {
        liveStatusText.textContent = `카메라 연결 실패: ${err2.message} (브라우저 카메라 권한 허용 여부를 확인해 주세요.)`;
        return;
      }
    } else {
      liveStatusText.textContent = `카메라 연결 실패: ${err.message} (브라우저 카메라 권한 허용 여부를 확인해 주세요.)`;
      return;
    }
  }

  liveVideo.controls = false;
  liveVideo.src = "";
  liveVideo.srcObject = camStream;
  liveVideo.muted = true;
  await liveVideo.play().catch(() => {});

  btnCamToggle.textContent = "카메라 끄기";
  btnCamToggle.classList.add("active");
  btnRecStart.disabled = false;
  btnRecStop.disabled = true;
  btnCamFlip.disabled = false;
  btnLiveStart.disabled = true;
  updateRecTimerUI(false, 0);
  liveStatusText.textContent = "카메라 준비 완료: [● 녹화 시작] 버튼을 눌러 댄스 영상을 녹화하세요.";
}

function startCameraRecording() {
  if (!camStream) return;
  if (typeof MediaRecorder === "undefined") {
    liveStatusText.textContent = "오류: 현재 브라우저는 MediaRecorder 동영상 녹화를 지원하지 않습니다.";
    return;
  }
  const hasAudio = camStream.getAudioTracks().length > 0;
  const mimeType = pickSupportedRecorderMime(hasAudio);
  const options = mimeType ? { mimeType } : {};

  try {
    camChunks = [];
    camRecorder = new MediaRecorder(camStream, options);
  } catch (err) {
    liveStatusText.textContent = `녹화 초기화 실패: ${err.message}`;
    return;
  }

  lastRawRecordedExt = (camRecorder.mimeType || mimeType || "").includes("mp4") ? "mp4" : "webm";
  camRecorder.ondataavailable = (ev) => {
    if (ev.data && ev.data.size > 0) camChunks.push(ev.data);
  };
  camRecorder.onstop = () => {
    if (camRecTimerId) {
      clearInterval(camRecTimerId);
      camRecTimerId = null;
    }
    const elapsed = Date.now() - camRecStartedAt;
    updateRecTimerUI(false, elapsed);

    if (!camChunks.length) return;
    const blobType = camRecorder.mimeType || (lastRawRecordedExt === "mp4" ? "video/mp4" : "video/webm");
    lastRawRecordedBlob = new Blob(camChunks, { type: blobType });
    if (btnRecDownload) btnRecDownload.disabled = false;

    // Stop camera & load recorded clip directly into the AI Pose Analyzer
    stopCamera(true);
    if (liveObjectUrl) URL.revokeObjectURL(liveObjectUrl);
    liveObjectUrl = URL.createObjectURL(lastRawRecordedBlob);
    const sizeKb = (lastRawRecordedBlob.size / 1024).toFixed(0);
    loadLiveVideoSource(liveObjectUrl, `카메라 녹화본 (${formatRecDuration(elapsed)}, ${sizeKb}KB)`);
    liveStatusText.textContent =
      `녹화 완료 (${formatRecDuration(elapsed)}, ${sizeKb}KB)! 바로 [AI 포즈 분석 시작]을 누르거나 [녹화 원본 저장]으로 다운로드하세요.`;
  };

  camRecorder.start(250);
  camRecStartedAt = Date.now();
  btnRecStart.disabled = true;
  btnRecStop.disabled = false;
  btnCamFlip.disabled = true;
  updateRecTimerUI(true, 0);
  camRecTimerId = setInterval(() => {
    updateRecTimerUI(true, Date.now() - camRecStartedAt);
  }, 250);
  liveStatusText.textContent = "동영상 녹화 진행 중... 완료 시 [■ 녹화 중지] 버튼을 눌러주세요.";
}

function stopCameraRecording() {
  if (camRecorder && camRecorder.state === "recording") {
    btnRecStop.disabled = true;
    camRecorder.stop();
  }
}

btnCamToggle?.addEventListener("click", () => {
  if (camStream) stopCamera(false);
  else startCamera();
});

document.getElementById("btn-demo-go-record")?.addEventListener("click", () => {
  document.getElementById("tab-btn-live")?.click();
  document.getElementById("live-video-card")?.scrollIntoView({ behavior: "smooth", block: "center" });
});

btnRecStart?.addEventListener("click", startCameraRecording);
btnRecStop?.addEventListener("click", stopCameraRecording);

btnCamFlip?.addEventListener("click", async () => {
  camFacingMode = camFacingMode === "environment" ? "user" : "environment";
  if (camStream) await startCamera();
});

btnRecDownload?.addEventListener("click", () => {
  if (!lastRawRecordedBlob) return;
  const ts = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
  const a = document.createElement("a");
  a.href = URL.createObjectURL(lastRawRecordedBlob);
  a.download = `dancesport_recorded_${ts}.${lastRawRecordedExt}`;
  a.click();
});

// Skeleton Overlay Analysis Video Recorder Helpers
function startOverlayRecording() {
  lastOverlayBlob = null;
  if (btnLiveExportVideo) btnLiveExportVideo.disabled = true;
  if (!chkRecordOverlay?.checked || typeof MediaRecorder === "undefined") return;

  const vw = liveVideo.videoWidth || 1280;
  const vh = liveVideo.videoHeight || 720;
  const scale = vw > 1280 ? 1280 / vw : 1;
  overlayRecordCanvas = document.createElement("canvas");
  overlayRecordCanvas.width = Math.round(vw * scale);
  overlayRecordCanvas.height = Math.round(vh * scale);

  try {
    const stream = overlayRecordCanvas.captureStream(30);
    const mimeType = pickSupportedRecorderMime(false);
    overlayChunks = [];
    overlayRecorder = new MediaRecorder(stream, mimeType ? { mimeType } : {});
    lastOverlayExt = (overlayRecorder.mimeType || mimeType || "").includes("mp4") ? "mp4" : "webm";
    overlayRecorder.ondataavailable = (ev) => {
      if (ev.data && ev.data.size > 0) overlayChunks.push(ev.data);
    };
    overlayRecorder.onstop = () => {
      if (!overlayChunks.length) return;
      const bType = overlayRecorder.mimeType || (lastOverlayExt === "mp4" ? "video/mp4" : "video/webm");
      lastOverlayBlob = new Blob(overlayChunks, { type: bType });
      if (btnLiveExportVideo) btnLiveExportVideo.disabled = false;
    };
    overlayRecorder.start(250);
  } catch {
    overlayRecorder = null;
    overlayRecordCanvas = null;
  }
}

function drawCompositeOverlayFrame(frameCount, timeSec, stabScore) {
  if (!overlayRecordCanvas || !overlayRecorder || overlayRecorder.state !== "recording") return;
  const ctx = overlayRecordCanvas.getContext("2d");
  const w = overlayRecordCanvas.width;
  const h = overlayRecordCanvas.height;
  ctx.drawImage(liveVideo, 0, 0, w, h);
  ctx.drawImage(liveCanvas, 0, 0, w, h);

  // Subtle broadcast HUD stamp on recorded analysis video
  ctx.fillStyle = "rgba(18, 22, 28, 0.72)";
  ctx.fillRect(14, 14, 330, 32);
  ctx.fillStyle = "#f8fafc";
  ctx.font = '600 13px "JetBrains Mono", monospace';
  const scoreTxt = Number.isFinite(stabScore) ? `Score ${stabScore.toFixed(1)}` : "Score --";
  ctx.fillText(`DANCESPORT AI  |  F:${frameCount}  ${timeSec.toFixed(2)}s  |  ${scoreTxt}`, 24, 34);
}

function stopOverlayRecording() {
  if (overlayRecorder && overlayRecorder.state === "recording") {
    try {
      overlayRecorder.stop();
    } catch {
      // ignore
    }
  }
}

btnLiveExportVideo?.addEventListener("click", () => {
  if (!lastOverlayBlob) return;
  const ts = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
  const a = document.createElement("a");
  a.href = URL.createObjectURL(lastOverlayBlob);
  a.download = `dancesport_skeleton_analysis_${ts}.${lastOverlayExt}`;
  a.click();
});

btnLiveUseSample.addEventListener("click", () => {
  loadLiveVideoSource("./waltz_sample.mp4", "waltz_sample.mp4 (내장 샘플)");
});

btnLiveStart.addEventListener("click", async () => {
  try {
    if (camStream) stopCamera(true);
    livePickSlot = null;
    livePickZone = null;
    updateTargetHintUI();
    btnLiveStart.disabled = true;
    btnLiveStop.disabled = false;
    btnLiveExportCsv.disabled = true;
    if (btnLiveExportVideo) btnLiveExportVideo.disabled = true;
    liveRows = [];
    liveTrailPts = [[], []];
    liveBaseComL = null;
    liveBaseComF = null;
    livePickSlot = null;
    livePathPickSlot = null;
    updateTargetHintUI();
    resetLiveRoles();

    const landmarker = await ensurePoseLandmarker();
    const isLiveStream = Boolean(liveVideo.srcObject);
    const dur = Number.isFinite(liveVideo.duration) && liveVideo.duration > 0 ? liveVideo.duration : 0;
    const startSec = !isLiveStream && dur > 0 ? Math.max(0, Math.min(liveRangeStartSec, dur)) : 0;
    const endSec = !isLiveStream && dur > 0 ? Math.max(startSec + 0.2, Math.min(liveRangeEndSec || dur, dur)) : 0;
    const initAspect = (liveVideo.videoWidth || 16) / (liveVideo.videoHeight || 9);

    // Seed movement path (동선 정밀추적) if recorded, else 1-point anchor
    [0, 1].forEach((idx) => {
      if (livePaths[idx]?.length > 0) {
        liveTracker.seedPath(idx, livePaths[idx], initAspect);
      } else if (liveAnchors[idx]) {
        const pt = liveAnchors[idx];
        liveTracker.seedAnchor(idx, pt.x, pt.y, initAspect, startSec, pt.color ?? null);
      }
    });

    liveRunning = true;
    if (!isLiveStream) {
      liveVideo.currentTime = startSec;
    }
    await liveVideo.play();
    startOverlayRecording();
    const rangeTag = !isLiveStream && dur > 0 ? ` (${formatMmSs(startSec)} ~ ${formatMmSs(endSec)})` : "";
    liveStatusText.textContent = isLiveStream
      ? "유튜브 화면 캡처 실시간 AI 포즈 분석 진행 중... (종료 시 [중지] 버튼을 눌러 코칭·심판 해설을 생성하세요)"
      : chkRecordOverlay?.checked
      ? `선택 구간${rangeTag} 실시간 AI 분석 + 영상 녹화 진행 중...`
      : `선택 구간${rangeTag} 실시간 AI 분석 진행 중...`;

    const streamStartPerfMs = performance.now();
    let lastTimestampMs = -1;
    const step = () => {
      if (!liveRunning) return;
      const streamEnded =
        isLiveStream &&
        (!liveVideo.srcObject ||
          liveVideo.srcObject.getVideoTracks().every((t) => t.readyState === "ended"));
      const reachedRangeEnd = !isLiveStream && endSec > 0 && liveVideo.currentTime >= endSec;
      if (reachedRangeEnd && !liveVideo.paused) {
        liveVideo.pause();
      }
      if (streamEnded || reachedRangeEnd || (!isLiveStream && (liveVideo.ended || liveVideo.paused))) {
        liveRunning = false;
        stopOverlayRecording();
        btnLiveStart.disabled = false;
        btnLiveStop.disabled = true;
        btnLiveExportCsv.disabled = liveRows.length === 0;
        liveProgressFill.style.width = "100%";
        liveStatusText.textContent = chkRecordOverlay?.checked
          ? `구간 분석${rangeTag} 및 영상 녹화 완료: 총 ${liveRows.length} 프레임 (상단 [분석 영상 저장] · [분석 CSV 다운로드] 및 아래 심판 해설 나레이션 이용 가능)`
          : `구간 분석${rangeTag} 완료: 총 ${liveRows.length} 프레임 생체역학 지표 추출 완료`;
        renderFeedbackList(document.getElementById("live-feedback-list"), buildCoachingFeedback(liveRows));
        if (typeof liveAnalysisCorner !== "undefined") liveAnalysisCorner.update(liveRows);
        return;
      }

      const curTimeSec = isLiveStream
        ? (performance.now() - streamStartPerfMs) / 1000
        : liveVideo.currentTime;
      const nowMs = Math.round(curTimeSec * 1000);
      const shouldSample = isLiveStream ? nowMs - lastTimestampMs >= 33 : nowMs > lastTimestampMs;
      if (shouldSample && liveVideo.readyState >= 2) {
        lastTimestampMs = nowMs;
        const result = landmarker.detectForVideo(liveVideo, performance.now());
        const aspect = (liveVideo.videoWidth || 16) / (liveVideo.videoHeight || 9);
        const detected = result.landmarks || [];
        const poses = liveTracker.assign(detected, curTimeSec, aspect, torsoColors(detected));
        liveLastPoses = poses;
        drawPoseOverlay(poses);

        const bL = poses[0] ? extractMediaPipeBiomech(poses[0], liveBaseComL, aspect) : null;
        const bF = poses[1] ? extractMediaPipeBiomech(poses[1], liveBaseComF, aspect) : null;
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
          time_sec: Number(curTimeSec.toFixed(3)),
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

        if (btnLiveSwap) btnLiveSwap.disabled = false;
        drawCompositeOverlayFrame(liveRows.length, curTimeSec, stab);

        liveFrameReadout.textContent = `분석 프레임: ${liveRows.length} (${curTimeSec.toFixed(2)}s)`;
        if (!isLiveStream && endSec > startSec) {
          const pct = Math.max(0, Math.min(100, ((curTimeSec - startSec) / (endSec - startSec)) * 100));
          liveProgressFill.style.width = `${pct.toFixed(1)}%`;
        }
        if (liveRows.length % 2 === 0) redrawLiveCharts();
      }
      requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  } catch (err) {
    liveRunning = false;
    stopOverlayRecording();
    btnLiveStart.disabled = false;
    btnLiveStop.disabled = true;
    liveStatusText.textContent = `오류: ${err.message}`;
  }
});

btnLiveStop.addEventListener("click", () => {
  liveRunning = false;
  stopOverlayRecording();
  if (!liveVideo.srcObject) liveVideo.pause();
  btnLiveStart.disabled = false;
  btnLiveStop.disabled = true;
  btnLiveExportCsv.disabled = liveRows.length === 0;
  liveStatusText.textContent = `분석 중지 및 완료 (${liveRows.length} 프레임 수집됨 — 아래 AI 코칭 요약·심판 해설 나레이션 및 CSV 다운로드 이용 가능)`;
  if (liveRows.length) {
    redrawLiveCharts();
    renderFeedbackList(document.getElementById("live-feedback-list"), buildCoachingFeedback(liveRows));
    if (typeof liveAnalysisCorner !== "undefined") liveAnalysisCorner.update(liveRows);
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

function handleCsvText(csvText, sourceLabel) {
  const csvStatusText = document.getElementById("csv-status-text");
  csvRows = parseCSV(String(csvText || ""));
  if (!csvRows.length) {
    if (csvStatusText) {
      csvStatusText.textContent = "오류: CSV 데이터가 비어 있거나 올바른 생체역학 CSV 형식이 아닙니다.";
    }
    return;
  }
  document.getElementById("csv-meta-info").textContent = `${sourceLabel} · ${csvRows.length} 프레임`;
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
  if (csvStatusText) {
    csvStatusText.textContent = `불러오기 완료: ${sourceLabel} (${csvRows.length} 프레임 분석 완료)`;
  }
}

function handleCsvFile(file) {
  const reader = new FileReader();
  reader.onload = () => handleCsvText(reader.result, file.name);
  reader.readAsText(file, "utf-8");
}

async function loadCsvFromUrl(rawUrl) {
  const csvStatusText = document.getElementById("csv-status-text");
  const res = normalizeMediaUrl(rawUrl, "csv");
  if (res.error) {
    if (csvStatusText) csvStatusText.textContent = `안내: ${res.error}`;
    return;
  }
  if (csvStatusText) csvStatusText.textContent = `CSV 링크 불러오는 중: ${res.label} ...`;
  try {
    const resp = await fetch(res.url);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const text = await resp.text();
    if (/^\s*<!doctype html|^\s*<html/i.test(text)) {
      throw new Error("CSV 대신 HTML 페이지가 반환되었습니다. 공개(링크가 있는 모든 사용자) 권한 또는 Raw CSV 주소를 확인해 주세요.");
    }
    handleCsvText(text, `${res.label}${res.converted ? " (링크 자동변환)" : ""}`);
  } catch (err) {
    if (csvStatusText) {
      csvStatusText.textContent = `링크 불러오기 실패: ${err.message} (CORS 미허용 서버인 경우 CSV를 다운로드해 업로드해 주세요.)`;
    }
  }
}

document.getElementById("btn-csv-pick").addEventListener("click", () => csvFileInput.click());
csvFileInput.addEventListener("change", () => {
  if (csvFileInput.files?.[0]) handleCsvFile(csvFileInput.files[0]);
});

const csvUrlInput = document.getElementById("csv-url-input");
document.getElementById("btn-csv-load-url")?.addEventListener("click", () => {
  loadCsvFromUrl(csvUrlInput?.value || "");
});
csvUrlInput?.addEventListener("keydown", (e) => {
  if (e.key === "Enter") {
    e.preventDefault();
    loadCsvFromUrl(csvUrlInput.value);
  }
});
document.getElementById("btn-csv-fill-sample-url")?.addEventListener("click", () => {
  const sampleCsvUrl = new URL("./analysis_output/3_biomechanics.csv", window.location.href).href;
  if (csvUrlInput) csvUrlInput.value = sampleCsvUrl;
  loadCsvFromUrl(sampleCsvUrl);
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

// ============================================================================
// Video Segment Analysis Corner & Pro Dancesport Judge Audio Narration (TTS)
// ============================================================================
const DANCE_KO_NAMES = {
  Waltz: "왈츠",
  Tango: "탱고",
  Rumba: "룸바",
  ChaChaCha: "차차차",
};

function buildVideoSegments(rows) {
  if (!rows || rows.length < 4) return [];
  const phaseTitles = [
    "1구간 · 준비 및 로어링 진입",
    "2구간 · 스윙 드라이브 및 상승",
    "3구간 · 정점(Apex) 및 프레임 유지",
    "4구간 · 지연 하강 및 연결 마무리",
  ];
  const n = rows.length;
  const segs = [];
  for (let i = 0; i < 4; i++) {
    const startIdx = Math.floor((i * n) / 4);
    const endIdx = i === 3 ? n - 1 : Math.max(startIdx, Math.floor(((i + 1) * n) / 4) - 1);
    const slice = rows.slice(startIdx, endIdx + 1);
    const startSec = Number(slice[0]?.time_sec ?? 0);
    const endSec = Number(slice[slice.length - 1]?.time_sec ?? startSec);
    const stab = meanOf(validNums(slice, "frame_stability_score"));
    const lRiseVals = validNums(slice, "leader_rise_fall_pct");
    const deltaRise = lRiseVals.length >= 2 ? lRiseVals[lRiseVals.length - 1] - lRiseVals[0] : 0;
    const lTilt = meanOf(validNums(slice, "leader_shoulder_tilt_deg", true));
    const fTilt = meanOf(validNums(slice, "follower_shoulder_tilt_deg", true));
    const lSpine = meanOf(validNums(slice, "leader_spine_lean_deg"));
    const fSpine = meanOf(validNums(slice, "follower_spine_lean_deg"));
    const lKnee = meanOf(validNums(slice, "leader_avg_knee_deg"));
    const fKnee = meanOf(validNums(slice, "follower_avg_knee_deg"));
    const lElbow = meanOf(validNums(slice, "leader_avg_elbow_deg"));
    const syncDiff = meanOf(validNums(slice, "rise_sync_diff_pct"));

    const riseWord = deltaRise > 0.35 ? "상승(Rise)" : deltaRise < -0.35 ? "하강(Lowering)" : "수평 유지";
    const summary =
      `안정성 ${fmt(stab, 1)}점 · ${riseWord}(${deltaRise >= 0 ? "+" : ""}${deltaRise.toFixed(1)}%) · ` +
      `무릎 L:${fmt(lKnee, 0, "°")}/F:${fmt(fKnee, 0, "°")} · 동기화 오차 ${fmt(syncDiff, 2, "%")}`;

    segs.push({
      index: i,
      title: phaseTitles[i],
      startIdx,
      endIdx,
      startSec,
      endSec,
      stab,
      deltaRise,
      riseWord,
      lTilt,
      fTilt,
      lSpine,
      fSpine,
      lKnee,
      fKnee,
      lElbow,
      syncDiff,
      summary,
    });
  }
  return segs;
}

function buildJudgeNarrationScript(rows, segments, style = "judge", danceKey = "Waltz", coupleId = "C-001") {
  if (!rows.length || !segments.length) return [];
  const danceKo = DANCE_KO_NAMES[danceKey] || "댄스스포츠";
  const duration = Number(rows[rows.length - 1]?.time_sec ?? 0);
  const avgStab = meanOf(validNums(rows, "frame_stability_score"));
  const avgSync = meanOf(validNums(rows, "rise_sync_diff_pct"));
  const avgLTilt = meanOf(validNums(rows, "leader_shoulder_tilt_deg", true));
  const avgFTilt = meanOf(validNums(rows, "follower_shoulder_tilt_deg", true));
  const avgLElbow = meanOf(validNums(rows, "leader_avg_elbow_deg"));
  const distVals = pickNums(rows, ["couple_center_dist_px", "couple_distance_px"]);
  const distMean = meanOf(distVals);
  const distCv = Number.isFinite(distMean) && distMean > 0 ? (sampleStd(distVals) / distMean) * 100.0 : NaN;

  const cues = [];

  // 1. Opening cue
  if (style === "coach") {
    cues.push({
      timeSec: 0,
      timeLabel: "0.00s · 코칭 오프닝",
      title: "현장 코치 브리핑",
      text: `안녕하세요, 커플 ${coupleId}의 ${danceKo} 분석 영상을 함께 보겠습니다. 총 ${duration.toFixed(1)}초, ${rows.length}프레임 데이터를 기반으로 지금 당장 교정하면 점수가 오르는 핵심 포인트를 구간별로 짚어드리겠습니다.`,
    });
  } else if (style === "broadcast") {
    cues.push({
      timeSec: 0,
      timeLabel: "0.00s · 중계 오프닝",
      title: "전문 해설위원 오프닝",
      text: `지금 보시는 장면은 커플 ${coupleId}의 ${danceKo} 퍼포먼스입니다. 종합 프레임 안정성 ${fmt(avgStab, 1)}점, 커플 리듬 동기화 오차 ${fmt(avgSync, 2, "퍼센트")}를 기록하며 안정적인 호흡으로 플로어에 진입합니다.`,
    });
  } else {
    cues.push({
      timeSec: 0,
      timeLabel: "0.00s · WDSF 심사 오프닝",
      title: "WDSF 전문 심판위원 총괄 브리핑",
      text: `안녕하십니까, WDSF 댄스스포츠 전문 심판위원 해설입니다. 커플 ${coupleId}의 ${danceKo} ${duration.toFixed(1)}초 구간을 기술적 완성도 티큐와 파트너링 피에스 관점에서 정밀하게 살펴보겠습니다.`,
    });
  }

  // 2. Per-segment commentary cues
  segments.forEach((seg, idx) => {
    const timeLabel = `${seg.startSec.toFixed(2)}s ~ ${seg.endSec.toFixed(2)}s`;
    let text = "";
    if (style === "coach") {
      if (idx === 0) {
        text = `첫 번째 준비 구간입니다. 리더 척추 정렬은 ${fmt(seg.lSpine, 1, "도")}, 팔로워는 ${fmt(seg.fSpine, 1, "도")}로 중심축은 좋습니다. 다만 어깨 기울기가 리더 ${fmt(seg.lTilt, 1, "도")}, 팔로워 ${fmt(seg.fTilt, 1, "도")}로 측정되니 견갑골을 아래로 내리고 팔꿈치 수평을 먼저 고정하세요.`;
      } else if (idx === 1) {
        text = `두 번째 드라이브 구간에서는 중심이 ${seg.riseWord} 흐름을 보이며 무릎 각도가 리더 ${fmt(seg.lKnee, 0, "도")}, 팔로워 ${fmt(seg.fKnee, 0, "도")}입니다. 1박 로어링에서 발목과 무릎을 조금 더 깊게 압축해 바닥을 밀어내면 스윙 추진력이 살아납니다.`;
      } else if (idx === 2) {
        text = `세 번째 정점 구간에서 팔꿈치 각도가 평균 ${fmt(seg.lElbow, 0, "도")}로 다소 펴져 있습니다. 팔이 직선으로 잠기지 않도록 팔꿈치에 10도에서 15도 정도의 부드러운 곡선을 유지해 리드 신호를 유연하게 전달해 보세요.`;
      } else {
        text = `마무리 구간 안정성은 ${fmt(seg.stab, 1)}점, 커플 동기화 오차는 ${fmt(seg.syncDiff, 2, "퍼센트")}입니다. 다음 스텝으로 연결할 때 시선과 우측 바디 콘택트 압력을 끝까지 유지하는 연습을 반복해 주세요.`;
      }
    } else if (style === "broadcast") {
      if (idx === 0) {
        text = `도입부입니다! 두 선수가 ${fmt(seg.syncDiff, 2, "퍼센트")}의 정밀한 동기화 오차로 완벽하게 호흡을 맞추며 ${danceKo}의 첫 흐름을 열어갑니다.`;
      } else if (idx === 1) {
        text = `중반 스윙 구간으로 넘어갑니다! 무게중심이 ${seg.riseWord} 곡선을 그리며 리더 ${fmt(seg.lKnee, 0, "도")}, 팔로워 ${fmt(seg.fKnee, 0, "도")}의 무릎 탄성으로 부드럽게 플로어를 미끄러집니다.`;
      } else if (idx === 2) {
        text = `최고점 라인을 확인해 보세요! 안정성 ${fmt(seg.stab, 1)}점으로 흔들림 없는 중심축을 보여주며 우아한 상체 쉐이프를 유지하고 있습니다.`;
      } else {
        text = `마무리 연결 동작입니다! 중심 거리가 끝까지 흐트러지지 않으며 클로즈 홀드의 완성도를 높여 다음 프레이즈로 깔끔하게 이어갑니다.`;
      }
    } else {
      // Standard WDSF Judge tone
      if (idx === 0) {
        text = `초반 준비 구간을 보겠습니다. 리더 척추 축 ${fmt(seg.lSpine, 1, "도")}, 팔로워 ${fmt(seg.fSpine, 1, "도")}로 어드레스 포이즈가 안정적입니다. 다만 어깨 수평 기울기는 리더 ${fmt(seg.lTilt, 1, "도")}, 팔로워 ${fmt(seg.fTilt, 1, "도")}로 나타나므로 스웨이 시 어깨 관절이 직접 꺾이지 않도록 유의해야 합니다.`;
      } else if (idx === 1) {
        text = `스윙 드라이브 구간입니다. 무게중심이 ${seg.riseWord} 추세로 이동하며 무릎 각도는 리더 ${fmt(seg.lKnee, 0, "도")}, 팔로워 ${fmt(seg.fKnee, 0, "도")}를 유지합니다. 발목 신전과 하체 압축의 대비를 분명히 보여주면 음악성 엠엠 점수를 더욱 높일 수 있습니다.`;
      } else if (idx === 2) {
        text = `정점 프레임 유지 구간입니다. 구간 안정성 ${fmt(seg.stab, 1)}점, 평균 팔꿈치 각도 ${fmt(seg.lElbow, 0, "도")}로 홀드 고정력은 우수하나, 팔꿈치가 145도 이상 펴지면 미세한 커넥션 흡수가 둔해질 수 있어 부드러운 아치형 텐션을 권장합니다.`;
      } else {
        text = `후반 연결 마무리 구간입니다. 커플 라이즈 앤 폴 동기화 오차가 ${fmt(seg.syncDiff, 2, "퍼센트")}로 매우 정교하게 일치합니다. 지연 하강으로 에너지를 부드럽게 회수하며 다음 마디로 이어지는 흐름이 돋보입니다.`;
      }
    }
    cues.push({
      timeSec: seg.startSec,
      timeLabel,
      title: seg.title,
      text,
    });
  });

  // 3. Final verdict cue
  const distComment = Number.isFinite(distCv)
    ? `커플 중심 거리 변동률은 ${distCv.toFixed(1)}퍼센트로 클로즈 홀드 커넥션이 매우 견고합니다.`
    : "두 선수의 리듬 호흡이 안정적으로 유지되고 있습니다.";
  const tiltAdvice =
    (Number.isFinite(avgLTilt) && avgLTilt > 8) || (Number.isFinite(avgFTilt) && avgFTilt > 8)
      ? "향후 연습에서는 어깨 수평 라인 안정화와 팔꿈치 아치 곡선 유지에 집중하시면 WDSF 기술 점수를 한 단계 끌어올릴 수 있습니다."
      : "현재의 우수한 탑라인 안정성을 바탕으로 스윙 진폭과 음악적 강약 표현을 더욱 확장해 보시기 바랍니다.";

  cues.push({
    timeSec: Math.max(0, duration - 0.1),
    timeLabel: `${duration.toFixed(2)}s · 심판 최종 총평`,
    title: "전문 심판위원 종합 평가",
    text: `최종 총평입니다. 종합 프레임 안정성 ${fmt(avgStab, 1)}점, ${distComment} ${tiltAdvice} 이상으로 댄스스포츠 전문 심판위원 동작 해설을 마칩니다.`,
  });

  return cues;
}

// Populate Korean TTS voices
let availableKoreanVoices = [];
function populateKoreanVoices() {
  const voiceSelect = document.getElementById("demo-narr-voice");
  if (!voiceSelect || typeof window.speechSynthesis === "undefined") return;
  const allVoices = window.speechSynthesis.getVoices() || [];
  const koVoices = allVoices.filter((v) => /^ko/i.test(v.lang));
  availableKoreanVoices = koVoices.length ? koVoices : allVoices.slice(0, 6);

  const prevVal = voiceSelect.value;
  if (!availableKoreanVoices.length) {
    voiceSelect.innerHTML = `<option value="">브라우저 기본 한국어 음성</option>`;
    return;
  }
  voiceSelect.innerHTML = availableKoreanVoices
    .map((v, idx) => `<option value="${idx}">${v.name} (${v.lang})</option>`)
    .join("");
  if (prevVal && Number(prevVal) < availableKoreanVoices.length) {
    voiceSelect.value = prevVal;
  }
}

if (typeof window.speechSynthesis !== "undefined") {
  populateKoreanVoices();
  window.speechSynthesis.onvoiceschanged = populateKoreanVoices;
}

function getSelectedVoice() {
  const voiceSelect = document.getElementById("demo-narr-voice");
  if (!availableKoreanVoices.length) return null;
  const idx = Number(voiceSelect?.value || 0);
  return availableKoreanVoices[idx] || availableKoreanVoices[0] || null;
}

function buildConsultationSheetContent(rows, segments, cues, styleLabel, danceKey, coupleId) {
  const stabArr = validNums(rows, "frame_stability_score");
  const lTiltArr = validNums(rows, "leader_shoulder_tilt_deg", true);
  const fTiltArr = validNums(rows, "follower_shoulder_tilt_deg", true);
  const lKneeArr = validNums(rows, "leader_avg_knee_deg");
  const fKneeArr = validNums(rows, "follower_avg_knee_deg");
  const syncArr = validNums(rows, "rise_sync_diff_pct");
  const lRiseArr = validNums(rows, "leader_rise_fall_pct");

  const avgStab = meanOf(stabArr);
  const avgLTilt = meanOf(lTiltArr);
  const avgFTilt = meanOf(fTiltArr);
  const avgLKnee = meanOf(lKneeArr);
  const avgFKnee = meanOf(fKneeArr);
  const avgSync = meanOf(syncArr);
  const riseSpan = lRiseArr.length ? Math.max(...lRiseArr) - Math.min(...lRiseArr) : NaN;
  const totalSec = rows.length ? Number(rows[rows.length - 1].time_sec || 0) : 0;
  const todayStr = new Date().toLocaleDateString("ko-KR", { year: "numeric", month: "2-digit", day: "2-digit" });

  let grade = "B";
  let gradeCls = "grade-b";
  let gradeText = "우수 발전 단계";
  if (avgStab >= 85) {
    grade = "S";
    gradeCls = "grade-s";
    gradeText = "국제 결선 수준";
  } else if (avgStab >= 72) {
    grade = "A";
    gradeCls = "grade-a";
    gradeText = "안정적 경기력";
  } else if (avgStab < 58) {
    grade = "C";
    gradeCls = "grade-c";
    gradeText = "집중 교정 권장";
  }

  const danceKo = {
    Waltz: "왈츠 (Waltz)",
    Tango: "탱고 (Tango)",
    Rumba: "룸바 (Rumba)",
    ChaChaCha: "차차차 (ChaChaCha)",
  }[danceKey] || danceKey;

  const rateMetric = (val, goodLim, warnLim, lowerIsBetter = true) => {
    if (!Number.isFinite(val)) return { label: "측정대기", cls: "good" };
    if (lowerIsBetter) {
      if (val <= goodLim) return { label: "우수", cls: "excellent" };
      if (val <= warnLim) return { label: "보완", cls: "caution" };
      return { label: "집중교정", cls: "focus" };
    }
    if (val >= goodLim) return { label: "우수", cls: "excellent" };
    if (val >= warnLim) return { label: "양호", cls: "good" };
    return { label: "보완", cls: "caution" };
  };

  const postureRate = rateMetric(avgLTilt, 6.0, 14.0, true);
  const frameRate = rateMetric(avgStab, 80.0, 65.0, false);
  const lowerRate = Number.isFinite(avgLKnee)
    ? avgLKnee >= 140 && avgLKnee <= 165
      ? { label: "우수", cls: "excellent" }
      : { label: "보완", cls: "caution" }
    : { label: "측정대기", cls: "good" };
  const syncRate = rateMetric(avgSync, 1.5, 4.0, true);

  const diagRows = [
    {
      area: "1. 자세 · 축 안정성 (TQ-Posture)",
      metric: `L ${fmt(avgLTilt, 1, "°")} / F ${fmt(avgFTilt, 1, "°")}`,
      rate: postureRate,
      finding:
        avgLTilt <= 6
          ? "회전 및 이동 구간에서 상체 수직 축과 어깨 수평이 안정적으로 유지됩니다."
          : "이동·회전 전환 시 어깨선 기울기 편차가 발생합니다. 승모근 긴장을 풀고 흉곽 상단 수평을 고정하세요.",
    },
    {
      area: "2. 프레임 · 상체 홀드 (TQ-Frame)",
      metric: `종합 안정성 ${fmt(avgStab, 1, "점")}`,
      rate: frameRate,
      finding:
        avgStab >= 75
          ? "클로즈 홀드 프레임의 폭과 팔꿈치 지지력이 경기 기준에 부합합니다."
          : "스윙 정점 부근에서 프레임 유지력이 소폭 저하됩니다. 견갑골 하강 및 광배근 연결을 강화해야 합니다.",
    },
    {
      area: "3. 하체 드라이브 · Rise & Fall",
      metric: `무릎 L ${fmt(avgLKnee, 1, "°")} / Rise폭 ${fmt(riseSpan, 1, "%")}`,
      rate: lowerRate,
      finding:
        Number.isFinite(avgLKnee) && avgLKnee > 165
          ? "무릎 신전 비중이 높아 로어링(Lowering) 깊이가 다소 얕습니다. 1박 진입 전 발목·무릎 압축을 충분히 활용하세요."
          : "하체 압축과 상승(Rise) 전환이 자연스럽게 연결되어 추진력을 안정적으로 전달합니다.",
    },
    {
      area: "4. 커플 연결 · 동기화 (PS-Sync)",
      metric: `Rise 동기화 오차 ${fmt(avgSync, 2, "%")}`,
      rate: syncRate,
      finding:
        avgSync <= 1.5
          ? "Leader와 Follower의 수직 리듬(Rise & Fall) 타이밍이 매우 정밀하게 일치합니다."
          : "커플 간 상승·하강 타이밍에 미세한 시차가 관찰됩니다. 1박 로어링 시점을 호흡과 함께 일치시키세요.",
    },
  ];

  const execSummary = `${danceKo} 종목 커플(${coupleId})의 총 ${rows.length}프레임(${totalSec.toFixed(1)}초) 생체역학 계측 결과, 종합 프레임 안정성은 ${fmt(avgStab, 1, "점")}(${grade}등급 · ${gradeText})으로 평가되었습니다. Leader–Follower Rise 동기화 오차는 ${fmt(avgSync, 2, "%")}로 ${avgSync <= 1.5 ? "우수한 파트너링 리듬을 보였으며" : "리듬 일체감 보완 여지가 확인되었으며"}, ${avgLTilt > 8 ? `어깨 수평 기울기(L ${fmt(avgLTilt, 1, "°")}) 안정화와 하체 로어링 깊이 확보를 최우선 교정 과제로 권장합니다.` : "현재의 안정적인 프레임 밸런스를 바탕으로 스윙 볼륨과 플로어 표현력을 확장하는 훈련을 권장합니다."}`;

  const prescriptions = [
    {
      title: "처방 1. 상체 프레임 · 어깨 수평 고정 드릴 (목표: 어깨 기울기 5° 이내)",
      body: `현재 Leader 평균 어깨 기울기 ${fmt(avgLTilt, 1, "°")} / Follower ${fmt(avgFTilt, 1, "°")} 기준입니다. 거울 앞에서 팔꿈치를 어깨선보다 약간 앞에 두고 3박 스웨이 없이 제자리 로어링·라이즈를 10회 × 3세트 반복하세요.`,
    },
    {
      title: "처방 2. 하체 로어링 & 무릎 압축 강화 (목표: 무릎 굴곡 145°–160° 구간 활용)",
      body: `현재 평균 무릎 각도(L ${fmt(avgLKnee, 1, "°")} / F ${fmt(avgFKnee, 1, "°")})에서 1박 진입 직전 발목·무릎을 부드럽게 낮춘 뒤 볼(Ball)을 통해 지연 상승(Delayed Rise)하는 연습을 적용하세요.`,
    },
    {
      title: "처방 3. 커플 센터 호흡 및 Rise 동기화 점검 (목표: 동기화 오차 1.0% 이하)",
      body: `현재 동기화 오차 ${fmt(avgSync, 2, "%")}입니다. 음악 없이 카운트(1-2-3)에 맞춰 두 사람의 흉곽 접점을 유지한 채 동일 속도로 상승·하강하는 슬로우 모션 드릴을 병행하세요.`,
    },
  ];

  const topHtml = `
    <div class="consult-doc-header">
      <div>
        <span class="consult-doc-sub">WDSF AJS TECHNICAL CONSULTATION REPORT</span>
        <h4 class="consult-doc-title">댄스스포츠 생체역학 전문 상담해설지</h4>
      </div>
      <div class="consult-grade-box">
        <span class="consult-grade-badge ${gradeCls}">${grade}</span>
        <div class="consult-grade-meta">
          <strong>${gradeText}</strong>
          <span>안정성 ${fmt(avgStab, 1, "점")} / 100</span>
        </div>
      </div>
    </div>
    <div class="consult-meta-grid">
      <div class="consult-meta-cell"><span class="consult-meta-label">종목 / 커플 ID</span><span class="consult-meta-val">${escapeHtmlAuth(danceKo)} · ${escapeHtmlAuth(coupleId)}</span></div>
      <div class="consult-meta-cell"><span class="consult-meta-label">상담(발행) 일자</span><span class="consult-meta-val">${escapeHtmlAuth(todayStr)}</span></div>
      <div class="consult-meta-cell"><span class="consult-meta-label">분석 구간 · 프레임</span><span class="consult-meta-val">${rows.length} Frames (${totalSec.toFixed(1)}s)</span></div>
      <div class="consult-meta-cell"><span class="consult-meta-label">해설 관점</span><span class="consult-meta-val">${escapeHtmlAuth(styleLabel)}</span></div>
    </div>
    <div class="consult-section">
      <h4 class="consult-sec-title">Ⅰ. 심판위원 종합 총평</h4>
      <p class="consult-summary-box">${escapeHtmlAuth(execSummary)}</p>
    </div>
    <div class="consult-section">
      <h4 class="consult-sec-title">Ⅱ. 4대 핵심 영역 정밀 진단표</h4>
      <div class="table-scroll"><table class="consult-table">
        <thead>
          <tr>
            <th>평가 영역</th>
            <th>계측 수치</th>
            <th>판정</th>
            <th>전문 심판 소견</th>
          </tr>
        </thead>
        <tbody>
          ${diagRows
            .map(
              (r) => `<tr>
                <td><strong>${escapeHtmlAuth(r.area)}</strong></td>
                <td><code>${escapeHtmlAuth(r.metric)}</code></td>
                <td><span class="consult-rating ${r.rate.cls}">${r.rate.label}</span></td>
                <td>${escapeHtmlAuth(r.finding)}</td>
              </tr>`
            )
            .join("")}
        </tbody>
      </table></div>
    </div>
  `;

  const bottomHtml = `
    <div class="consult-section">
      <h4 class="consult-sec-title">Ⅳ. 맞춤형 훈련 처방 및 차기 레슨 목표</h4>
      <ul class="consult-rx-list">
        ${prescriptions
          .map(
            (rx) => `<li class="consult-rx-item">
              <strong>${escapeHtmlAuth(rx.title)}</strong>
              <span>${escapeHtmlAuth(rx.body)}</span>
            </li>`
          )
          .join("")}
      </ul>
    </div>
    <div class="consult-sign-row">
      <span>발행일: ${escapeHtmlAuth(todayStr)} · 기준: WDSF AJS 생체역학 계측 데이터</span>
      <span class="consult-sign-stamp">담당 심판위원 / RealDance AI 생체역학 분석실 (인)</span>
    </div>
  `;

  const plainText = [
    "================================================================",
    "댄스스포츠 생체역학 전문 상담해설지 (WDSF AJS CONSULTATION REPORT)",
    "================================================================",
    `• 종목 / 커플 ID : ${danceKo} / ${coupleId}`,
    `• 상담(발행) 일자 : ${todayStr}`,
    `• 분석 구간      : ${rows.length} Frames (${totalSec.toFixed(1)}s) | 관점: ${styleLabel}`,
    `• 종합 판정      : ${grade}등급 (${gradeText}) — 프레임 안정성 ${fmt(avgStab, 1, "점")}/100`,
    "",
    "[Ⅰ. 심판위원 종합 총평]",
    execSummary,
    "",
    "[Ⅱ. 4대 핵심 영역 정밀 진단표]",
    ...diagRows.map((r) => `- ${r.area} | ${r.metric} | [${r.rate.label}] ${r.finding}`),
    "",
    "[Ⅲ. 시계열 구간별 동작 해설]",
    ...cues.map((c) => `[${c.timeLabel}] ${c.title}\n  ${c.text}`),
    "",
    "[Ⅳ. 맞춤형 훈련 처방 및 차기 레슨 목표]",
    ...prescriptions.map((rx) => `- ${rx.title}\n  ${rx.body}`),
    "",
    "----------------------------------------------------------------",
    "담당 심판위원 / Dancesport Lab 생체역학 분석실 (인)",
  ].join("\n");

  return { topHtml, bottomHtml, plainText };
}

function createAnalysisNarrationCorner(cfg) {
  const segGrid = document.getElementById(cfg.segGridId);
  const narrList = document.getElementById(cfg.narrListId);
  const consultSheet = cfg.consultSheetId ? document.getElementById(cfg.consultSheetId) : null;
  const consultTop = cfg.consultTopId ? document.getElementById(cfg.consultTopId) : null;
  const consultBottom = cfg.consultBottomId ? document.getElementById(cfg.consultBottomId) : null;
  const styleSel = document.getElementById(cfg.styleSelectId);
  const rateSel = document.getElementById(cfg.rateSelectId);
  const btnSync = document.getElementById(cfg.btnSyncId);
  const btnPlay = document.getElementById(cfg.btnPlayId);
  const btnPause = cfg.btnPauseId ? document.getElementById(cfg.btnPauseId) : null;
  const btnStop = document.getElementById(cfg.btnStopId);
  const btnCopy = document.getElementById(cfg.btnCopyId);
  const btnTxt = document.getElementById(cfg.btnTxtId);
  const btnPrint = cfg.btnPrintId ? document.getElementById(cfg.btnPrintId) : null;
  const tagEl = document.getElementById(cfg.tagId);
  const captionEl = document.getElementById(cfg.captionId);
  const videoEl = document.getElementById(cfg.videoId);

  let currentRows = [];
  let segments = [];
  let cues = [];
  let latestPlainSheet = "";
  let isSpeaking = false;
  let isPaused = false;
  let activeCueIdx = -1;
  let playSessionId = 0;

  function setSpeakingUI(speaking, paused = false) {
    isSpeaking = speaking;
    isPaused = paused;
    if (btnPause) {
      btnPause.disabled = !speaking;
      btnPause.textContent = paused ? "▶ 재개" : "⏸ 일시정지";
    }
    if (btnStop) btnStop.disabled = !speaking;
    if (tagEl) {
      tagEl.classList.toggle("speaking", speaking && !paused);
      tagEl.textContent = speaking ? (paused ? "PAUSED" : "ON AIR") : "READY";
    }
  }

  function highlightActiveCue(idx) {
    activeCueIdx = idx;
    narrList?.querySelectorAll(".narr-cue-item").forEach((el, i) => {
      el.classList.toggle("speaking", i === idx);
      if (i === idx) {
        el.scrollIntoView({ behavior: "smooth", block: "nearest" });
      }
    });
    if (idx >= 0 && cues[idx] && captionEl) {
      captionEl.textContent = `[${cues[idx].title}] ${cues[idx].text}`;
    }
  }

  function highlightSegmentByTime(t) {
    if (!segments.length || !segGrid) return;
    let activeIdx = 0;
    for (let i = 0; i < segments.length; i++) {
      if (t >= segments[i].startSec) activeIdx = i;
    }
    segGrid.querySelectorAll(".segment-card").forEach((el, i) => {
      el.classList.toggle("active", i === activeIdx);
    });
  }

  function stopNarration() {
    playSessionId++;
    if (typeof window.speechSynthesis !== "undefined") {
      window.speechSynthesis.cancel();
    }
    setSpeakingUI(false, false);
    highlightActiveCue(-1);
  }

  function speakQueueFrom(startIdx, syncVideo) {
    if (!cues.length) return;
    if (typeof window.speechSynthesis === "undefined") {
      if (captionEl) {
        captionEl.textContent = "현재 브라우저는 Web Speech 음성 합성을 지원하지 않습니다. 아래 심판 해설 대본을 텍스트로 확인하거나 저장해 주세요.";
      }
      return;
    }

    stopNarration();
    const mySession = playSessionId;
    setSpeakingUI(true, false);

    if (syncVideo && videoEl) {
      const startSec = cues[startIdx]?.timeSec || 0;
      if (Number.isFinite(videoEl.duration) && videoEl.duration > 0) {
        videoEl.currentTime = Math.min(videoEl.duration, startSec);
      }
      videoEl.muted = true; // Lower video sound so judge narration is crystal clear
      videoEl.play().catch(() => {});
    }

    const rate = Number(rateSel?.value || 1.0);
    const voice = getSelectedVoice();

    const speakNext = (idx) => {
      if (mySession !== playSessionId) return;
      if (idx >= cues.length) {
        setSpeakingUI(false, false);
        highlightActiveCue(-1);
        if (captionEl) captionEl.textContent = "심판위원 동작 해설 나레이션이 완료되었습니다.";
        return;
      }

      const cue = cues[idx];
      highlightActiveCue(idx);
      highlightSegmentByTime(cue.timeSec);

      if (syncVideo && videoEl && Number.isFinite(videoEl.duration) && videoEl.duration > 0) {
        // Gently sync video to cue timestamp when starting each movement phase
        if (idx > 0 && idx < cues.length - 1) {
          videoEl.currentTime = Math.min(videoEl.duration, cue.timeSec);
          if (videoEl.paused) videoEl.play().catch(() => {});
        }
      }

      const utter = new SpeechSynthesisUtterance(cue.text);
      utter.lang = "ko-KR";
      utter.rate = rate;
      utter.pitch = 1.0;
      if (voice) utter.voice = voice;

      utter.onend = () => {
        if (mySession !== playSessionId) return;
        speakNext(idx + 1);
      };
      utter.onerror = () => {
        if (mySession !== playSessionId) return;
        setSpeakingUI(false, false);
      };

      window.speechSynthesis.speak(utter);
    };

    speakNext(startIdx);
  }

  function renderAll() {
    if (!currentRows.length) return;
    const danceSel = cfg.danceSelectId ? document.getElementById(cfg.danceSelectId) : null;
    const danceKey = (danceSel?.value || wdsfDanceSelect?.value || "Waltz").trim();
    const coupleId = (wdsfCoupleInput?.value || "C-001").trim() || "C-001";
    const style = styleSel?.value || "judge";

    segments = buildVideoSegments(currentRows);
    cues = buildJudgeNarrationScript(currentRows, segments, style, danceKey, coupleId);
    const styleLabel = styleSel?.selectedOptions?.[0]?.textContent || "WDSF 국제심판 정밀 해설";
    const consultData = buildConsultationSheetContent(currentRows, segments, cues, styleLabel, danceKey, coupleId);
    latestPlainSheet = consultData.plainText;

    if (consultTop) consultTop.innerHTML = consultData.topHtml;
    if (consultBottom) consultBottom.innerHTML = consultData.bottomHtml;

    // Enable controls
    [btnSync, btnPlay, btnCopy, btnTxt, btnPrint].forEach((b) => {
      if (b) b.disabled = cues.length === 0;
    });

    if (segGrid) {
      segGrid.innerHTML = segments
        .map(
          (s) => `
          <button type="button" class="segment-card" data-seg-idx="${s.index}">
            <div class="segment-top">
              <span class="segment-time">${s.startSec.toFixed(2)}s – ${s.endSec.toFixed(2)}s</span>
              <span class="segment-score">${fmt(s.stab, 1)}점</span>
            </div>
            <span class="segment-title">${s.title}</span>
            <span class="segment-metrics">${s.riseWord} · L-Kn ${fmt(s.lKnee, 0, "°")} · F-Kn ${fmt(s.fKnee, 0, "°")}</span>
            <span class="segment-summary">${s.summary}</span>
          </button>`
        )
        .join("");

      segGrid.querySelectorAll(".segment-card").forEach((card) => {
        card.addEventListener("click", () => {
          const i = Number(card.dataset.segIdx);
          const seg = segments[i];
          if (!seg) return;
          if (videoEl && Number.isFinite(videoEl.duration) && videoEl.duration > 0) {
            videoEl.currentTime = Math.min(videoEl.duration, seg.startSec);
          }
          highlightSegmentByTime(seg.startSec);
          if (cfg.onSeekFrame) cfg.onSeekFrame(seg.startIdx);
        });
      });
    }

    if (narrList) {
      narrList.innerHTML = cues
        .map(
          (c, i) => `
          <li class="narr-cue-item" data-cue-idx="${i}" tabindex="0" role="button" aria-label="${c.title} (${c.timeLabel}) 해설 재생">
            <div class="narr-cue-head">
              <span class="narr-cue-title">${c.title}</span>
              <span class="narr-cue-time">${c.timeLabel}</span>
            </div>
            <p class="narr-cue-text">${c.text}</p>
          </li>`
        )
        .join("");

      narrList.querySelectorAll(".narr-cue-item").forEach((item) => {
        const triggerCue = () => {
          const i = Number(item.dataset.cueIdx);
          speakQueueFrom(i, true);
        };
        item.addEventListener("click", triggerCue);
        item.addEventListener("keydown", (ev) => {
          if (ev.key === "Enter" || ev.key === " ") {
            ev.preventDefault();
            triggerCue();
          }
        });
      });
    }

    if (captionEl && cues.length) {
      captionEl.textContent = `전문 상담해설지 생성 완료 (${cues.length}개 구간 · ${styleLabel}). [상담해설지 인쇄 / PDF] 또는 [▶ 영상+심판 해설 동시 재생]을 이용해 보세요.`;
    }
    highlightSegmentByTime(0);
  }

  styleSel?.addEventListener("change", () => {
    stopNarration();
    renderAll();
  });

  btnSync?.addEventListener("click", () => speakQueueFrom(0, true));
  btnPlay?.addEventListener("click", () => speakQueueFrom(0, false));
  btnStop?.addEventListener("click", () => {
    stopNarration();
    if (videoEl) videoEl.pause();
    if (captionEl) captionEl.textContent = "심판위원 나레이션이 중지되었습니다.";
  });
  btnPause?.addEventListener("click", () => {
    if (!isSpeaking || typeof window.speechSynthesis === "undefined") return;
    if (isPaused) {
      window.speechSynthesis.resume();
      setSpeakingUI(true, false);
    } else {
      window.speechSynthesis.pause();
      setSpeakingUI(true, true);
    }
  });

  btnCopy?.addEventListener("click", async () => {
    if (!cues.length) return;
    const text = latestPlainSheet || cues.map((c) => `[${c.timeLabel}] ${c.title}\n${c.text}`).join("\n\n");
    try {
      await navigator.clipboard.writeText(text);
      if (captionEl) captionEl.textContent = "전문 상담해설지 전문이 클립보드에 복사되었습니다.";
    } catch {
      if (captionEl) captionEl.textContent = "클립보드 복사를 지원하지 않는 환경입니다. [TXT 저장] 버튼을 이용해 주세요.";
    }
  });

  btnTxt?.addEventListener("click", () => {
    if (!cues.length) return;
    const text = latestPlainSheet || cues.map((c) => `[${c.timeLabel}] ${c.title}\n${c.text}`).join("\n\n");
    const blob = new Blob(["\uFEFF" + text], { type: "text/plain;charset=utf-8;" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `dancesport_consultation_sheet_${cfg.prefix}.txt`;
    a.click();
  });

  btnPrint?.addEventListener("click", () => {
    if (!consultSheet || !cues.length) return;
    const win = window.open("", "_blank", "width=900,height=1040");
    if (!win) {
      window.print();
      return;
    }
    win.document.write(`<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="UTF-8" />
  <title>댄스스포츠 생체역학 전문 상담해설지</title>
  <link rel="stylesheet" href="${new URL("./styles.css", window.location.href).href}" />
  <style>
    body { background: #ffffff; padding: 24px; }
    .consult-sheet { max-width: 820px; margin: 0 auto; border: 1px solid #18181b; }
    .narr-cue-list { max-height: none !important; overflow: visible !important; }
    @page { size: A4; margin: 14mm; }
  </style>
</head>
<body>
  ${consultSheet.outerHTML}
  <script>window.onload = () => { setTimeout(() => window.print(), 250); };<\/script>
</body>
</html>`);
    win.document.close();
  });

  videoEl?.addEventListener("timeupdate", () => {
    if (segments.length && !videoEl.paused) {
      highlightSegmentByTime(videoEl.currentTime);
    }
  });

  return {
    update(rows) {
      stopNarration();
      currentRows = rows || [];
      renderAll();
    },
    stop: stopNarration,
  };
}

const demoAnalysisCorner = createAnalysisNarrationCorner({
  prefix: "demo",
  segGridId: "demo-segment-grid",
  narrListId: "demo-narr-list",
  consultSheetId: "demo-consult-sheet",
  consultTopId: "demo-consult-top",
  consultBottomId: "demo-consult-bottom",
  styleSelectId: "demo-narr-style",
  rateSelectId: "demo-narr-rate",
  btnSyncId: "btn-demo-narr-sync",
  btnPlayId: "btn-demo-narr-play",
  btnPauseId: "btn-demo-narr-pause",
  btnStopId: "btn-demo-narr-stop",
  btnCopyId: "btn-demo-narr-copy",
  btnTxtId: "btn-demo-narr-txt",
  btnPrintId: "btn-demo-narr-print",
  tagId: "demo-narr-tag",
  captionId: "demo-narr-caption",
  videoId: "demo-video",
  onSeekFrame: (idx) => {
    demoFrameIdx = idx;
    redrawDemoCharts();
  },
});

const liveAnalysisCorner = createAnalysisNarrationCorner({
  prefix: "live",
  danceSelectId: "live-dance-select",
  segGridId: "live-segment-grid",
  narrListId: "live-narr-list",
  consultSheetId: "live-consult-sheet",
  consultTopId: "live-consult-top",
  consultBottomId: "live-consult-bottom",
  styleSelectId: "live-narr-style",
  rateSelectId: "live-narr-rate",
  btnSyncId: "btn-live-narr-sync",
  btnPlayId: "btn-live-narr-play",
  btnPauseId: null,
  btnStopId: "btn-live-narr-stop",
  btnCopyId: "btn-live-narr-copy",
  btnTxtId: "btn-live-narr-txt",
  btnPrintId: "btn-live-narr-print",
  tagId: "live-narr-tag",
  captionId: "live-narr-caption",
  videoId: "live-video",
});

const liveDanceSelect = document.getElementById("live-dance-select");
liveDanceSelect?.addEventListener("change", () => {
  if (liveRows.length) liveAnalysisCorner.update(liveRows);
});

// Keep demo judge narration synced when dance or couple changes in WDSF panel
wdsfDanceSelect?.addEventListener("change", () => {
  if (demoRows.length) demoAnalysisCorner.update(demoRows);
});
wdsfCoupleInput?.addEventListener("change", () => {
  if (demoRows.length) demoAnalysisCorner.update(demoRows);
});

window.addEventListener("resize", () => {
  redrawDemoCharts();
  redrawLiveCharts();
  redrawCsvCharts();
});

// Initialize Auth UI, Demo Tab & Auth-Gated ?video=<URL> / ?csv=<URL> Deep Links
updateAuthUI();
migrateAuthStore().catch((err) => console.warn("PIN migration skipped:", err));
loadDemoData();

const initParams = new URLSearchParams(window.location.search);
const paramVideo = initParams.get("video");
const paramCsv = initParams.get("csv");
if (paramVideo) {
  const runVideoDeepLink = () => {
    if (liveUrlInput) liveUrlInput.value = paramVideo;
    loadLiveVideoFromUrl(paramVideo);
  };
  if (isAuthorized()) {
    activateTab("live");
    runVideoDeepLink();
  } else {
    pendingTargetTab = "live";
    pendingDeepLinkCallback = runVideoDeepLink;
    openAuthModal(
      "sub",
      "외부 영상 분석 링크를 열려면 정관리자 또는 전화번호 승인된 부관리자로 로그인해 주세요."
    );
  }
} else if (paramCsv) {
  const runCsvDeepLink = () => {
    if (csvUrlInput) csvUrlInput.value = paramCsv;
    loadCsvFromUrl(paramCsv);
  };
  if (isAuthorized()) {
    activateTab("csv");
    runCsvDeepLink();
  } else {
    pendingTargetTab = "csv";
    pendingDeepLinkCallback = runCsvDeepLink;
    openAuthModal(
      "sub",
      "외부 CSV 리포트 링크를 열려면 정관리자 또는 전화번호 승인된 부관리자로 로그인해 주세요."
    );
  }
}
