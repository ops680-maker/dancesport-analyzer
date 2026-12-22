#!/usr/bin/env python3
"""
WDSF AJS (Absolute Judging System) Automated Scoring Sheet Generator
--------------------------------------------------------------------
Reads biomechanical metrics produced by Stage 3 (`3_biomechanics.csv`)
and generates a WDSF AJS 4-criteria judging sheet (`7_wdsf_judging_sheet.csv`):
  - TQ (Technical Qualities, 0.00 - 10.00)
  - MM (Movement to Music, 0.00 - 10.00)
  - PS (Partnering Skills, 0.00 - 10.00)
  - CP (Choreography and Presentation, 0.00 - 10.00)
  Total Score: 40.00 max (0.25-point WDSF AJS quantization)

Supports all 10 WDSF Standard & Latin dances with discipline-specific
biomechanical targets and scoring rubrics.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DanceRubric:
    canonical_name: str
    korean_name: str
    discipline: str  # "Standard" or "Latin"
    target_rise_amp_pct: Tuple[float, float]       # Ideal Rise & Fall amplitude range (%)
    max_good_shoulder_tilt_deg: float              # Reference threshold for level shoulder frame
    max_good_spine_lean_deg: float                 # Reference threshold for upright poise
    target_knee_deg: Tuple[float, float]           # Ideal average knee angle range (deg)
    target_frame_open: Tuple[float, float]         # Ideal arm-span / shoulder-width ratio
    max_good_sync_diff_pct: float                  # Ideal couple vertical sync difference (%)
    max_good_dist_cv: float                        # Ideal couple distance coefficient of variation
    target_speed_px_s: Tuple[float, float]         # Ideal translational energy/speed range (px/s)
    weights: Tuple[float, float, float, float]     # Relative emphasis (TQ, MM, PS, CP) for note/priority


DANCE_RUBRICS: Dict[str, DanceRubric] = {
    # Standard (Ballroom) — 5 Dances
    "waltz": DanceRubric(
        canonical_name="Waltz",
        korean_name="왈츠",
        discipline="Standard",
        target_rise_amp_pct=(3.5, 11.0),
        max_good_shoulder_tilt_deg=8.0,
        max_good_spine_lean_deg=9.0,
        target_knee_deg=(145.0, 172.0),
        target_frame_open=(2.0, 3.8),
        max_good_sync_diff_pct=2.5,
        max_good_dist_cv=0.14,
        target_speed_px_s=(25.0, 180.0),
        weights=(1.0, 1.0, 1.0, 1.0),
    ),
    "tango": DanceRubric(
        canonical_name="Tango",
        korean_name="탱고",
        discipline="Standard",
        target_rise_amp_pct=(0.5, 4.0),  # Flat, grounded drive (minimal rise & fall)
        max_good_shoulder_tilt_deg=7.0,
        max_good_spine_lean_deg=8.0,
        target_knee_deg=(135.0, 165.0),
        target_frame_open=(1.9, 3.6),
        max_good_sync_diff_pct=2.0,
        max_good_dist_cv=0.12,
        target_speed_px_s=(30.0, 210.0),
        weights=(1.0, 1.0, 1.0, 1.0),
    ),
    "viennesewaltz": DanceRubric(
        canonical_name="VienneseWaltz",
        korean_name="비엔나 왈츠",
        discipline="Standard",
        target_rise_amp_pct=(2.5, 9.0),
        max_good_shoulder_tilt_deg=9.0,
        max_good_spine_lean_deg=11.0,
        target_knee_deg=(148.0, 174.0),
        target_frame_open=(2.0, 3.8),
        max_good_sync_diff_pct=2.8,
        max_good_dist_cv=0.15,
        target_speed_px_s=(45.0, 260.0),
        weights=(1.0, 1.0, 1.0, 1.0),
    ),
    "slowfoxtrot": DanceRubric(
        canonical_name="SlowFoxtrot",
        korean_name="슬로우 폭스트롯",
        discipline="Standard",
        target_rise_amp_pct=(3.0, 9.5),
        max_good_shoulder_tilt_deg=7.5,
        max_good_spine_lean_deg=9.0,
        target_knee_deg=(145.0, 172.0),
        target_frame_open=(2.1, 3.9),
        max_good_sync_diff_pct=2.2,
        max_good_dist_cv=0.13,
        target_speed_px_s=(30.0, 200.0),
        weights=(1.0, 1.0, 1.0, 1.0),
    ),
    "quickstep": DanceRubric(
        canonical_name="Quickstep",
        korean_name="퀵스텝",
        discipline="Standard",
        target_rise_amp_pct=(4.0, 13.0),
        max_good_shoulder_tilt_deg=9.5,
        max_good_spine_lean_deg=11.0,
        target_knee_deg=(142.0, 173.0),
        target_frame_open=(2.0, 3.9),
        max_good_sync_diff_pct=3.0,
        max_good_dist_cv=0.16,
        target_speed_px_s=(50.0, 280.0),
        weights=(1.0, 1.0, 1.0, 1.0),
    ),
    # Latin — 5 Dances
    "chachacha": DanceRubric(
        canonical_name="ChaChaCha",
        korean_name="차차차",
        discipline="Latin",
        target_rise_amp_pct=(1.0, 5.5),  # Crisp grounded hip action, controlled vertical bounce
        max_good_shoulder_tilt_deg=11.0,
        max_good_spine_lean_deg=10.0,
        target_knee_deg=(155.0, 178.0),  # Straight-leg lock on beats
        target_frame_open=(1.8, 4.5),
        max_good_sync_diff_pct=3.5,
        max_good_dist_cv=0.30,  # Open/closed distance changes expected in Latin
        target_speed_px_s=(35.0, 240.0),
        weights=(1.0, 1.0, 1.0, 1.0),
    ),
    "samba": DanceRubric(
        canonical_name="Samba",
        korean_name="삼바",
        discipline="Latin",
        target_rise_amp_pct=(3.0, 10.0),  # Characteristic Samba bounce
        max_good_shoulder_tilt_deg=12.0,
        max_good_spine_lean_deg=11.0,
        target_knee_deg=(140.0, 174.0),
        target_frame_open=(1.8, 4.5),
        max_good_sync_diff_pct=3.5,
        max_good_dist_cv=0.28,
        target_speed_px_s=(40.0, 250.0),
        weights=(1.0, 1.0, 1.0, 1.0),
    ),
    "rumba": DanceRubric(
        canonical_name="Rumba",
        korean_name="룸바",
        discipline="Latin",
        target_rise_amp_pct=(0.8, 4.5),
        max_good_shoulder_tilt_deg=10.0,
        max_good_spine_lean_deg=9.5,
        target_knee_deg=(156.0, 179.0),
        target_frame_open=(1.8, 4.6),
        max_good_sync_diff_pct=3.0,
        max_good_dist_cv=0.32,
        target_speed_px_s=(15.0, 140.0),
        weights=(1.0, 1.0, 1.0, 1.0),
    ),
    "pasodoble": DanceRubric(
        canonical_name="PasoDoble",
        korean_name="파소도블레",
        discipline="Latin",
        target_rise_amp_pct=(1.0, 5.5),
        max_good_shoulder_tilt_deg=9.0,
        max_good_spine_lean_deg=10.0,
        target_knee_deg=(150.0, 177.0),
        target_frame_open=(2.0, 4.8),
        max_good_sync_diff_pct=3.0,
        max_good_dist_cv=0.28,
        target_speed_px_s=(35.0, 230.0),
        weights=(1.0, 1.0, 1.0, 1.0),
    ),
    "jive": DanceRubric(
        canonical_name="Jive",
        korean_name="자이브",
        discipline="Latin",
        target_rise_amp_pct=(2.5, 9.5),
        max_good_shoulder_tilt_deg=13.0,
        max_good_spine_lean_deg=12.0,
        target_knee_deg=(132.0, 172.0),
        target_frame_open=(1.7, 4.6),
        max_good_sync_diff_pct=4.0,
        max_good_dist_cv=0.34,
        target_speed_px_s=(55.0, 300.0),
        weights=(1.0, 1.0, 1.0, 1.0),
    ),
}

DANCE_ALIASES: Dict[str, str] = {
    "왈츠": "waltz",
    "탱고": "tango",
    "비엔나왈츠": "viennesewaltz",
    "비엔나 왈츠": "viennesewaltz",
    "viennese": "viennesewaltz",
    "vw": "viennesewaltz",
    "폭스트롯": "slowfoxtrot",
    "슬로우폭스트롯": "slowfoxtrot",
    "foxtrot": "slowfoxtrot",
    "sf": "slowfoxtrot",
    "퀵스텝": "quickstep",
    "qs": "quickstep",
    "차차차": "chachacha",
    "차차": "chachacha",
    "chacha": "chachacha",
    "ccc": "chachacha",
    "삼바": "samba",
    "룸바": "rumba",
    "파소도블레": "pasodoble",
    "파소": "pasodoble",
    "paso": "pasodoble",
    "자이브": "jive",
}


def resolve_dance_rubric(dance_name: str) -> DanceRubric:
    key = dance_name.strip().lower().replace("_", "").replace("-", "").replace(" ", "")
    if key in DANCE_RUBRICS:
        return DANCE_RUBRICS[key]
    raw_low = dance_name.strip().lower()
    if raw_low in DANCE_ALIASES:
        return DANCE_RUBRICS[DANCE_ALIASES[raw_low]]
    if key in DANCE_ALIASES:
        return DANCE_RUBRICS[DANCE_ALIASES[key]]
    supported = ", ".join(r.canonical_name for r in DANCE_RUBRICS.values())
    raise ValueError(f"지원하지 않는 종목입니다: '{dance_name}'. 지원 종목: {supported}")


def quantize_ajs(score: float) -> float:
    """Round score to WDSF AJS 0.25-point increments clamped to [1.00, 10.00]."""
    clamped = float(np.clip(score, 1.0, 10.0))
    return round(clamped * 4.0) / 4.0


def score_range_match(value: float, low: float, high: float, falloff: float) -> float:
    """Return 10.0 inside [low, high], smoothly decaying outside with rate `falloff`."""
    if np.isnan(value):
        return 6.0
    if low <= value <= high:
        return 9.5
    dist = (low - value) if value < low else (value - high)
    return float(np.clip(9.5 - (dist / max(1e-6, falloff)) * 3.5, 2.5, 9.5))


def score_upper_bound(value: float, ideal_max: float, worst_val: float) -> float:
    """Return high score when value <= ideal_max, decaying toward 3.0 at worst_val."""
    if np.isnan(value):
        return 6.0
    if value <= ideal_max:
        # Reward even tighter execution between 0 and ideal_max
        bonus = 0.7 * (1.0 - value / max(1e-6, ideal_max))
        return float(np.clip(9.0 + bonus, 8.8, 9.8))
    ratio = (value - ideal_max) / max(1e-6, worst_val - ideal_max)
    return float(np.clip(9.0 - ratio * 5.8, 2.5, 9.0))


def classify_wdsf_band(total_score: float) -> str:
    if total_score >= 36.0:
        return "World Class (9.0+)"
    if total_score >= 32.0:
        return "Championship Finalist (8.0–8.9)"
    if total_score >= 28.0:
        return "Semifinal / Open A (7.0–7.9)"
    if total_score >= 24.0:
        return "Quarterfinal / Open B (6.0–6.9)"
    if total_score >= 20.0:
        return "Developing / Class C (5.0–5.9)"
    return "Foundation (<5.0)"


def _safe_mean(series: pd.Series, abs_val: bool = False) -> float:
    vals = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=np.float64)
    if len(vals) == 0:
        return float("nan")
    return float(np.mean(np.abs(vals) if abs_val else vals))


def _safe_std(series: pd.Series) -> float:
    vals = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=np.float64)
    if len(vals) < 2:
        return float("nan")
    return float(np.std(vals))


def _safe_range(series: pd.Series) -> float:
    vals = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=np.float64)
    if len(vals) == 0:
        return float("nan")
    return float(np.max(vals) - np.min(vals))


def _smoothness_index(series: pd.Series) -> float:
    """Measure trajectory smoothness (0..10) from normalized 2nd-derivative jerk."""
    vals = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=np.float64)
    if len(vals) < 5:
        return 7.0
    amp = max(1e-3, float(np.max(vals) - np.min(vals)))
    second_diff = np.diff(vals, n=2)
    rms_jerk = float(np.sqrt(np.mean(second_diff ** 2))) / amp
    return float(np.clip(9.6 - rms_jerk * 18.0, 3.5, 9.6))


def evaluate_wdsf_ajs(
    df_bio: pd.DataFrame, couple_id: str, rubric: DanceRubric
) -> Tuple[pd.DataFrame, Dict]:
    """Compute WDSF AJS 4-criteria scores and structured judging rows."""
    if df_bio.empty:
        raise ValueError("생체역학 CSV에 데이터가 없습니다.")

    # Aggregate biomechanical features across Leader & Follower
    l_tilt = _safe_mean(df_bio["leader_shoulder_tilt_deg"], abs_val=True) if "leader_shoulder_tilt_deg" in df_bio else float("nan")
    f_tilt = _safe_mean(df_bio["follower_shoulder_tilt_deg"], abs_val=True) if "follower_shoulder_tilt_deg" in df_bio else float("nan")
    avg_tilt = float(np.nanmean([l_tilt, f_tilt])) if not (math.isnan(l_tilt) and math.isnan(f_tilt)) else float("nan")

    l_spine = _safe_mean(df_bio["leader_spine_lean_deg"]) if "leader_spine_lean_deg" in df_bio else float("nan")
    f_spine = _safe_mean(df_bio["follower_spine_lean_deg"]) if "follower_spine_lean_deg" in df_bio else float("nan")
    avg_spine = float(np.nanmean([l_spine, f_spine])) if not (math.isnan(l_spine) and math.isnan(f_spine)) else float("nan")

    l_knee = _safe_mean(df_bio["leader_avg_knee_deg"]) if "leader_avg_knee_deg" in df_bio else float("nan")
    f_knee = _safe_mean(df_bio["follower_avg_knee_deg"]) if "follower_avg_knee_deg" in df_bio else float("nan")
    avg_knee = float(np.nanmean([l_knee, f_knee])) if not (math.isnan(l_knee) and math.isnan(f_knee)) else float("nan")

    l_rise_amp = _safe_range(df_bio["leader_rise_fall_pct"]) if "leader_rise_fall_pct" in df_bio else float("nan")
    f_rise_amp = _safe_range(df_bio["follower_rise_fall_pct"]) if "follower_rise_fall_pct" in df_bio else float("nan")
    avg_rise_amp = float(np.nanmean([l_rise_amp, f_rise_amp])) if not (math.isnan(l_rise_amp) and math.isnan(f_rise_amp)) else float("nan")

    l_open = _safe_mean(df_bio["leader_frame_open_ratio"]) if "leader_frame_open_ratio" in df_bio else float("nan")
    f_open = _safe_mean(df_bio["follower_frame_open_ratio"]) if "follower_frame_open_ratio" in df_bio else float("nan")
    avg_open = float(np.nanmean([l_open, f_open])) if not (math.isnan(l_open) and math.isnan(f_open)) else float("nan")

    l_speed = _safe_mean(df_bio["leader_com_speed_px_s"]) if "leader_com_speed_px_s" in df_bio else float("nan")
    f_speed = _safe_mean(df_bio["follower_com_speed_px_s"]) if "follower_com_speed_px_s" in df_bio else float("nan")
    avg_speed = float(np.nanmean([l_speed, f_speed])) if not (math.isnan(l_speed) and math.isnan(f_speed)) else float("nan")

    sync_diff = _safe_mean(df_bio["rise_sync_diff_pct"]) if "rise_sync_diff_pct" in df_bio else float("nan")
    dist_mean = _safe_mean(df_bio["couple_distance_norm"]) if "couple_distance_norm" in df_bio else float("nan")
    dist_std = _safe_std(df_bio["couple_distance_norm"]) if "couple_distance_norm" in df_bio else float("nan")
    dist_cv = (dist_std / dist_mean) if (not math.isnan(dist_mean) and dist_mean > 1e-4 and not math.isnan(dist_std)) else float("nan")

    stab_mean = _safe_mean(df_bio["frame_stability_score"]) if "frame_stability_score" in df_bio else float("nan")
    stab_std = _safe_std(df_bio["frame_stability_score"]) if "frame_stability_score" in df_bio else float("nan")

    rise_smooth = _smoothness_index(df_bio["leader_rise_fall_pct"]) if "leader_rise_fall_pct" in df_bio else 7.0
    speed_smooth = _smoothness_index(df_bio["leader_com_speed_px_s"]) if "leader_com_speed_px_s" in df_bio else 7.0

    # --- 1. TQ: Technical Qualities (Posture, Hold, Knee/Leg Action, Stability) ---
    s_spine = score_upper_bound(avg_spine, rubric.max_good_spine_lean_deg, rubric.max_good_spine_lean_deg + 24.0)
    s_tilt = score_upper_bound(avg_tilt, rubric.max_good_shoulder_tilt_deg, rubric.max_good_shoulder_tilt_deg + 42.0)
    s_knee = score_range_match(avg_knee, rubric.target_knee_deg[0], rubric.target_knee_deg[1], falloff=25.0)
    s_stab = float(np.clip((stab_mean / 10.0), 3.0, 9.8)) if not math.isnan(stab_mean) else 6.5

    if rubric.discipline == "Standard":
        tq_raw = 0.30 * s_spine + 0.30 * s_tilt + 0.20 * s_knee + 0.20 * s_stab
    else:
        # Latin places stronger emphasis on leg action/straight-knee timing & core poise over rigid shoulder hold
        tq_raw = 0.28 * s_spine + 0.17 * s_tilt + 0.35 * s_knee + 0.20 * s_stab
    tq_score = quantize_ajs(tq_raw)

    # --- 2. MM: Movement to Music (Rhythm / Rise & Fall / Musical Flow) ---
    s_rise = score_range_match(avg_rise_amp, rubric.target_rise_amp_pct[0], rubric.target_rise_amp_pct[1], falloff=6.0)
    s_speed_flow = score_range_match(avg_speed, rubric.target_speed_px_s[0], rubric.target_speed_px_s[1], falloff=120.0)
    mm_raw = 0.40 * s_rise + 0.35 * rise_smooth + 0.25 * (0.5 * s_speed_flow + 0.5 * speed_smooth)
    mm_score = quantize_ajs(mm_raw)

    # --- 3. PS: Partnering Skills (Couple Sync, Connection Consistency, Shared Balance) ---
    s_sync = score_upper_bound(sync_diff, rubric.max_good_sync_diff_pct, rubric.max_good_sync_diff_pct + 8.0)
    s_dist = score_upper_bound(dist_cv, rubric.max_good_dist_cv, rubric.max_good_dist_cv + 0.45)
    s_stab_cons = score_upper_bound(stab_std, 4.0, 22.0) if not math.isnan(stab_std) else 7.5
    ps_raw = 0.45 * s_sync + 0.35 * s_dist + 0.20 * s_stab_cons
    ps_score = quantize_ajs(ps_raw)

    # --- 4. CP: Choreography and Presentation (Frame Projection, Dynamic Energy, Visual Poise) ---
    s_open = score_range_match(avg_open, rubric.target_frame_open[0], rubric.target_frame_open[1], falloff=2.2)
    s_poise = 0.55 * s_spine + 0.45 * s_stab
    cp_raw = 0.35 * s_open + 0.35 * s_speed_flow + 0.30 * s_poise
    cp_score = quantize_ajs(cp_raw)

    total_score = round(tq_score + mm_score + ps_score + cp_score, 2)
    band = classify_wdsf_band(total_score)

    def _f(v: float, d: int = 2, u: str = "") -> str:
        return f"{v:.{d}f}{u}" if not math.isnan(v) else "N/A"

    # Judge remarks per criterion
    tq_note = (
        f"상체 축 {_f(avg_spine, 1, '°')} / 어깨 기울기 {_f(avg_tilt, 1, '°')} / 무릎 {_f(avg_knee, 1, '°')} — "
        + ("자세·하체 정렬 우수" if tq_score >= 8.0 else ("어깨 수평 및 홀드 안정화 보완 필요" if avg_tilt > rubric.max_good_shoulder_tilt_deg else "무릎 드라이브·코어 정렬 개선 권장"))
    )
    mm_note = (
        f"Rise&Fall 진폭 {_f(avg_rise_amp, 2, '%')} (권장 {rubric.target_rise_amp_pct[0]}~{rubric.target_rise_amp_pct[1]}%), "
        f"궤적 매끄러움 {rise_smooth:.1f}/10 — "
        + (f"{rubric.korean_name} 리듬감과 수직 흐름이 안정적" if mm_score >= 8.0 else f"{rubric.korean_name} 특유의 박자 강약과 수직 리듬 조절 필요")
    )
    ps_note = (
        f"커플 Rise 동기화 오차 {_f(sync_diff, 2, '%')}, 거리 변동계수(CV) {_f(dist_cv, 3)} — "
        + ("리더-팔로워 호흡 및 커넥션 매우 일관적" if ps_score >= 8.0 else "커플 중심 거리와 상승·하강 타이밍 동기화 보완 필요")
    )
    cp_note = (
        f"프레임 확장 비율 {_f(avg_open, 2, 'x')}, 평균 이동 속도 {_f(avg_speed, 1, ' px/s')} — "
        + ("시각적 라인과 무대 투사력이 균형 잡힘" if cp_score >= 8.0 else "공간 활용과 상체 쉐이프 표현력 강화 권장")
    )

    rows = [
        {
            "couple_id": couple_id,
            "dance": rubric.canonical_name,
            "dance_kr": rubric.korean_name,
            "discipline": rubric.discipline,
            "criterion_code": "TQ",
            "criterion_name": "Technical Qualities (기술적 완성도)",
            "score_10": f"{tq_score:.2f}",
            "max_score": "10.00",
            "key_metrics": f"spine={_f(avg_spine,2,'deg')}; shoulder_tilt={_f(avg_tilt,2,'deg')}; knee={_f(avg_knee,1,'deg')}; stability={_f(stab_mean,1)}",
            "judge_remark": tq_note,
        },
        {
            "couple_id": couple_id,
            "dance": rubric.canonical_name,
            "dance_kr": rubric.korean_name,
            "discipline": rubric.discipline,
            "criterion_code": "MM",
            "criterion_name": "Movement to Music (음악성 및 리듬)",
            "score_10": f"{mm_score:.2f}",
            "max_score": "10.00",
            "key_metrics": f"rise_amp={_f(avg_rise_amp,2,'%')}; smoothness={rise_smooth:.2f}; speed={_f(avg_speed,1,'px/s')}",
            "judge_remark": mm_note,
        },
        {
            "couple_id": couple_id,
            "dance": rubric.canonical_name,
            "dance_kr": rubric.korean_name,
            "discipline": rubric.discipline,
            "criterion_code": "PS",
            "criterion_name": "Partnering Skills (파트너링 및 호흡)",
            "score_10": f"{ps_score:.2f}",
            "max_score": "10.00",
            "key_metrics": f"rise_sync_diff={_f(sync_diff,2,'%')}; dist_cv={_f(dist_cv,3)}; stability_std={_f(stab_std,2)}",
            "judge_remark": ps_note,
        },
        {
            "couple_id": couple_id,
            "dance": rubric.canonical_name,
            "dance_kr": rubric.korean_name,
            "discipline": rubric.discipline,
            "criterion_code": "CP",
            "criterion_name": "Choreography & Presentation (안무 및 표현력)",
            "score_10": f"{cp_score:.2f}",
            "max_score": "10.00",
            "key_metrics": f"frame_open={_f(avg_open,2,'x')}; speed={_f(avg_speed,1,'px/s')}; spine={_f(avg_spine,2,'deg')}",
            "judge_remark": cp_note,
        },
        {
            "couple_id": couple_id,
            "dance": rubric.canonical_name,
            "dance_kr": rubric.korean_name,
            "discipline": rubric.discipline,
            "criterion_code": "TOTAL",
            "criterion_name": f"WDSF AJS Total ({band})",
            "score_10": f"{total_score:.2f}",
            "max_score": "40.00",
            "key_metrics": f"frames={len(df_bio)}; avg_criterion={total_score/4.0:.2f}/10",
            "judge_remark": f"종합 등급: {band} (TQ {tq_score:.2f} / MM {mm_score:.2f} / PS {ps_score:.2f} / CP {cp_score:.2f})",
        },
    ]

    summary = {
        "couple_id": couple_id,
        "dance": rubric.canonical_name,
        "dance_kr": rubric.korean_name,
        "discipline": rubric.discipline,
        "TQ": tq_score,
        "MM": mm_score,
        "PS": ps_score,
        "CP": cp_score,
        "TOTAL": total_score,
        "band": band,
        "frames": len(df_bio),
    }
    return pd.DataFrame(rows), summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="WDSF AJS (Absolute Judging System) Automated Scoring Sheet Generator"
    )
    parser.add_argument(
        "--bio",
        type=str,
        default="analysis_output/3_biomechanics.csv",
        help="3단계 생체역학 CSV 경로 (기본값: analysis_output/3_biomechanics.csv)",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="analysis_output/7_wdsf_judging_sheet.csv",
        help="출력 심사 채점표 CSV 경로 (기본값: analysis_output/7_wdsf_judging_sheet.csv)",
    )
    parser.add_argument(
        "--couple",
        type=str,
        default="C-001",
        help="커플 식별 번호 (예: C-001, L-005)",
    )
    parser.add_argument(
        "--dance",
        type=str,
        default="Waltz",
        help="종목명 (Standard: Waltz, Tango, VienneseWaltz, SlowFoxtrot, Quickstep / Latin: ChaChaCha, Samba, Rumba, PasoDoble, Jive)",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="기존 채점표 CSV에 새 커플/종목 결과를 누적 추가",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    bio_path = Path(args.bio)
    out_path = Path(args.out)

    if not bio_path.exists():
        print(f"[에러] 생체역학 CSV 파일이 존재하지 않습니다: {bio_path}", file=sys.stderr)
        return 1

    try:
        rubric = resolve_dance_rubric(args.dance)
    except ValueError as exc:
        print(f"[에러] {exc}", file=sys.stderr)
        return 1

    df_bio = pd.read_csv(bio_path)
    df_sheet, summary = evaluate_wdsf_ajs(df_bio, args.couple, rubric)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.append and out_path.exists():
        df_prev = pd.read_csv(out_path)
        df_combined = pd.concat([df_prev, df_sheet], ignore_index=True)
        df_combined.to_csv(out_path, index=False, encoding="utf-8-sig")
    else:
        df_sheet.to_csv(out_path, index=False, encoding="utf-8-sig")

    print("=" * 72)
    print(f"  WDSF AJS 심사 채점표 생성 완료 [{summary['couple_id']} · {summary['dance']} ({summary['dance_kr']}, {summary['discipline']})]")
    print("=" * 72)
    print(f"  - TQ (Technical Qualities)        : {summary['TQ']:5.2f} / 10.00")
    print(f"  - MM (Movement to Music)          : {summary['MM']:5.2f} / 10.00")
    print(f"  - PS (Partnering Skills)          : {summary['PS']:5.2f} / 10.00")
    print(f"  - CP (Choreography & Presentation): {summary['CP']:5.2f} / 10.00")
    print("-" * 72)
    print(f"  - WDSF AJS 합계                   : {summary['TOTAL']:5.2f} / 40.00  [{summary['band']}]")
    print(f"  - 저장 경로                       : {out_path}")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
