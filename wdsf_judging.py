#!/usr/bin/env python3
"""
WDSF AJS 기반 댄스스포츠 심사 채점표 생성기 (wdsf_judging.py)
--------------------------------------------------------------
3_biomechanics.csv의 리더·팔로워 변동성(표준편차)과 커플 중심 거리 CV%를
종목별 임계값(DANCE_RULES)에 따라 0~10점 AI 참고 점수로 환산하고,
심판 최종 점수 입력란(Judge_Final_Score(10))을 포함한
7_wdsf_judging_sheet.csv를 생성합니다.
"""

import argparse
import os
import numpy as np
import pandas as pd

# 종목별 WDSF AI 참고 점수 환산 임계값 (값이 작을수록 높은 점수)
DANCE_RULES = {
    "Waltz": {
        "tilt": [(3.0, 9.5), (5.0, 8.5), (7.5, 7.0), (10.5, 5.5)],
        "elbow": [(7.0, 9.5), (11.0, 8.5), (16.0, 7.0), (22.0, 5.5)],
        "cv": [(10.0, 9.5), (16.0, 8.5), (23.0, 7.0), (32.0, 5.5)],
    },
    "Tango": {
        "tilt": [(2.5, 9.5), (4.5, 8.5), (7.0, 7.0), (10.0, 5.5)],
        "elbow": [(6.5, 9.5), (10.0, 8.5), (15.0, 7.0), (21.0, 5.5)],
        "cv": [(9.0, 9.5), (15.0, 8.5), (22.0, 7.0), (30.0, 5.5)],
    },
    "Rumba": {
        "tilt": [(4.5, 9.5), (7.0, 8.5), (10.0, 7.0), (14.0, 5.5)],
        "elbow": [(12.0, 9.5), (18.0, 8.5), (25.0, 7.0), (34.0, 5.5)],
        "cv": [(18.0, 9.5), (28.0, 8.5), (40.0, 7.0), (55.0, 5.5)],
    },
    "ChaChaCha": {
        "tilt": [(5.0, 9.5), (8.0, 8.5), (11.5, 7.0), (15.5, 5.5)],
        "elbow": [(14.0, 9.5), (20.0, 8.5), (28.0, 7.0), (38.0, 5.5)],
        "cv": [(20.0, 9.5), (30.0, 8.5), (42.0, 7.0), (58.0, 5.5)],
    },
}


def score_from_threshold(value, thresholds):
    """측정값(표준편차/CV%)을 0~10점 스케일 참고 점수로 변환"""
    if pd.isna(value):
        return np.nan
    for limit, score in thresholds:
        if value <= limit:
            return score
    return 4.0


def _pick_series(df: pd.DataFrame, *candidates: str) -> pd.Series:
    """호환 컬럼명 중 존재하는 첫 번째 컬럼을 반환 (없으면 NaN 시리즈)"""
    for col in candidates:
        if col in df.columns:
            return pd.to_numeric(df[col], errors="coerce")
    return pd.Series([np.nan] * len(df), dtype=float)


def _pair_avg(a: float, b: float) -> float:
    vals = [v for v in (a, b) if not pd.isna(v)]
    if not vals:
        return np.nan
    return round(float(np.mean(vals)), 2)


def _fmt_metric(val: float, suffix: str = "°") -> str:
    return f"{val:.1f}{suffix}" if not pd.isna(val) else "N/A"


def build_wdsf_judging_sheet(
    bio_csv="analysis_output/3_biomechanics.csv",
    output_csv="analysis_output/7_wdsf_judging_sheet.csv",
    couple_id="C-001",
    dance_style="Waltz",
):
    if not os.path.exists(bio_csv):
        raise FileNotFoundError(f"생체역학 분석 파일을 찾을 수 없습니다: {bio_csv}")

    rules = DANCE_RULES.get(dance_style, DANCE_RULES["Waltz"])
    df = pd.read_csv(bio_csv)

    # 1. Leader / Follower 변동성 및 커플 중심 거리 CV 계산
    #    (표준 컬럼명과 dancesport_pipeline.py 출력 컬럼명 모두 자동 호환)
    l_tilt_std = _pick_series(df, "Leader_torso_tilt_deg", "leader_spine_lean_deg").std()
    f_tilt_std = _pick_series(df, "Follower_torso_tilt_deg", "follower_spine_lean_deg").std()

    l_elbow_l = _pick_series(df, "Leader_left_elbow_deg", "leader_left_elbow_deg", "leader_avg_elbow_deg").std()
    l_elbow_r = _pick_series(df, "Leader_right_elbow_deg", "leader_right_elbow_deg", "leader_avg_elbow_deg").std()
    l_elbow_std = _pair_avg(l_elbow_l, l_elbow_r)

    f_elbow_l = _pick_series(df, "Follower_left_elbow_deg", "follower_left_elbow_deg", "follower_avg_elbow_deg").std()
    f_elbow_r = _pick_series(df, "Follower_right_elbow_deg", "follower_right_elbow_deg", "follower_avg_elbow_deg").std()
    f_elbow_std = _pair_avg(f_elbow_l, f_elbow_r)

    dist_series = _pick_series(df, "couple_center_dist_px", "couple_distance_px")
    dist_mean = dist_series.mean()
    dist_cv = (dist_series.std() / dist_mean * 100.0) if (not pd.isna(dist_mean) and dist_mean > 0) else np.nan

    # 2. AI 참고 점수 환산
    tq_balance = _pair_avg(
        score_from_threshold(l_tilt_std, rules["tilt"]),
        score_from_threshold(f_tilt_std, rules["tilt"]),
    )
    tq_frame = _pair_avg(
        score_from_threshold(l_elbow_std, rules["elbow"]),
        score_from_threshold(f_elbow_std, rules["elbow"]),
    )
    tq_ai_total = _pair_avg(tq_balance, tq_frame)
    ps_ai_score = score_from_threshold(dist_cv, rules["cv"])

    # 3. WDSF 4대 영역 심사 시트 구성
    rows = [
        {
            "Couple_ID": couple_id,
            "Dance": dance_style,
            "WDSF_Criterion": "1. Technical Quality (TQ)",
            "Sub_Item": "Balance & Posture (축 안정성)",
            "AI_Metric": f"L:{_fmt_metric(l_tilt_std)} / F:{_fmt_metric(f_tilt_std)}",
            "AI_Ref_Score(10)": tq_balance,
            "Judge_Final_Score(10)": "",
            "Notes": "회전 중 코어·하체 지지 확인",
        },
        {
            "Couple_ID": couple_id,
            "Dance": dance_style,
            "WDSF_Criterion": "1. Technical Quality (TQ)",
            "Sub_Item": "Frame & Hold (팔꿈치 유지)",
            "AI_Metric": f"L:{_fmt_metric(l_elbow_std)} / F:{_fmt_metric(f_elbow_std)}",
            "AI_Ref_Score(10)": tq_frame,
            "Judge_Final_Score(10)": "",
            "Notes": f"TQ AI 종합 참고: {tq_ai_total}점",
        },
        {
            "Couple_ID": couple_id,
            "Dance": dance_style,
            "WDSF_Criterion": "2. Movement to Music (MM)",
            "Sub_Item": "Timing & Musicality (박자·음악성)",
            "AI_Metric": "수동 심사",
            "AI_Ref_Score(10)": "",
            "Judge_Final_Score(10)": "",
            "Notes": "오디오 재생과 함께 템포·강약 평가",
        },
        {
            "Couple_ID": couple_id,
            "Dance": dance_style,
            "WDSF_Criterion": "3. Partnering Skill (PS)",
            "Sub_Item": "Connection & Distance (연결감)",
            "AI_Metric": f"중심거리 CV {_fmt_metric(dist_cv, '%')}",
            "AI_Ref_Score(10)": ps_ai_score,
            "Judge_Final_Score(10)": "",
            "Notes": "클로즈 홀드 간격 유지·리드/팔로우",
        },
        {
            "Couple_ID": couple_id,
            "Dance": dance_style,
            "WDSF_Criterion": "4. Choreography & Presentation (CP)",
            "Sub_Item": "Floorcraft & Expression (안무·표현)",
            "AI_Metric": "수동 심사",
            "AI_Ref_Score(10)": "",
            "Judge_Final_Score(10)": "",
            "Notes": "공간 활용, 시선, 종목 캐릭터 표현",
        },
    ]

    sheet_df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    sheet_df.to_csv(output_csv, index=False, encoding="utf-8-sig")

    print(f"\n[WDSF 심사표 생성 완료] {output_csv}")
    print(f"• 종목: {dance_style} | 커플 ID: {couple_id}")
    print(f"• AI 참고 점수 - TQ(기술/자세): {tq_ai_total}점 | PS(파트너링/거리): {ps_ai_score}점")
    return sheet_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="WDSF AJS 기반 댄스스포츠 심사 채점표 생성기")
    parser.add_argument("--bio", type=str, default="analysis_output/3_biomechanics.csv", help="3_biomechanics.csv 경로")
    parser.add_argument("--out", type=str, default="analysis_output/7_wdsf_judging_sheet.csv", help="출력 심사표 CSV 경로")
    parser.add_argument("--couple", type=str, default="C-001", help="커플 식별 번호 (예: C-001)")
    parser.add_argument(
        "--dance",
        type=str,
        default="Waltz",
        choices=list(DANCE_RULES.keys()),
        help="종목 선택 (Waltz, Tango, Rumba, ChaChaCha)",
    )
    args = parser.parse_args()

    build_wdsf_judging_sheet(
        bio_csv=args.bio,
        output_csv=args.out,
        couple_id=args.couple,
        dance_style=args.dance,
    )
