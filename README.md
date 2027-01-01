# 댄스스포츠 AI 자동 분석 및 WDSF 심사 지원 시스템 (`dancesport_analyzer`)

[![Deploy with Vercel](https://vercel.com/button)](https://vercel.com/new/clone?repository-url=https%3A%2F%2Fgithub.com%2Fops680-maker%2Fdancesport-analyzer)

댄스스포츠(스탠다드·라틴) 영상에서 커플의 자세와 움직임을 자동으로 추출·복원·분석하고, **국제댄스스포츠연맹(WDSF)의 절대평가 심사 기준(AJS)**과 연계하여 객관적인 코칭 피드백(PDF) 및 심판 보조 자료(CSV)를 생성하는 통합 파이프라인입니다.

---

## 📌 1. 프로젝트 개요

* **목적:** 클로즈 홀드(Close Hold) 및 고속 회전 시 발생하는 **두 사람의 관절 겹침(Occlusion)** 및 **리더/팔로워 ID 뒤바뀜(ID Switch)** 문제를 최소화하고, 정량적 생체역학 데이터와 심사 기준을 결합합니다.
* **핵심 기술:** `YOLOv8-Pose` + `ByteTrack` + 의상 색상 히스토그램(HSV Re-ID) + 생체역학 뼈 길이 제약 + 3차 스플라인 보간 + 2D 칼만 필터
* **최종 산출물:** 관절 좌표 CSV 2종, 생체역학 수치 CSV, 오디오 포함 실시간 대시보드 영상(MP4), 미니 그래프 포함 A4 1장 PDF 피드백 리포트, WDSF 기반 심사 채점표(CSV), Vercel 인터랙티브 웹 대시보드

---

## 🏗️ 2. 시스템 아키텍처 (7단계 통합 파이프라인)

```text
[원본 영상: waltz_sample.mp4]
        │
        ▼  1단계: YOLOv8-Pose + ByteTrack + 의상 색상(HSV) Re-ID
[1_raw_keypoints.csv]  (Leader / Follower 17개 관절 x, y, conf)
        │
        ▼  2단계: 신뢰도 필터 + 팔·다리·어깨 뼈 길이 제약 + 3차 스플라인 + 2D 칼만 필터
[2_restored_keypoints.csv]  (가려진 관절 복원 및 보간 정보 기록)
        │
        ▼  3단계: 생체역학 지표 계산
[3_biomechanics.csv]  (상체 기울기, 양쪽 팔꿈치 각도, 무릎 각도, Rise & Fall, 커플 중심 거리)
        │
        ├──▶ 4·5단계: 복원 스켈레톤 오버레이 + 실시간 그래프 + FFmpeg 오디오 병합
        │    [5_dancesport_dashboard_with_audio.mp4]
        │
        ├──▶ 6단계: ReportLab + Matplotlib 메모리 버퍼 렌더링
        │    [6_coaching_report.pdf]  (A4 1장: 요약 표 + 3단 미니 그래프 + 피드백 카드)
        │
        └──▶ 7단계: WDSF AJS 4대 영역 기준 환산 (`wdsf_judging.py`)
             [7_wdsf_judging_sheet.csv]  (AI 참고 점수 + 심판 수기 입력란)
```

---

## 📂 3. 프로젝트 폴더 구조

```text
dancesport_analyzer/
├── README.md                 # 프로젝트 안내 문서
├── requirements.txt          # 필수 파이썬 패키지 목록
├── dancesport_pipeline.py    # 1~7단계 통합 CLI 실행 스크립트
├── wdsf_judging.py           # 7단계 WDSF 심사 채점표 생성 모듈
├── waltz_sample.mp4          # 분석 대상 원본 영상 (사용자 배치)
├── index.html                # Vercel 인터랙티브 웹 대시보드 & WDSF 심사 UI
├── styles.css                # 웹 대시보드 스타일시트
├── app.js                    # 영상 동기화 그래프, 브라우저 AI 포즈 테스트, WDSF 채점 엔진
├── vercel.json               # Vercel 정적 배포 설정
└── analysis_output/          # 실행 시 자동 생성되는 결과 폴더
    ├── 1_raw_keypoints.csv
    ├── 2_restored_keypoints.csv
    ├── 3_biomechanics.csv
    ├── 5_dancesport_dashboard_with_audio.mp4
    ├── 6_coaching_report.pdf
    └── 7_wdsf_judging_sheet.csv
```

---

## ⚙️ 4. 설치 및 실행 방법

### 4.1 사전 요구사항

* Python 3.9 이상 권장
* **FFmpeg** (오디오 트랙 자동 병합용; 미설치 시 무음 영상으로 자동 유지)
  * Windows: `winget install Gyan.FFmpeg`
  * macOS: `brew install ffmpeg`
  * Ubuntu/Colab: `sudo apt-get -y install ffmpeg fonts-nanum`

### 4.2 패키지 설치

```sh
pip install -r requirements.txt
```

### 4.3 파이프라인 실행

```sh
# 1) 기존 가로형(16:9) 대시보드 출력 (1~7단계 전체 분석 + A4 PDF 리포트 + WDSF 심사 채점표)
python dancesport_pipeline.py --video waltz_sample.mp4 --out analysis_output

# 2) 유튜브 쇼츠용 세로형(9:16, 1080x1920) 대시보드 출력
python dancesport_pipeline.py --video waltz_sample.mp4 --out analysis_output --shorts

# 3) 모델·종목·커플 ID 지정 실행
python dancesport_pipeline.py --video waltz_sample.mp4 --out analysis_output --model yolov8m-pose.pt --couple C-001 --dance Waltz

# 4) 7단계 WDSF 심사 채점표 단독 재실행 (지원 종목: Waltz, Tango, Rumba, ChaChaCha)
python wdsf_judging.py --bio analysis_output/3_biomechanics.csv --out analysis_output/7_wdsf_judging_sheet.csv --couple C-001 --dance Waltz
python wdsf_judging.py --dance ChaChaCha --couple L-005
```

### 4.4 Vercel 웹 테스트 대시보드

GitHub 저장소를 Vercel에 Import하면 `vercel.json` 설정으로 별도 빌드 구성 없이 즉시 배포됩니다.
* **데모 분석 대시보드:** H.264 대시보드 영상·그래프 동기화, Leader/Follower 요약표, A4 PDF 미리보기 및 WDSF AJS 심판 점수 수기 입력·CSV 다운로드 지원
* **내 영상 AI 포즈 테스트:** 브라우저 내 MediaPipe Pose(WebGL/WASM)로 사용자 영상 직접 분석
* **로컬 CSV 리포트 뷰어:** 로컬에서 생성한 `3_biomechanics.csv` 드래그 앤 드롭 시각화

---

## 🧠 5. 핵심 알고리즘 요약

### 5.1 ID Switch 방지 (의상 색상 Re-ID)

* ByteTrack의 `track_buffer`를 확장해 일시적인 가림 구간에서도 기존 ID를 안정적으로 유지합니다.
* 댄서의 몸통 영역에서 추출한 **HSV 색상 히스토그램**을 EMA(지수이동평균) 갤러리로 관리하고, 회전 후 새 ID가 발급되면 색상 유사도와 공간 연속성 기반 헝가리안 매칭으로 역할(Leader / Follower)을 자동 복구합니다.

### 5.2 생체역학 뼈 길이 제약 및 관절 복원

* **기준 길이:** 양 끝 관절 신뢰도가 높은 프레임들의 중앙값(Median)을 기준 뼈 길이로 산출합니다.
* **부위별 허용 오차:**
  * **팔(상완·전완) & 다리(허벅지·종아리):** 비정상적 과신전 발생 시 말단 관절 이상치 제거 및 사후 투영 제약 적용
  * **양 어깨 너비:** 회전 시 단축 현상(Foreshortening)을 고려한 대칭 범위 제약 적용
* **보간·필터링:** 오류 및 가림 구간을 `NaN` 처리 후 **3차 스플라인 보간(Cubic Spline)**으로 메우고, **2D 등속도 칼만 필터(RTS 스무더)**로 미세한 떨림(지터)을 다듬습니다.

---

## 🏆 6. WDSF(AJS) 국제 심사 기준 연계 체계

2D 영상 기반 분석의 특성을 고려하여 **AI 정량 수치 보조 + 심판 정성 평가**의 하이브리드 구조를 사용합니다.

| WDSF 평가 영역 | 비중 | AI 연동 지표 | 평가 방식 |
| :--- | :---: | :--- | :--- |
| **1. Technical Quality (TQ)** | 25% | `torso_tilt_deg` 표준편차, `elbow_deg` 표준편차 | **AI 참고 점수 + 심판 확정** |
| **2. Movement to Music (MM)** | 25% | 오디오 파형(FFmpeg 병합본) + 동작 주기성 | **심판 직접 평가** |
| **3. Partnering Skill (PS)** | 25% | `couple_center_dist_px` 변동률(CV%) | **AI 참고 점수 + 심판 확정** |
| **4. Choreography & Presentation (CP)** | 25% | 커플 중심 좌표(`center_x, y`) 이동 궤적 | **심판 직접 평가** |

---

## 🚀 7. 향후 확장 방향

* **2D vs 3D 교차 검증:** 4D-Humans (HMR 2.0) 기반 3D 좌표와 YOLOv8-Pose 2D 좌표 간 상관계수 및 오차(MAE) 검증
* **숏폼 콘텐츠 자동화 (✅ 지원):** `--shorts` (9:16 세로 레이아웃, `1080×1920`) 옵션으로 유튜브 쇼츠·릴스용 분석 영상 제작 (`5_dancesport_dashboard_shorts_with_audio.mp4`)
* **태블릿 심사 웹 UI 고도화:** 다수 커플 일괄 채점 및 WDSF 라운드별 순위 집계 기능 확장
