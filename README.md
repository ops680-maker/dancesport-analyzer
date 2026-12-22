# Dancesport Analyzer — 6-Stage AI Biomechanics Pipeline & Vercel Web Tester

[![Deploy with Vercel](https://vercel.com/button)](https://vercel.com/new/clone?repository-url=https%3A%2F%2Fgithub.com%2Fops680-maker%2Fdancesport-analyzer)

댄스스포츠 영상(`waltz_sample.mp4` 등)을 입력받아 **YOLOv8-Pose + ByteTrack + 의상 색상 Re-ID → 뼈 길이 제약/스플라인/2D 칼만 복원 → 생체역학 지표 계산 → 대시보드 영상 렌더링 → FFmpeg 오디오 병합 → A4 1장 한글 PDF 코칭 리포트 생성**까지 6단계를 자동 실행하는 파이프라인과, **Vercel에서 즉시 테스트 가능한 인터랙티브 웹 대시보드**입니다.

---

## Vercel 웹 테스트 기능

GitHub 저장소를 Vercel에 연결(Import)하면 별도 빌드 설정 없이 바로 배포됩니다.

1. **데모 분석 대시보드**: 내장된 `waltz_sample.mp4` 6단계 분석 결과(H.264 대시보드 영상, 클릭 시점 이동 지원 실시간 동기화 그래프, Leader/Follower 비교표, 맞춤형 코칭 피드백, A4 PDF 미리보기·다운로드)를 즉시 확인할 수 있습니다.
2. **내 영상 AI 포즈 테스트 (브라우저 실행)**: 외부 서버 업로드 없이 브라우저 내 **MediaPipe Pose(WebGL/WASM)** 로 사용자의 `.mp4`/`.webm`/`.mov` 영상에서 실시간 스켈레톤 및 생체역학 지표를 추출하고 CSV 다운로드 및 A4 인쇄/PDF 저장을 수행합니다.
3. **로컬 CSV 리포트 뷰어**: 로컬 Python 파이프라인이 생성한 `3_biomechanics.csv` 파일을 드래그 앤 드롭하면 인터랙티브 그래프와 코칭 요약을 즉시 생성합니다.

> **참고**: `PyTorch + YOLOv8 + OpenCV + FFmpeg` 기반 전체 6단계 ML 파이프라인은 Vercel Serverless 번들 제한(250MB)을 초과하므로, 정밀 오프라인 분석은 아래 로컬 Python CLI를 사용하고, 웹 테스트·결과 공유·브라우저 실시간 포즈 체험은 Vercel 웹 앱에서 수행하도록 하이브리드 구조로 구성했습니다.

---

## 로컬 Python 6단계 파이프라인 실행 방법

```bash
# 1. 가상환경 생성 및 활성화
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. 패키지 설치
pip install -r requirements.txt

# 3. FFmpeg 설치 (오디오 병합용)
# macOS: brew install ffmpeg
# Ubuntu/Debian: sudo apt-get install -y ffmpeg fonts-nanum
# Windows: winget install Gyan.FFmpeg

# 4. 6단계 파이프라인 실행
python dancesport_pipeline.py --video waltz_sample.mp4 --out analysis_output --model yolov8m-pose.pt

# 5. WDSF AJS 심사 채점표 생성 (왈츠 / 라틴 차차차 등 10종목 지원)
python wdsf_judging.py --bio analysis_output/3_biomechanics.csv --out analysis_output/7_wdsf_judging_sheet.csv --couple C-001 --dance Waltz
python wdsf_judging.py --dance ChaChaCha --couple L-005
```

### 산출물 (`analysis_output/`)
1. `1_raw_keypoints.csv` — YOLOv8-Pose + ByteTrack + 의상 색상 Re-ID 원본 키포인트
2. `2_restored_keypoints.csv` — 뼈 길이 제약 + 3차 스플라인 + 2D 칼만 RTS 복원 키포인트
3. `3_biomechanics.csv` — Rise & Fall, 어깨 기울기, 상체 수직도, 무릎/팔꿈치 각도, 커플 동기화, 안정성 점수
4. `5_dancesport_dashboard_with_audio.mp4` — 스켈레톤·실시간 그래프 대시보드(FFmpeg 오디오 병합)
5. `6_coaching_report.pdf` — 미니 그래프·비교표·스냅샷·코칭 피드백 포함 A4 1장 한글 PDF 리포트
6. `7_wdsf_judging_sheet.csv` — WDSF AJS 4대 영역(TQ · MM · PS · CP, 40점 만점) 종목별 심사 채점표
