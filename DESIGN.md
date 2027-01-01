# RealDance AI Design System (`DESIGN.md`)

> **Brand Slogan:** 감각으로 추던 춤, 데이터로 증명하다.  
> **Visual Direction:** Swiss-Korean Editorial Studio × Obsidian & Champagne Gold Ballroom Precision

---

## 1. 브랜드 원칙 (Brand Principles)

1. **데이터의 객관성 우선 (Function-Driven Precision)**  
   장식적 과장이나 과도한 광원/그림자 대신, 1px 헤어라인 보더·정돈된 표·실시간 텔레메트리 그래프로 심사위원과 댄서가 한눈에 수치를 신뢰할 수 있게 합니다.
2. **절제된 대비 (Obsidian Hero × Warm Paper Workspace)**  
   첫 화면 히어로는 볼룸의 격식을 담은 딥 옵시디언(`#121723`)과 샴페인 골드(`#C6A15B`)로 브랜드 아이덴티티를 각인하고, 실제 분석 워크스페이스는 눈의 피로가 적은 웜 페이퍼(`#FAFAF8`)와 순백 표면(`#FFFFFF`)으로 가독성을 극대화합니다.
3. **일관된 8px 리듬과 플랫 엘레베이션 (Flat & Breathable)**  
   모든 패딩·마진·그리드 간격은 8px 기반 토큰을 따르며, 카드 그림자와 그라데이션은 최소화하여 인쇄된 공식 심사 리포트 같은 정밀함을 유지합니다.

---

## 2. 컬러 시스템 (Color Palette & Semantic Tokens)

### 2.1 Surface & Ink (Light Workspace)
| Token | Hex | 용도 |
| :--- | :--- | :--- |
| `--bg-page` | `#FAFAF8` | 전체 워크스페이스 캔버스 배경 (Warm Off-White) |
| `--bg-surface` | `#FFFFFF` | 카드(`.surface-panel`), 테이블, 모달, 상담해설지 표면 |
| `--bg-subtle` | `#F3F3EF` | 보조 박스, 피드백 카드, 테이블 헤더, 드롭존 배경 |
| `--bg-video` | `#111317` | 비디오 스테이지 캔버스 |
| `--ink-primary` | `#18181B` | 주요 제목, 본문, 강조 버튼(`--accent-dark`) |
| `--ink-secondary` | `#52525B` | 설명 문구, 보조 라벨, 테이블 셀 텍스트 |
| `--ink-muted` | `#71717A` | 메타 정보, 캡션, 단위, 비활성 텍스트 |
| `--border-hairline` | `#E4E4DF` | 기본 카드·구분선·테이블 1px 헤어라인 |
| `--border-strong` | `#C9C9C1` | 입력 필드, 버튼 테두리, 강조 구분선 |

### 2.2 Brand & Biomechanics Semantic Accents
| Token | Hex / Value | 의미 |
| :--- | :--- | :--- |
| `--gold` | `#C6A15B` | RealDance AI 브랜드 포인트 (히어로 CTA, 넘버링, 캡션 타이틀) |
| `--leader` | `#0B6396` | Leader(리더) 궤적·지표·포커스 링 (`--leader-soft`: `rgba(11, 99, 150, 0.09)`) |
| `--follower` | `#B8293D` | Follower(팔로워) 궤적·지표·녹화 버튼 (`--follower-soft`: `rgba(184, 41, 61, 0.09)`) |
| `--stability` | `#156F45` | 프레임 안정성·우수 등급(S/A)·승인 상태 (`--stability-soft`: `rgba(21, 111, 69, 0.09)`) |

### 2.3 Hero Showcase Surface (Dark Ballroom Stage)
- 배경: `#121723 → #151A26` 초저대비 리니어 그라데이션 + 우상단 `rgba(198, 161, 91, 0.06)` 미세 골드 광원
- 텍스트: `#FAF8F4` (헤드라인), `rgba(244, 241, 234, 0.78)` (본문), `rgba(244, 241, 234, 0.64)` (메타)

---

## 3. 타이포그래피 (Typography System)

시스템 기본 폰트 혼용을 금지하고, 전 UI 요소(`body`, `button`, `input`, `select`, `textarea`)에 통일된 웹폰트 스택을 적용합니다.

| Role | Token | Font Stack | 특징 |
| :--- | :--- | :--- | :--- |
| **UI / 본문 / 제목** | `--font-sans` | `"Pretendard Variable", "Pretendard", "Noto Sans KR", -apple-system, BlinkMacSystemFont, "Apple SD Gothic Neo", sans-serif` | 한글/영문 혼용 시 균일한 자간·무게감, `tabular-nums` 기본 적용 |
| **수치 / 코드 / 타임코드** | `--font-mono` | `"JetBrains Mono", "Pretendard Variable", "Pretendard", "Noto Sans KR", monospace` | KPI 수치, 각도/거리 테이블, 세그먼트 타임코드 |

### 타입 스케일
- **Hero H1:** `clamp(1.95rem, 3.2vw, 2.75rem)`, `700`, `line-height: 1.24`, `letter-spacing: -0.03em`
- **Section H2 (`.page-intro h2`):** `1.5rem`, `700`, `letter-spacing: -0.025em`
- **Panel H3 (`.panel-title`):** `1rem`, `700`, `letter-spacing: -0.015em`
- **KPI Value:** `1.65rem`, `700`, `--font-mono`, `letter-spacing: -0.03em`
- **Body / Copy:** `0.875rem ~ 0.96rem`, `line-height: 1.6 ~ 1.72`
- **Label / Meta:** `0.72rem ~ 0.8rem`, `500 ~ 600`

---

## 4. 여백 리듬 프로그램 (8px Spacing System)

모든 레이아웃 여백은 `:root`의 8px 기반 스케일 토큰만 사용합니다.

| Token | Value | 적용 영역 |
| :--- | :--- | :--- |
| `--space-1` | `4px` | 미세 요소 간격, 라벨-값 갭 |
| `--space-2` | `8px` | 버튼 그룹, 칩, 카드 내부 소항목 간격 |
| `--space-3` | `12px` | 컨트롤 바, 세그먼트 그리드 갭, 패널 헤더 갭 |
| `--space-4` | `16px` | 기본 패딩, 패널 헤더 하단 마진, 입력 그룹 |
| `--space-5` | `20px` | 헤더 요소 갭, KPI 상하 패딩, 배너 좌우 패딩 |
| `--space-6` | `24px` | 카드 기본 패딩(`--card-pad`), 그리드 갭(`--grid-gap`), 스위처 하단 마진 |
| `--space-7` | `32px` | 섹션 분리, 모달 패딩, 히어로 필러 간격 |
| `--space-8` | `40px` | 메인 컨테이너 상단 패딩, 히어로 그리드 갭 |
| `--space-9` | `56px` | 히어로/메인 컨테이너 하단 여유 여백 |

### 반응형 여백 자동 스케일 (`@media (max-width: 760px)`)
- `--container-pad-x`: `28px → 16px`
- `--card-pad`: `24px → 18px`
- `--card-pad-sm`: `16px → 14px`
- `--section-gap`: `28px → 20px`
- `--grid-gap`: `24px → 16px`

---

## 5. 엘레베이션 & 경계선 규칙 (Elevation & Border Discipline)

- **카드 기본 그림자 금지:** `--shadow-card: none` — 표면 구분은 `1px solid var(--border-hairline)`로 처리합니다.
- **최소 허용 그림자 (절반 이하 절제 원칙):**
  - `--shadow-subtle`: `0 1px 3px rgba(20, 24, 31, 0.03)` (인터랙티브 카드 hover)
  - `--shadow-media`: `0 8px 18px rgba(0, 0, 0, 0.16)` (히어로 메인 비주얼 프레임)
  - `--shadow-modal`: `0 8px 20px rgba(15, 23, 42, 0.10)` (인증 모달)
- **모서리 반경:** `--radius-sm: 4px` (버튼·입력·배지), `--radius-md: 6px` (카드·KPI 스트립·스위처), `--radius-lg: 8px` (모달·리본).

---

## 6. 레이아웃 그리드 & 핵심 컴포넌트 규격

- **컨테이너 최대 폭:** `1200px` (`margin: 0 auto`, 좌우 `var(--container-pad-x)`), 헤더·히어로·메인·푸터가 동일한 수직 그리드 축을 공유합니다.
- **KPI 스트립 (`.kpi-strip`):** 4열 단일 외곽 보더 + `1px` 내부 헤어라인 구분선 (데스크톱 4열 → `980px` 2열 → `600px` 1열).
- **워크스페이스 그리드 (`.workspace-grid`):** 좌 `1.15fr` (영상 스테이지) : 우 `1fr` (실시간 3단 텔레메트리 그래프), `980px` 이하 1열 스택.
- **3-코너 스위처 (`.subcorner-bar`):** 영상 직하단에 배치해 `01 AI 코칭`, `02 구간 분석`, `03 심판위원 상담해설지`를 단일 화면 깊이로 전환합니다.
- **접근성 포커스:** 모든 인터랙티브 버튼·탭·입력에 `:focus-visible` (`2px solid var(--leader)`, `outline-offset: 2px`)을 제공합니다.

---

## 7. Do / Don't 체크리스트

- **Do:** 모든 패딩/마진/갭에 `--space-*`, `--card-pad`, `--section-gap`, `--grid-gap` 토큰 사용
- **Do:** 숫자와 각도/거리/시간 지표는 `--font-mono` + `tabular-nums`로 정렬 유지
- **Don't:** 다크 배경 위 보라색/네온 글로우, 헤드라인 위 장식용 펄스 배지(pill), 과도한 중첩 카드(3단 이상) 사용 금지
- **Don't:** 컴포넌트마다 임의의 `box-shadow`나 강한 `linear-gradient`/`radial-gradient` 추가 금지
