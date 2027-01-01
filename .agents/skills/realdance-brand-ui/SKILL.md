---
name: realdance-brand-ui
description: RealDance AI 웹 대시보드(index.html, styles.css, app.js)의 브랜드 스타일, Pretendard/Noto Sans KR 타이포그래피, 저강도 그림자·그라데이션, 8px 여백 리듬을 일관되게 유지하는 UI 작업 스킬. RealDance AI 웹 UI를 수정하거나 새 섹션·카드를 추가할 때 항상 적용한다.
---

# RealDance AI Brand & Layout Skill

이 스킬은 RealDance AI 댄스스포츠 생체역학 대시보드의 UI/UX를 수정하거나 확장할 때 반드시 지켜야 하는 디자인 규칙과 검증 절차를 정의합니다. 세부 토큰 명세는 루트의 `DESIGN.md`를 단일 기준(Source of Truth)으로 삼습니다.

## 1. 작업 전 필수 확인

1. `DESIGN.md`와 `styles.css`의 `:root` 토큰을 먼저 확인합니다.
2. 새 CSS 클래스를 추가할 때 하드코딩된 `px` 여백·색상·그림자를 넣지 말고, 기존 `:root` 변수를 재사용합니다.
3. `index.html`에 임의의 인라인 `style="..."`으로 `font-family`, `box-shadow`, `gradient`를 추가하지 않습니다.

## 2. 핵심 브랜드 스타일 규칙

- **타이포그래피:**
  - UI/본문/폼 요소는 반드시 `var(--font-sans)` (`Pretendard Variable`, `Pretendard`, `Noto Sans KR`)를 사용합니다.
  - KPI 수치, 각도/거리 표 셀, 타임코드만 `var(--font-mono)` (`JetBrains Mono`)를 사용하며 `tabular-nums`를 유지합니다.
- **컬러 & 시맨틱 매핑:**
  - 워크스페이스 표면: `--bg-page` (`#FAFAF8`), `--bg-surface` (`#FFFFFF`), `--bg-subtle` (`#F3F3EF`)
  - 히어로 쇼케이스: 딥 옵시디언(`#121723`) + 샴페인 골드(`--gold: #C6A15B`)
  - 생체역학 시맨틱: Leader `--leader` (`#0B6396`), Follower `--follower` (`#B8293D`), 안정성/우수 `--stability` (`#156F45`)
- **그림자·그라데이션 절제:**
  - 기본 카드(`.surface-panel`, `.kpi-card`, `.consult-sheet`)는 `box-shadow: none` + `1px solid var(--border-hairline)`로 경계를 구분합니다.
  - 인터랙션/미디어/모달 그림자는 `--shadow-subtle`, `--shadow-media`, `--shadow-modal` 토큰만 허용합니다.
  - 다크 배경 위 보라색/네온 글로우, 헤드라인 위 펄스 배지, 그라데이션 텍스트, 3단 이상 중첩 카드를 금지합니다.
- **8px 여백 리듬 프로그램:**
  - 섹션 간격은 `var(--section-gap)`, 그리드 갭은 `var(--grid-gap)`, 카드 패딩은 `var(--card-pad)`, 컨테이너 좌우 여백은 `var(--container-pad-x)`를 사용해 헤더·히어로·메인·푸터의 수직 그리드 축(`1200px`)을 일치시킵니다.
  - 모바일(`<= 760px`)은 `:root` 여백 토큰 오버라이드로 일괄 축소합니다.

## 3. 수정 후 검증 체크리스트

1. **CSS 문법 검사:** 중괄호 균형 및 미정의 `var(--...)` 참조가 없는지 확인합니다.
2. **반응형 레이아웃 확인:** 데스크톱(`1280px+`)과 모바일(`<= 760px`)에서 수평 스크롤이나 요소 겹침이 없는지 확인합니다.
3. **키보드 접근성:** 버튼·탭·입력 필드에 `:focus-visible` 포커스 링이 정상 표시되는지 확인합니다.
4. **인쇄 대응:** `@media print`에서 불필요한 네비게이션이 숨겨지고 상담해설지/리포트가 깔끔히 출력되는지 확인합니다.
