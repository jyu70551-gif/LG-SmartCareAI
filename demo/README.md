# 로컬 데모: 상담 → A/S 접수 → 기사 방문 전 리포트

세탁기 자가조치 상담 웹앱(이소은 `soeunsoeunlee/lgsmartcareai` 기반)에 **기사 방문 전 리포트 에이전트**(`as_agent/`)를 붙인 로컬 데모입니다.

## 실행

Python 3.11 이상이 필요합니다. OpenAI 키는 없어도 끝까지 동작합니다.

```powershell
cd demo
python -m venv .venv
.venv\Scripts\activate
pip install -r backend/requirements.txt -r as_agent/requirements.txt   # 처음 한 번 (5~10분)
python backend/web_app.py
```

브라우저에서 http://127.0.0.1:8765 를 엽니다. 기사 리포트는 `127.0.0.1` 또는 `localhost`로 열었을 때만 보입니다.

## 확인 순서

**에러코드(OE)로 접수**
1. 새 상담 → 세탁기 → 모델명 `F21WDU` → 에러코드 **직접 입력** → `OE`
2. 증상 기록: 구매 시기 `2026-06-01`, 증상 유형 **급수·배수 이상**, 작동 단계 **배수**, 상세 증상 입력 → **증상 기록 저장**
3. **다음** → 방문 신청 **네** → 희망 날짜·시간 → **A/S 접수 신청**
4. 고객 리포트 맨 아래 **기사 방문 전 리포트 열기**
   → 긴급도 높음, 배수필터·펌프 막힘, 무상, 녹음 클립 2개

**소음으로 접수 (에러코드 없음)**
1. 새 상담 → 세탁기 → `F21WDU` → **코드 없음**
2. 증상 기록: 구매 시기 `2022-03-10`, 증상 유형 **소음·진동**, 작동 단계 **탈수**, 상세 증상 `탈수할 때 비행기 소리처럼 우웅 하는 소리가 점점 커져요.`
3. 저장 → 다음 → 네 → 날짜 → A/S 접수 신청 → 기사 방문 전 리포트 열기
   → 긴급도 보통, 드럼 베어링 마모, 유상 155,000원, 진동 추이, 녹음 클립 3개

## 저장소에 없는 것

| 자료 | 이유 | 없을 때 |
|---|---|---|
| 세탁기 매뉴얼 `데이터/세탁기 매뉴얼/manuals.zip` (535MB) | 용량, 원본 문서 | 모델별 매뉴얼 조치 안내와 에러코드 버튼이 빠짐 (직접 입력으로 진행) |
| 팀 DCX 분석 데이터 `as_agent/data/dcx/` | 커뮤니티 원문·링크 | 리포트의 "비슷한 고객 사례" 칸만 빠짐 |
| 녹음 원본 `file_summary.zip` (3.4GB) | 용량 | 데모는 `as_agent/data/sound/clips/`의 녹음 1회분으로 동작 |

팀 내부에서 받은 매뉴얼과 DCX 데이터를 위 경로에 넣으면 전체 기능이 켜집니다 (DCX는 `python as_agent/cases.py --build <tagged.csv>`).

## 데이터 출처

- 녹음: Hu, Y., He, X., Gao, C., Lu, Z., Zhang, Y. *The audio dataset of washing machine*. Mendeley Data, V1, 2022. https://doi.org/10.17632/r9984s6rxd.1 (CC BY 4.0)
- ThinQ 로그 수치, 이상음 특징, 부품 재고·가격, 보증 규칙은 시연용 가정값입니다.

자세한 구조와 한계는 [as_agent/README.md](as_agent/README.md)를 참고하세요.
