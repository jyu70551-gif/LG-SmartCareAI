# LG-SmartCareAI

LG전자 AX 5팀 프로젝트입니다. 작업 규칙은 [AGENTS.md](AGENTS.md), 문서는 [docs/](docs/)에 있습니다.

| 폴더 | 내용 | 담당 |
| --- | --- | --- |
| `backend/`, `frontend/`, `database/` | 세탁기 자가조치 상담 웹앱 (상담 → 조치 기록 → A/S 접수) | 이소은, 이채은 |
| `as_agent/` | 기사 방문 전 리포트 에이전트 (상담 앱의 `/tech/` 경로로 연결) | 이건웅 |
| `sound_alert/` | 세탁 소음 실시간 감지 → LG 안내 기반 ntfy 알림 서버 (FastAPI·PostgreSQL) | 조용민 |
| `이상음감지agent/` | 소리 기반 이상 탐지 실험·결과 (소리 분석 파트) | 박소형 |
| `washer-simulator/` | 3D 세탁기 시연 앱 | 이소은 |
| `output/` | 발표 자료 | 이소은 |

각 폴더의 README에 실행 방법이 있습니다.
