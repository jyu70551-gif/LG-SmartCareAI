# 세탁 소음 알림 서버 이관 기록 (`sound_alert/`)

- 작성: 이건웅 (2026-12-03) · 원 작성자: 조용민
- 근거: 팀 PRD `docs/Yongmin/01_PRD_MVP.md`, 원본 프로젝트 README·코드
- 요청: 팀장(조용민)이 로컬 프로젝트를 팀 저장소에 올려 달라고 요청함

## 1. 옮긴 것

| ID | 항목 | 내용 | 근거 ID |
| --- | --- | --- | --- |
| SA-01 | 원본 | 조용민 님 로컬 Git 저장소 (원격 없음). 커밋 1개(`e43f461`, 2026-11-27) + 커밋되지 않은 수정 16개·새 파일 17개. 최신 작업 상태 그대로 옮겼다. | — |
| SA-02 | 범위 | 원본 `.gitignore`를 따른 137개 파일(약 4MB): 서버·모델 추론 코드, DB 마이그레이션, 기록 조회 화면, 테스트·검증 스크립트, 운영·학습 문서, 모델 평가 스냅샷(`docs/model_records/`, 가중치 제외) | — |
| SA-03 | 제외 | `.env`(실제 API 키·DB 비밀번호), `backups/`(DB 백업), `data/`(178MB, 학습 캐시·이상음 녹음), `assets/`(모델 가중치), `outputs/`, `smoke_result.json`, `__pycache__/` | NFR-02 |
| SA-04 | 변경 | 코드는 바꾸지 않았다. `sound_alert/README.md` 첫머리에 이관 안내와 실행 위치(`cd sound_alert`)만 추가했다. 저장소 최상위 `README.md`에 폴더 안내표를 추가했다. | — |

## 2. 팀 PRD와의 대응

| ID | 기능 | 구현 위치 | 근거 ID |
| --- | --- | --- | --- |
| SA-11 | 지원 소리 탐지 (CRNN 9종, 정상음 3종 제외) | `detector.py` | FR-07; UC-04 |
| SA-12 | 세탁 단계 추정 (log-mel CNN, 확신 기준 미만은 "미확인") | `stage_detector.py`, `stage_model.py` | FR-07; UC-04 |
| SA-13 | ntfy 알림, LG 안내 JSON 근거 + LLM 문구, 실패 시 규칙 문구 | `server.py` (`Adviser`, `push_notification`) | FR-13; NFR-01; KPI-05 |
| SA-14 | 같은 소리 5분 알림 억제, 한 세탁 안 반복 횟수 집계 | `server.py` (`AlertGate`), `support_summary.py` | FR-14; KPI-09 |
| SA-15 | 이상음 구간 WAV 보관, 고객 확인 기록, 상담사용 요약 | `audio_evidence.py`, `database.py` | FR-03, FR-04; UC-02 |

## 3. 다른 폴더와의 관계

- `이상음감지agent/`(박소형): 같은 FR-07·FR-14 영역의 실험·분석이다. 실행 서버는 `sound_alert/`에만 있다.
- **결정 (2026-12-03):** 소리 감지 시연은 `sound_alert/`(조용민)를 우선으로 한다. `이상음감지agent/`의 분석 결과를 시연에 어떻게 반영할지는 박소형 님과 정한다.
- `as_agent/`(이건웅, 기사 리포트): 지금은 소리 근거를 가정값으로 쓴다. `sound_alert`의 감지 기록(소리 종류·반복 횟수·단계·대표 음원·고객 확인)을 받으면 실제 근거로 바꿀 수 있다. [확인 필요] 두 서버의 상담 번호·세션 연결 방식.

## 4. 사람이 결정해야 할 것

1. ~~소리 감지 시연 대상~~ → `sound_alert/` 우선으로 결정함 (2026-12-03). 남은 것: [먼저 결정] `이상음감지agent/`의 분석 결과(반복 기준·오탐 평가 등)를 FR-14·KPI-09에 어떻게 반영할지
2. [먼저 결정] 원본 `.env`가 들어 있는 ZIP이 공유된 범위. 여러 사람에게 전달됐다면 OpenAI 키를 새로 발급할지
3. 모델 가중치(`assets/`) 공유 방법. 지금은 각자 데이터셋 ZIP으로 `prepare_assets.py`를 실행해야 한다(데이터셋 기본 경로가 `Desktop/3rd Project`로 고정됨)
4. 실행 환경 통일. `sound_alert`은 Docker(PostgreSQL)·PyTorch가 필요하고, 상담 웹앱은 표준 라이브러리 서버다. 같은 PC에서 함께 시연할지
5. `as_agent` 기사 리포트에 `sound_alert` 감지 기록을 연결할지, 연결한다면 상담 번호와 세탁 세션을 어떻게 묶을지
