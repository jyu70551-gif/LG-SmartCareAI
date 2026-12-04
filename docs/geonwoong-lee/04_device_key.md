# 04. 기기 연결 키 (ThinQ device_id) 설계

- 작성: geonwoong-lee, 2026-12-03
- 근거: 팀 PRD `docs/Yongmin/01_PRD_MVP.md`, `docs/geonwoong-lee/02_tech_report_demo.md`, `docs/geonwoong-lee/03_sound_alert_import.md`(브랜치 `feat/geonwoong-lee/sound-alert-server`), 현재 코드(`backend/`, `as_agent/`, `sound_alert/` — 2026-12-04 main에서 `smartcare_server/`로 통합)
- 상태: **제안**. 팀(건웅·채은·용민) 합의 전이다.

## 1. 왜 필요한가

A/S를 신청하면 기사는 리포트 하나만 보도록 할 예정이다. 이 리포트는 세 데이터를 합쳐야 한다.

| 데이터 | 유스케이스 | 지금 가진 ID |
| --- | --- | --- |
| 상담 (모델·증상·자가조치·A/S 접수) | UC1 — 챗봇 상담 → 고객·기사 리포트 (UC-01~03) | `case_id`, `device_id`(브라우저별 임의 UUID, 기기 등록 기능) |
| 소리 감지 (이상음 종류·반복·단계·녹음 구간) | UC2 — 소리 감지 → 기사 리포트 (UC-04) | `session_id`(웹소켓 연결마다 새로 만듦). **기기·고객 정보 없음** |
| ThinQ 로그 (세탁 단계·에러코드·진동) | UC1, UC2 공통 | 없음. 시나리오 이름(`OE_drain` 등)으로 더미 생성 |

세 데이터를 묶을 공통 키가 없어서, 지금은 "이 소리 기록이 어느 고객의 어느 세탁기 것인지" 알 수 없다. 소리는 상담보다 먼저 감지되므로 `case_id`로는 묶을 수 없다.

## 2. 제안: ThinQ 기기 ID(`device_id`)를 공통 키로

| ID | 내용 | 상위 ID |
| --- | --- | --- |
| KEY-01 | 기기 하나를 ThinQ 기기 ID(`device_id`)로 식별한다. 기기 표에서는 PK, 나머지 표에서는 FK로 쓴다. 세탁기 1대에 상담·세탁 기록이 여러 개 생기므로 다른 표의 PK로는 쓰지 않는다. | FR-04, FR-05; UC-03 |
| KEY-02 | 시연에서는 실제 ThinQ 연결이 범위 밖(FR-09 Won't)이므로 더미 기기 목록을 쓴다. 형식은 `thinq-wm-0001`처럼 제안한다. 실제 ThinQ 기기 ID 형식은 [확인 필요]. | FR-09; KEY-01 |
| KEY-03 | A/S 접수 시 오케스트레이터가 `case.device_id`로 ThinQ 로그, 최근 소리 기록, 이전 상담을 찾아 기사 리포트 하나로 합친다. | FR-04, FR-05; UC-03, UC-04; KEY-01 |

```
devices (기기)            device_id PK · 모델명 · 구매일 · 등록 고객
 ├─ thinq_logs            device_id FK · 시각 · 단계 · 에러코드 ...
 ├─ wash_sessions (소리)   session_id PK · device_id FK
 └─ cases (상담)           case_id PK · device_id FK
```

## 3. 표와 API

| ID | 대상 | 바꿀 것 | 담당 (제안) | 상위 ID |
| --- | --- | --- | --- | --- |
| TBL-01 | 더미 기기 목록 `devices` | `device_id`, 모델명, 구매일, ThinQ 로그 시나리오. 시연용 JSON 파일로 시작한다. | 건웅 (`as_agent`) | KEY-01, KEY-02 |
| TBL-02 | ThinQ 더미 로그 | 시나리오 대신 `device_id`로 조회한다(`thinq_log.py`). | 건웅 | KEY-01; FR-09 |
| TBL-03 | 상담 `Case.device_id` | 기기 등록 때 브라우저 임의 UUID 대신 더미 ThinQ 기기 목록에서 골라 저장한다. | 채은님과 상의 | KEY-01; FR-01 |
| TBL-04 | 소리 감지 `WashSession.device_id` | 칸 추가(Alembic 마이그레이션 1개). 소리 감지 시작 때 `device_id`를 받아 저장한다. | 용민님과 상의 | KEY-01; FR-07 |
| API-01 | 소리 감지 `GET /api/sessions?device_id=&since=` | 기기별 세탁 기록 조회. 기존 `GET /api/sessions/{id}` 응답은 바꾸지 않는다. | 용민님과 상의 | KEY-03; TBL-04 |
| API-02 | 오케스트레이터 | `device_id`로 TBL-02·API-01·이전 상담을 모아 `technician_previsit_report/3` 형식 리포트 하나를 만든다. | 건웅 | KEY-03; FR-04 |

## 4. 진행 순서

1. 이 문서로 팀 합의 (아래 결정 1~2)
2. TBL-01·TBL-02 (더미 기기 목록, ThinQ 로그 조회) — 다른 사람 코드에 영향 없음
3. UC2 기사 리포트 agent — 소리 기록 JSON → 원인·부품·현장 점검 → 같은 리포트 형식
4. TBL-03·TBL-04·API-01 — 채은님·용민님과 함께
5. API-02 오케스트레이터

## 사람이 결정해야 할 것 (중요한 순서)

1. **[먼저 결정] 공통 키를 ThinQ `device_id`로 확정할지 (KEY-01).** 상담 앱(채은), 소리 감지(용민), as_agent(건웅) 코드가 모두 바뀐다.
2. **[먼저 결정] TBL-03·TBL-04·API-01을 누가 고칠지.** 각 코드 작성자가 할지, 동의를 받고 건웅이 할지 정한다.
3. **[먼저 결정] 더미 `device_id` 형식 (KEY-02).** 예: `thinq-wm-0001`. 실제 ThinQ 기기 ID 형식은 [확인 필요].
4. **A/S 접수 기준 며칠 전까지의 소리 기록을 붙일지 (KEY-03).** 예: 30일. 팀 PRD DEC-08(‘빈번함’의 관찰 기간)과 맞춰야 한다.
5. **이상음이 없는 세탁 기록도 리포트에 붙일지 (KEY-03).** 제안: 이상음이 있었던 기록만 붙인다.
6. **기기 ID의 보관·삭제 기준.** 기기 ID는 고객을 계속 추적할 수 있는 값이다. 팀 PRD DEC-03, FR-15(동의·공유·삭제), NFR-02(열람 범위)와 함께 정한다.
