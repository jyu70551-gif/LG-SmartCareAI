# 실행·DB·API 상세 안내

[README](../README.md)

아래 명령은 프로젝트 루트에서 실행합니다.

## 실행 (PowerShell)

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe prepare_assets.py
.\.venv\Scripts\python.exe setup_local_db.py
docker compose up -d --wait db
.\.venv\Scripts\python.exe -m alembic upgrade head
.\.venv\Scripts\python.exe run_server.py
```

프로젝트의 `.env`를 서버가 자동으로 읽습니다. `.env.example`은 설정 예시입니다. 터미널에 설정한 환경변수가 `.env`보다 우선합니다. API 키는 `.env`의 `OPENAI_API_KEY=` 뒤에 입력하고 파일을 저장하세요. 키를 코드에 저장하지 마세요.

휴대폰에 ntfy 앱을 설치하고 서버 `https://ntfy.sh`, 위와 같은 topic을 구독하고 알림을 허용합니다. 기본 공개 서버의 topic은 접근 제어가 없으므로 개인 정보 없이 긴 무작위 topic으로 테스트하세요. 실제 서비스에서는 인증된 채널과 사용자별 기기 매핑이 필요합니다.

다른 터미널에서 실제 녹음을 실시간 속도로 전송합니다.

```powershell
.\.venv\Scripts\python.exe replay.py path\to\recording.flac
```

`/ws/audio`에 16kHz mono signed PCM16 little-endian 바이너리를 전송합니다. WAV 헤더나 MP3 바이트를 직접 보내면 안 됩니다. 패킷은 최대 10초, 권장 1초입니다. 연결 하나가 세탁 세션 하나입니다. 마지막 10초 미만은 분석하지 않으며 재연결 시 버퍼와 알림 제한이 초기화됩니다.

응답은 `session`, `detection`, 이벤트음 `notification`, 종료 확인 `session_ended` JSON입니다. 정상 범위 이탈 판정이 켜져 있으면 `detection`에 직전 10초의 판정이 `anomaly` 목록으로 들어갑니다. k-NN 중간 알림은 보내지 않습니다. 입력 장치가 `{"type":"end"}`를 보내면 마지막 완성 구간을 판정하고 DB에 요약을 저장한 뒤, 경보가 있는 세탁에만 `wash_summary` 또는 기기별 반복 조건을 만족한 `repeat` 푸시를 한 번 보냅니다. `session_ended`는 요약과 버린 미완성 바이트 수를 포함하고 연결을 닫습니다. 요약 실패는 `summary_error=normal_range_summary_failed`로 구분합니다. `push.status=accepted_by_provider`는 전송 서비스 접수이며 휴대폰 도착 확인은 아닙니다. 원본 음성은 LLM이나 푸시 서비스에 보내지 않습니다. 정상음만 있는 입력은 음원으로 보관하지 않으며, 새 입력의 이상 소음 구간은 상담용 짧은 WAV로 자동 저장합니다.

## 현재 정책과 범위

- 2026-12-08 정상 세탁 전체로 재학습한 CRNN 가중치(`docs/model_records/2026-12-08`)와 아카이브 FA의 정규화 값, 유형별 임계값·중앙값 필터를 사용합니다. 교체 전 가중치는 같은 기록 폴더에 보존합니다.
- 도어 잠금/해제와 기어음은 검출 기록만 반환합니다.
- 나머지 유형은 세탁 단위 알림 정책(`alert_policy.py`, `assets/alert_policy.json`)을 따릅니다. 유형별 기준을 넘는 10초 창이 같은 세탁 세션에서 정해진 횟수(`repeats`)만큼 쌓이면 그때 한 번만 알림 내용을 생성·DB 기록합니다. 그 전의 검출과 알림 이후의 검출, 증거 음원은 계속 저장하지만 알림은 추가하지 않습니다. 서로 다른 유형은 별도로 셉니다. 푸시 실패 후에도 같은 유형의 새 알림은 만들지 않습니다. 기존 `alert_decision=cooldown` 값은 호환성을 위해 유지하며 '기록만 하고 알리지 않음'(반복 수 미달 또는 이미 알림)을 뜻합니다. `EVENT_ALERT_POLICY=immediate`이면 이전처럼 유형별 첫 검출을 즉시 알립니다. 정책 파일은 맞춘 당시의 CRNN 가중치·후처리 해시를 기록하며, 다르면 서버가 시작하지 않습니다(모델을 바꾸면 `evaluate_wash_alerts.py fit --write-policy`로 다시 맞춥니다). 재연결은 별도 세션이므로 억제 상태가 초기화됩니다. 과거의 5분 억제 정책으로 생성된 DB 기록은 소급 삭제하지 않습니다.
- LLM은 `gpt-5.6-terra`를 사용합니다. `.env`의 `OPENAI_MODEL`로 지정합니다.
- 안내 근거는 `docs/lg_noise_guidance.json`에 정리한 LG 일반세탁기 공식 안내입니다. 원본 학습용 CSV의 해결책은 생성 프롬프트에 사용하지 않습니다.
- 이 페이지에서 다루지 않는 베어링 진단은 생성하지 않고 일반 점검 안내만 제공합니다. 알림의 `reference_coverage`로 직접 근거와 일반 안내를 구분하며, 알림을 누르면 LG 원문을 엽니다.
- 키가 없거나 LLM 호출이 실패하면 같은 LG 안내를 사용한 고정 문구를 제공합니다. `source=rule`로 명시합니다.
- 실제 LLM 경로는 OpenAI Responses API를 사용합니다: https://developers.openai.com/api/docs/guides/text
- 모바일 테스트 수신기는 ntfy: https://docs.ntfy.sh/subscribe/phone/
- 모델은 양방향 GRU와 10초 입력을 사용하므로 샘플별 즉시 추론이 아닙니다. 알림은 반복 조건을 채운 10초 창(유형별 `repeats`번째 검출)의 수집이 끝난 뒤 추론·LLM·푸시 시간만큼 추가 지연됩니다.
- LLM/푸시 대기 중 입력은 WebSocket 큐로 대기합니다. 운영용 입력 큐 분리, 영속 알림 재시도, 인증, TLS, 사용자별 푸시 매핑은 추가 구현 대상입니다. 현재 서버는 로컬 테스트 전용입니다.
- 합성 데이터 학습 모델이므로 실제 세탁기의 검출률과 오알림률은 별도 검증해야 합니다. 미확인 유형을 독립적으로 감지하는 모델은 없습니다.

## 검증

```powershell
.\.venv\Scripts\python.exe -m unittest -v test_pipeline
```

자동 테스트는 테스트용 검출기와 안내 생성기를 사용해 10개 패킷의 버퍼 결합, 정상음 억제, 반복 알림 제한과 잘못된 패킷 거절을 확인합니다. 실제 추론과 실제 LLM/휴대폰 수신은 별도 통합 검증입니다.

`python verify_pipeline.py assets/demo_coin.flac`는 실제 SED·LLM·푸시를 호출하고 `smoke_result.json`에 결과를 저장합니다. 설정된 모바일 채널에 알림 한 건이 전송됩니다.

## 새 금속 충돌음 검증

```powershell
.\.venv\Scripts\python.exe synth_metal.py
.\.venv\Scripts\python.exe verify_pipeline.py outputs/metal_collision_new.wav --expected-label coin_hits --result outputs/metal_collision_result.json
```

`outputs/metal_collision_new.wav`는 16kHz 모노 10초 WAV입니다. 기존 테스트 세트의 합성 이벤트 없는 탈수 배경에 새 시드의 감쇠 금속 타격 9개를 섞습니다. 기존 이상음 파형과 생성 코드는 재사용하지 않습니다. 배경 녹음은 기존 테스트 자료이므로 완전히 새로운 녹음 환경에 대한 일반화 검증은 아닙니다. 생성 매개변수와 파일 해시는 같은 이름의 JSON에 저장하며, 예측 결과로 합성 시드나 세기를 선택하지 않습니다.

모바일 알림 제목에는 감지 소리를 표시하고, 본문은 원인 후보와 두 단계 조치로 고정합니다. LLM은 원인 후보와 다음 행동만 구조화된 JSON으로 생성합니다. 일시정지 후 완전 정지 확인은 서버가 첫 단계에 넣습니다. 원인 후보 45자, 다음 행동 70자 제한을 넘기면 같은 형식의 고정 안내로 대체합니다.

## 로컬 PostgreSQL + SQLAlchemy

Docker Desktop이 실행 중이어야 합니다. `setup_local_db.py`는 `.env`의 기존 API 키와 설정을 보존하고, 누락된 로컬 DB 계정·무작위 비밀번호·연결 문자열만 추가합니다. 비밀번호는 콘솔에 출력하지 않습니다.

| 항목 | 값 |
|---|---|
| DB 종류 | Docker PostgreSQL 18 |
| 주소 | `127.0.0.1:55432` |
| DB / 계정 | 기본 `smartcare` / `smartcare` |
| 비밀번호 | `.env`의 `POSTGRES_PASSWORD` |
| SQLAlchemy 연결 | `.env`의 `DATABASE_URL` |
| 데이터 보존 | Docker 볼륨 `lg-smartcare_pgdata` |

DB 계정은 새 로컬 컨테이너 초기화를 위해 자동 생성합니다. 기존 볼륨이 있는 상태에서 `.env` 비밀번호만 바꿔도 DB 비밀번호가 바뀌지는 않습니다. API 키나 DB 비밀번호를 팀원에게 전달할 필요는 없습니다. 현재 DB와 API는 모두 로컬 주소에만 열려 있습니다.

Windows에서는 psycopg 비동기 연결이 SelectorEventLoop를 요구하므로 서버는 `run_server.py`로 실행하세요. FastAPI 기본 실행 명령 대신 이 진입점을 사용합니다. SQLAlchemy `AsyncSession`으로 짧은 트랜잭션을 열며 LLM·푸시 응답을 기다리는 동안에는 트랜잭션을 잡고 있지 않습니다.

| 테이블 | 저장 내용 |
|---|---|
| `app_users`, `devices` | 로컬 사용자·기기 UUID와 기기 소유자 연결. 계정 인증 기능은 아님 |
| `wash_sessions` | WebSocket 연결별 세션, `user_id`, `device_id`, 분석 시간, 완료/중단 상태, 정상 범위 이탈 요약과 확정 시각 |
| `audio_windows` | 10초 입력 구간, PCM 해시, SED 모델 버전, 분석 상태 |
| `sound_events` | 정상음 포함 전체 감지, 구간 내 시각, 점수, 정상/중복 억제/알림 결정 |
| `anomaly_windows` | 10초 조각별 정상 범위 이탈 판정: 판정(정상·이상 카운트·생활 소음 보류·크기만 변함·무음), 정상 허용선 대비 배수, 생활 소음 확률, 경보 |
| `notifications` | 실제 안내문, 모델·근거·버전. 신규 `kind`: event(즉시 이벤트음), wash_summary(종료 요약), repeat(같은 기기의 반복 점검). 과거 anomaly·combined 기록은 보존 |
| `push_attempts` | 전송 시도와 접수·실패 결과, ntfy 메시지 ID |
| `consultation_notes` | 작성자, 상담 메모, 사람이 확인한 원인(선택) |

세션은 WebSocket 연결 단위지만 `completed`는 입력 장치의 명시적 `end` 메시지로만 설정합니다. 단순 연결 종료는 `disconnected`로 남기고 완료 알림·반복 기록에서 제외합니다. 재연결 세션을 자동 합치지는 않습니다. `/ws/audio?device_id=UUID&user_id=UUID`로 등록된 기기를 지정하고, 소유자 불일치·미등록·잘못된 UUID는 거절합니다. 기기만 지정하면 등록된 소유자를 세션에 기록합니다. ID 없는 과거/익명 세션과 5분 미만 완료 세션은 반복 기록에서 제외합니다. 반복 이력은 DB에서 기기별로 직렬화하며 기존 익명 JSON 기록을 섞지 않습니다. DB에는 원본 전체 음성을 넣지 않으며 시간은 UTC, 음원 내 시각은 초 단위입니다.

푸시는 전송 전에 `pending`을 저장하고 서비스 응답 후 결과를 갱신합니다. `accepted_by_provider`는 휴대폰 열람 확인이 아닙니다. 프로세스가 강제 종료되면 `streaming`, `processing`, `generating`, `pending`이 남을 수 있습니다. 자동 복구·재전송은 아직 없으며 알 수 없는 전송 결과를 성공으로 표시하지 않습니다. 정상음·중복 억제도 저장하므로 알림이 없는 이유를 추적할 수 있습니다.

서버 실행 후 `http://127.0.0.1:8000/docs`에서 API를 실행할 수 있습니다.

`http://127.0.0.1:8000/`에서는 실제 DB를 읽는 간단한 보조 이력 표가 열립니다. 시각·감지 소리·구간 수·안내 요약·푸시 결과를 한 행에 표시하고 처음에는 최대 5개 행만 보여줍니다. 각 행의 ‘상세’에서 감지 구간, 안내 원문, 상담 메모를 필요할 때 펼쳐볼 수 있습니다. 검증용 세션은 기본 숨김입니다. 활성 탭은 10초마다 갱신하고 메모 입력 중에는 자동 갱신을 멈춥니다. 날짜는 한국 시간으로 표시합니다. 목록은 최근 100개 세션이고 상세 항목은 각 최근 100개까지 표시합니다. 큰 녹음에 대한 전체 이벤트 페이지 탐색은 추후 추가 대상입니다.

- `GET /health`: DB·모델 준비 상태, 이벤트 알림 정책(`event_alert_policy.mode`: `wash-repeat` 또는 `immediate`)
- `POST /api/users`: `name`으로 로컬 사용자 UUID 생성
- `POST /api/devices`: `user_id`, `name`으로 기기 UUID 생성
- `GET /api/sessions?limit=20&offset=0&user_id=UUID&device_id=UUID`: 선택한 사용자·기기로 필터링한 세션 목록
- `GET /api/sessions/{session_id}`: 세션과 연결된 감지·알림·상담 기록(각 최근 100개)
- `POST /api/sessions/{session_id}/notes`: `author`, `content`, 선택 `confirmed_cause`로 상담 메모 추가

테이블을 직접 조회하려면 아래 명령으로 psql에 들어갈 수도 있습니다.

```powershell
docker compose exec db psql -U smartcare -d smartcare
```

```sql
SELECT id, created_at, status, processed_seconds FROM wash_sessions ORDER BY created_at DESC;
SELECT title, message, source, model FROM notifications ORDER BY created_at DESC;
```

테이블 구조 변경은 `python -m alembic revision --autogenerate -m "변경 설명"`으로 생성한 내용을 검토한 뒤 `python -m alembic upgrade head`로 반영합니다. 새 빈 DB에서는 기존 마이그레이션의 `upgrade head`만 실행하세요. `create_all`로 구조를 자동 변경하지 않습니다.

실제 DB 저장·롤백·재연결 조회 검증은 아래처럼 별도로 실행합니다. LLM과 푸시는 테스트용으로 대체되며 DB에는 검증용 상담 메모가 달린 세션이 추가됩니다.

```powershell
.\.venv\Scripts\python.exe -m unittest -v test_pipeline test_database
```

현재 API는 로그인 없는 로컬 검증용입니다. 팀원 공개는 인증과 접속 경로를 정한 뒤 진행합니다. DB를 중지하려면 `docker compose stop db`를 사용하세요. 볼륨은 유지됩니다.

## 상담용 소음 증거 기록

새 입력부터 이상음 검출 구간 앞뒤 최대 1초(현재 10초 분석 창 내부)를 포함한 WAV를 `data/event_audio/`에 자동 보관합니다. 같은 창 안에서 문맥 구간이 겹치면 음원을 하나로 합칩니다. 정상 동작음만 있는 창은 음원을 보관하지 않습니다. 과거 기록은 당시 음성이 없으므로 소급 생성하지 않습니다. 음원 파일은 Git에서 제외합니다.

| 위치 | 추가되는 정보 |
|---|---|
| `audio_windows` | 녹음 시각 기준점, 단계 추정값·점수·출처·모델 버전, 입력된 발생 조건 |
| `audio_clips` | 짧은 WAV 위치·해시·길이·선별 구간 |
| `sound_events.clip_id` | 어떤 소음이 어떤 음원에 담겼는지 연결 |
| `customer_checks` | 고객이 확인한 내용, 수행 조치, 소리 지속/해결/미확인 결과 |
| `support_summaries` | 상담 요약, 근거 사실 JSON, 생성 모델·출처·입력 해시 |

실시간 동작 단계 CNN은 실행하지 않습니다. 과거 모델 파일과 `STAGE_MODEL_ENABLED`, `STAGE_MODEL_DIR` 설정이 있어도 서버에서 로드하지 않으며 `/health.stage_model`은 `null`입니다. 기존 DB·WebSocket 단계 필드는 호환성을 위해 유지하고, 명시적인 입력이 없으면 `unknown`으로 저장합니다. 기기·고객·검증 자료가 보낸 단계 메타데이터는 저장만 하며 화면과 새 상담 요약에는 동작 단계를 표시하지 않습니다. 발생 조건도 입력된 값만 저장하며 비어 있으면 미확인입니다.

실제 촬영·수집 시작 시각을 알고 있다면 입력 클라이언트가 다음 JSON을 첫 PCM 전 또는 창 경계(버퍼가 비어 있을 때)에 보낼 수 있습니다. 전체 세션의 녹음 시작 시각은 입력 도중 바꾸지 않습니다. 예시는 검증 자료의 단계이며 AI 추정이 아닙니다.

```json
{"type":"context","capture_started_at":"2026-11-27T10:00:00+09:00","stage_estimate":"spin","stage_source":"test_metadata","conditions":{"course":"standard","spin_rpm":800}}
```

시각이 전달되지 않으면 `occurred_at=null`, `time_source=server_detection_only`로 두고 실제 서버 감지 시각인 `detected_at`만 반환합니다. 재생 파일을 빠르게 업로드한 시각을 실제 소음 발생 시각으로 간주하지 않습니다.

반복 횟수는 동일 세탁·동일 소리에서 간격 0.12초 이하의 검출 구간을 합친 발생 묶음 수입니다. 창 경계의 연속 소음을 두 번 세지 않으며, 기계적 타격 횟수나 여러 세탁에 걸친 재발 횟수와는 다릅니다. 상담용 대표 음원은 소리 유형별 첫 구간·마지막 구간·가장 점수가 높은 구간에서 최대 3개를 선택합니다. 전체 소음 이벤트는 원래 테이블에 남습니다.

각 분석 창은 사실 기반 요약을 먼저 저장하고 이상 소음이 있으면 GPT 상담 요약을 생성합니다. LLM에는 선별된 기록·집계·최신 고객 확인 내용이 전달되며 원본 음성은 보내지 않습니다. API 실패 시 `source=rule`을 유지합니다. 요약은 입력 해시 기준으로 버전 보관하며 동일 근거의 AI 결과를 재사용합니다. 고객 확인을 추가하면 최신 사실과 요약이 다시 저장됩니다.

- `GET /api/audio-clips/{clip_id}`: 실제 저장된 짧은 음원 재생 (Range 지원)
- `POST /api/sessions/{id}/customer-checks`: `author`, `observation`, 선택 `action_taken`, `result`, 선택 `event_id`
- `POST /api/sessions/{id}/support-summary`: 최신 근거로 상담 요약 생성·조회
- `GET /api/sessions/{id}`: 음원·발생 시각·고객 확인·최신 상담 요약을 함께 반환

간단한 이력 표의 ‘상세’에서 ‘상담용 소음 기록’과 ‘고객 확인’을 펼쳐볼 수 있습니다. 기존 상담사 메모는 별도로 유지합니다. `confirmed_cause`는 실제 점검한 원인에 사용하며 AI가 추정해 채우지 않습니다.

```powershell
.\.venv\Scripts\python.exe -m unittest -v test_pipeline test_audio_evidence test_database
.\.venv\Scripts\python.exe verify_support_evidence.py outputs/rattle_buzz_new.wav
```

위 검증 스크립트는 실제 모델·GPT 요약·WAV 재생·DB 연결을 검증하지만 푸시는 보내지 않습니다. `backup_local_db.py`는 SQL DB만 백업하므로 복원용으로는 `data/event_audio/` 파일도 별도 보관해야 합니다. 음원 보관 기간과 삭제 기능은 아직 추가하지 않았습니다. 현재는 로컬 테스트 범위입니다.

