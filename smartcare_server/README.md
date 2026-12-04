# LG SmartCareAI

세탁 소음을 10초씩 분석해 이상음을 감지하고, LG 안내에 근거한 확인 방법을 휴대폰으로 보냅니다.

`음성 → CRNN 소음 감지 → 정상음·중복 제외 → LLM 안내 → ntfy 푸시`

같은 10초를 **정상 범위 이탈 판정**(becken_정상범위_이탈_판정기의 becken k-NN)에도 넣습니다. 이름이 정해진 소리(이벤트음)는 CRNN이, 이름 없는 변화(평소 정상 소리와 다름)는 k-NN이 맡습니다.

`음성 → k-NN 이상 후보 → 크기만 변함 제외 → 생활 소음 판별(CRNN) 보류 → 2번 연속이면 경보 → 연결 종료 시 최근 세탁 3번 중 2번이면 반복`

별도 CNN은 급수·세탁·불림·탈수 단계를 추정합니다. 감지 결과·알림은 PostgreSQL에, 이상음의 짧은 WAV는 `data/event_audio/`에 보관합니다.

## 실행

PowerShell에서 프로젝트 루트를 기준으로 실행합니다. Docker Desktop이 켜져 있어야 합니다.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe prepare_assets.py
.\.venv\Scripts\python.exe setup_local_db.py
docker compose up -d --wait db
.\.venv\Scripts\python.exe -m alembic upgrade head
.\.venv\Scripts\python.exe run_server.py
```

모델 파일은 Git에 함께 올라가 있습니다: 이 서버의 `assets/`(이벤트음 CRNN·단계 CNN), `../becken_정상범위_이탈_판정기/outputs/model/`(정상 범위 판정기·생활 소음 판별기). 판정기 파일이 없으면 경고만 남기고 이벤트음 감지만 동작합니다. 다시 만들려면:

```powershell
# becken_정상범위_이탈_판정기/src 에서 (LARCO 데이터가 있을 때)
python live.py fit-larco --groups 1      # detector_동일설정_raw_1단계.pkl (단계 구분 없는 판정기)
python noise_gate.py prepare; python noise_gate.py train   # noise_crnn.pt (생활 소음 판별기, 없으면 보류 없이 동작)
```

이미 설치했다면 DB와 `run_server.py`만 실행하면 됩니다. 설정은 `.env`에 저장하며 `.env.example`을 참고하세요. `prepare_assets.py`는 ZIP 경로를 인자로 받을 수 있습니다.

- [기록 조회](http://127.0.0.1:8000/): 감지·푸시·음원·상담 기록
- [API](http://127.0.0.1:8000/docs): API 조회 및 실행
- 휴대폰: ntfy 앱에서 `.env`의 서버와 topic을 구독하고 알림을 허용하세요.

## 정상 범위 이탈 판정 (becken_정상범위_이탈_판정기 연결)

`anomaly.py`가 서버 입력(16kHz)을 11,025Hz로 바꿔 `becken_정상범위_이탈_판정기/src/pipeline.py`에 넣습니다. 판정 내용과 근거는 [becken_정상범위_이탈_판정기/README.md](../becken_정상범위_이탈_판정기/README.md).

- **단계 정보를 쓰지 않습니다.** 단계 CNN은 becken 녹음에서 센서 단계와 54%만 일치했고, 단계 구분 없는 판정기가 오히려 오탐이 적었습니다(정상 교차검증 1.1%, 3단계 3.3%; 25℃ 정상 0%, 3단계 8.7%; 고장 경보 모두 100%).
- 10초 결과는 1초 특징 계산 때문에 **다음 10초를 받을 때** 나오며, 다음 `detection` 메시지의 `anomaly` 목록에 담깁니다(창마다 `detection` 하나는 그대로). 연결이 끝나면 마지막 조각까지 판정해 `wash_sessions.anomaly_summary`에 세탁 요약을 남깁니다.
- 정상에서 가장 조용한 조각보다 6dB 더 조용하면 '무음'으로 두고 판정하지 않습니다(마이크 끊김).
- 알림 (규칙 문구, LLM 미사용, `notifications.kind`)
  - `combined`: 같은 10초에서 이벤트음(정상 동작음 제외)과 k-NN 이상이 함께 나오면 두 증상을 합친 별도 알림. 소리 종류마다 세션당 한 번.
  - `anomaly`: 이벤트음 없이 k-NN 경보(2번 연속)가 시작되면 세션당 한 번.
  - `repeat`: 연결 종료 시 최근 세탁 3번 중 2번 경보이고 이번 세탁에도 경보가 있었을 때. 깨끗한 세탁은 등급만 유지합니다.
- 세탁 기록(반복 판단)은 `ANOMALY_HISTORY`(기본 `data/anomaly_history.json`)에 남깁니다. 30조각(5분) 미만 세션은 넣지 않습니다(`ANOMALY_MIN_WINDOWS`). 기기 구분이 없으므로 세탁기 한 대 기준입니다.
- 판정기는 LARCO becken 한 기종의 정상 소리로 만들었습니다. 다른 세탁기·마이크에서는 그 기기로 녹음한 정상 세탁으로 다시 만들어야 합니다(`live.py fit-own --groups 1`).

## 동전 소음 시연

준비된 10초 음원을 실제 모델에 입력합니다. **설정된 휴대폰 채널로 푸시를 전송합니다.**

```powershell
.\.venv\Scripts\python.exe verify_pipeline.py outputs/metal_collision_new.wav --expected-label coin_hits --result outputs/coin_demo_result.json
```

음원이 없다면 `synth_metal.py`로 생성합니다. 실제 녹음을 실시간 전송하려면 `replay.py 녹음파일`을 실행하세요.

`accepted_by_provider`는 푸시 서비스 접수 결과이며 휴대폰 표시·열람 확인은 아닙니다. 같은 소리의 알림은 음성 시간 기준 5분간 억제합니다.

## 검증

```powershell
.\.venv\Scripts\python.exe -m unittest -v test_pipeline test_anomaly test_audio_evidence test_stage_detector test_database
```

`test_anomaly`는 정상 범위 이탈 판정의 알림 규칙·문구·서버 흐름을 시험하고, 판정기 파일이 있으면 실제 판정기도 불러 봅니다. 자동 테스트는 LLM·푸시를 대체하며, DB 테스트는 로컬 DB가 필요합니다. 실제 모델·LLM·푸시 검증은 위 시연 명령으로 실행합니다.

## 파일 안내

| 위치 | 역할 |
|---|---|
| `server.py`, `run_server.py`, `replay.py` | 서버와 음성 입력 |
| `detector.py`, `stage_detector.py`, `stage_model.py` | 소음·단계 추론 |
| `anomaly.py` | 정상 범위 이탈 판정 연결 (becken_정상범위_이탈_판정기) |
| `database.py`, `models.py`, `migrations/` | DB 저장·구조 변경 |
| `audio_evidence.py`, `support_summary.py` | 음원 보관·상담 요약 |
| `web/` | 기록 조회 화면 |
| `prepare_*.py`, `train_stage_cnn.py`, `archive_utils.py` | 데이터 준비·학습·ZIP 공통 처리 |
| `synth_*.py`, `verify_*.py`, `test_*.py` | 시연 음원·통합 검증·자동 테스트 |
| `assets/` | 모델 가중치·설정 (Git 포함) |
| `data/`, `outputs/`, `backups/` | 데이터·실행 결과·DB 백업 (Git 제외: 크기, LG 제공 데이터, 세션 기록) |
| `docs/model_records/` | 과거 모델·평가의 고정 스냅샷 |

상세 안내: [운영·DB·API](docs/operations.md) · [단계 모델 학습](docs/stage-training.md) · [모델 설계·평가](docs/model_records/2026-11-27/README.md)

현재는 로컬 시연용입니다. 합성 데이터 기반 소음 모델의 실제 세탁기 성능은 별도 검증이 필요합니다. 모델 스냅샷과 DB가 참조하는 음원은 같은 내용이 있더라도 보존합니다. DB 백업은 `backup_local_db.py`로 실행하며, 복원하려면 `data/event_audio/`도 함께 보관해야 합니다.
