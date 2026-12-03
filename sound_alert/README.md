# 세탁 소음 알림 서버 (`sound_alert/`)

> 조용민 님의 로컬 프로젝트(2026-11-27 커밋 + 이후 작업)를 팀 저장소로 옮긴 것입니다. `.env`, `data/`, `assets/`(모델 가중치), `outputs/`, `backups/`는 옮기지 않았습니다. 가중치는 아래 `prepare_assets.py`로 데이터셋 ZIP에서 다시 만듭니다.

세탁 소음을 10초씩 분석해 이상음을 감지하고, LG 안내에 근거한 확인 방법을 휴대폰으로 보냅니다.

`음성 → CRNN 소음 감지 → 정상음·중복 제외 → LLM 안내 → ntfy 푸시`

별도 CNN은 급수·세탁·불림·탈수 단계를 추정합니다. 감지 결과·알림은 PostgreSQL에, 이상음의 짧은 WAV는 `data/event_audio/`에 보관합니다.

## 실행

PowerShell에서 이 폴더(`sound_alert/`)를 기준으로 실행합니다(`cd sound_alert`). Docker Desktop이 켜져 있어야 합니다.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe prepare_assets.py
.\.venv\Scripts\python.exe setup_local_db.py
docker compose up -d --wait db
.\.venv\Scripts\python.exe -m alembic upgrade head
.\.venv\Scripts\python.exe run_server.py
```

이미 설치했다면 DB와 `run_server.py`만 실행하면 됩니다. 설정은 `.env`에 저장하며 `.env.example`을 참고하세요. `prepare_assets.py`는 ZIP 경로를 인자로 받을 수 있습니다.

- [기록 조회](http://127.0.0.1:8000/): 감지·푸시·음원·상담 기록
- [API](http://127.0.0.1:8000/docs): API 조회 및 실행
- 휴대폰: ntfy 앱에서 `.env`의 서버와 topic을 구독하고 알림을 허용하세요.

## 동전 소음 시연

준비된 10초 음원을 실제 모델에 입력합니다. **설정된 휴대폰 채널로 푸시를 전송합니다.**

```powershell
.\.venv\Scripts\python.exe verify_pipeline.py outputs/metal_collision_new.wav --expected-label coin_hits --result outputs/coin_demo_result.json
```

음원이 없다면 `synth_metal.py`로 생성합니다. 실제 녹음을 실시간 전송하려면 `replay.py 녹음파일`을 실행하세요.

`accepted_by_provider`는 푸시 서비스 접수 결과이며 휴대폰 표시·열람 확인은 아닙니다. 같은 소리의 알림은 음성 시간 기준 5분간 억제합니다.

## 검증

```powershell
.\.venv\Scripts\python.exe -m unittest -v test_pipeline test_audio_evidence test_stage_detector test_database
```

자동 테스트는 LLM·푸시를 대체하며, DB 테스트는 로컬 DB가 필요합니다. 실제 모델·LLM·푸시 검증은 위 시연 명령으로 실행합니다.

## 파일 안내

| 위치 | 역할 |
|---|---|
| `server.py`, `run_server.py`, `replay.py` | 서버와 음성 입력 |
| `detector.py`, `stage_detector.py`, `stage_model.py` | 소음·단계 추론 |
| `database.py`, `models.py`, `migrations/` | DB 저장·구조 변경 |
| `audio_evidence.py`, `support_summary.py` | 음원 보관·상담 요약 |
| `web/` | 기록 조회 화면 |
| `prepare_*.py`, `train_stage_cnn.py`, `archive_utils.py` | 데이터 준비·학습·ZIP 공통 처리 |
| `synth_*.py`, `verify_*.py`, `test_*.py` | 시연 음원·통합 검증·자동 테스트 |
| `assets/`, `data/`, `outputs/`, `backups/` | 모델·데이터·실행 결과·DB 백업 (Git 제외) |
| `docs/model_records/` | 과거 모델·평가의 고정 스냅샷 |

상세 안내: [운영·DB·API](docs/operations.md) · [단계 모델 학습](docs/stage-training.md) · [모델 설계·평가](docs/model_records/2026-11-27/README.md)

현재는 로컬 시연용입니다. 합성 데이터 기반 소음 모델의 실제 세탁기 성능은 별도 검증이 필요합니다. 모델 스냅샷과 DB가 참조하는 음원은 같은 내용이 있더라도 보존합니다. DB 백업은 `backup_local_db.py`로 실행하며, 복원하려면 `data/event_audio/`도 함께 보관해야 합니다.
