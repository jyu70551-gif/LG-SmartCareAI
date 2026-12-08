# LG SmartCareAI

세탁 소음을 10초씩 분석해 이상음을 감지하고, LG 안내에 근거한 확인 방법을 휴대폰으로 보냅니다.

`음성 → CRNN 소음 감지 → 정상음 제외 → 세탁 안 반복 확인(유형별 기준) → LLM 안내 → ntfy 푸시`

같은 10초를 **정상 범위 이탈 판정**(becken_정상범위_이탈_판정기의 becken k-NN)에도 넣습니다. 이름이 정해진 소리(이벤트음)는 CRNN이, 이름 없는 변화(평소 정상 소리와 다름)는 k-NN이 맡습니다.

`음성 → k-NN 이상 후보 → 크기만 변함 제외 → 생활 소음 판별(CRNN) 보류 → 2번 연속이면 내부 경보 기록 → 명시적인 세탁 종료 때 1회 요약 알림`

서버는 동작 단계 CNN을 실행하지 않으며 화면·상담 요약에도 동작 단계를 표시하지 않습니다. 감지 결과·알림은 PostgreSQL에, 이상음의 짧은 WAV는 `data/event_audio/`에 보관합니다. 기존 단계 모델·실험 기록은 오프라인 검토용으로 보존합니다.

기존 API·DB의 단계 필드는 호환성을 위해 유지합니다. 별도 입력이 없으면 `unknown`이며 `/health`의 `stage_model`은 항상 `null`입니다. 과거 환경 변수 `STAGE_MODEL_ENABLED`, `STAGE_MODEL_DIR`은 서버에서 사용하지 않습니다. 기기·고객이 명시적으로 보낸 기존 단계 메타데이터도 자동 추론 없이 저장만 합니다.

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
- 이벤트 CRNN의 `event` 알림은 [세탁 단위 알림 정책](#세탁-단위-이벤트-알림-정책)에 따라 같은 소리가 반복되면 그 시점에 보냅니다. k-NN은 분석·DB 저장만 계속하고, 중간 `anomaly`·`combined` 알림을 보내지 않습니다. 과거 알림 기록은 보존합니다.
- `{"type":"end"}`를 받은 경우에만 세탁 완료로 확정합니다. 이번 세탁에 경보가 있으면 `wash_summary` 알림을 한 번 보내고, 동일 기기의 최근 완료 세탁 3회 중 2회 이상 경보이면 그 대신 `repeat` 알림을 한 번 보냅니다. 정상 완료는 푸시 없이 요약만 저장합니다.
- 네트워크 연결 종료·오류는 중단 기록이며 완료 알림과 반복 이력에 넣지 않습니다. 마지막 미완성 10초 창은 버리고 `discarded_bytes`로 반환합니다. 연결 재개 시 이전 세션과 자동 합치지는 않습니다.
- 반복 기록은 PostgreSQL의 `wash_sessions`에서 `device_id`별로 비교합니다. 사용자·기기가 미지정인 과거/익명 기록과 30구간(5분) 미만 세션은 제외합니다(`ANOMALY_MIN_WINDOWS`). `ANOMALY_HISTORY`는 독립 실행 실험용이며 서버의 반복 판단에는 사용하지 않습니다.
- 판정기는 LARCO becken 한 기종의 정상 소리로 만들었습니다. 다른 세탁기·마이크에서는 그 기기로 녹음한 정상 세탁으로 다시 만들어야 합니다(`live.py fit-own --groups 1`).

## 사용자·기기와 완료 입력

기존 DB에는 `python -m alembic upgrade head`로 새 마이그레이션을 적용해야 합니다. 과거 기록에는 ID를 추측해 채우지 않고 `null`을 유지합니다.

1. `POST /api/users`에 `{"name":"사용자"}`를 보내 반환된 UUID를 받습니다.
2. `POST /api/devices`에 `{"user_id":"사용자 UUID","name":"세탁기"}`를 보내 기기 UUID를 받습니다.
3. `/ws/audio?device_id=기기UUID`로 연결합니다. 기기 소유자 ID를 세션에 함께 기록합니다. `user_id`도 보내면 소유자와 일치해야 합니다. 연결 도중에는 ID를 바꿀 수 없습니다.
4. 세탁을 마친 입력 장치가 `{"type":"end"}`를 보내면 `session_ended` 응답 후 연결을 닫습니다. `replay.py`도 파일 전송을 마치면 이 메시지를 보냅니다. 재생 예: `python replay.py 녹음.flac --device-id 기기UUID`.
5. `GET /api/sessions?device_id=기기UUID&user_id=사용자UUID`로 해당 기록을 필터링합니다.

ID는 기록 식별용입니다. 현재 API는 로그인 없는 로컬 검증용이고 ntfy 채널도 기존 공용 설정을 사용합니다. 계정 인증·권한·기기별 푸시 수신 경로는 별도 구현 범위입니다.

## 동전 소음 시연

준비된 10초 음원을 실제 모델에 입력합니다. **설정된 휴대폰 채널로 푸시를 전송합니다.**

```powershell
.\.venv\Scripts\python.exe verify_pipeline.py outputs/metal_collision_new.wav --expected-label coin_hits --result outputs/coin_demo_result.json
```

세탁 단위 알림 정책은 같은 소리가 반복돼야 알리므로, 스크립트가 같은 10초 음원을 동전 규칙의 반복 수(현재 4회)만큼 보낸 뒤 마지막 창에서 알림을 확인합니다. `EVENT_ALERT_POLICY=immediate`이면 한 번만 보냅니다.

음원이 없다면 `synth_metal.py`로 생성합니다. 실제 녹음을 실시간 전송하려면 `replay.py 녹음파일`을 실행하세요.

`accepted_by_provider`는 푸시 서비스 접수 결과이며 휴대폰 표시·열람 확인은 아닙니다. 같은 세탁 세션에서 같은 이벤트 유형의 알림 내용은 반복 조건을 처음 채운 때 한 번만 생성·DB 기록합니다. 이후 검출 이력과 증거 음원은 모두 보존하며 다른 유형은 별도로 알립니다. 푸시 실패도 새 알림 생성을 허용하지 않습니다. 재연결은 새 세션이므로 억제 상태가 초기화됩니다.

## 검증

```powershell
.\.venv\Scripts\python.exe -m unittest -v test_alert_policy test_pipeline test_anomaly test_audio_evidence test_stage_detector test_database
```

`test_anomaly`는 정상 범위 이탈 판정의 알림 규칙·문구·서버 흐름을 시험하고, 판정기 파일이 있으면 실제 판정기도 불러 봅니다. 자동 테스트는 LLM·푸시를 대체하며, DB 테스트는 로컬 DB가 필요합니다. 실제 모델·LLM·푸시 검증은 위 시연 명령으로 실행합니다.

## 파일 안내

| 위치 | 역할 |
|---|---|
| `server.py`, `run_server.py`, `replay.py` | 서버와 음성 입력 |
| `detector.py` | 실시간 이벤트 소음 추론 |
| `alert_policy.py`, `evaluate_wash_alerts.py`, `assets/alert_policy.json` | 세탁 단위 이벤트 알림 정책, 정상 세탁 전체 오탐·검출률 평가와 정책 선택 |
| `train_wash_negatives.py` | 실험용 이벤트 CRNN 재학습(정상 세탁 전체를 음성 예시로)·비교 평가 (서버 미적용) |
| `normal_scan/scan.py`, `normal_scan/build_page.py` | 정상 세탁 녹음 전체를 서버 방식으로 돌려 이벤트 검출 확인, 청취 페이지(`outputs/normal_full_scan/index.html`, Git 제외) 생성 |
| `temporal_alert.py`, `train_temporal_alert.py` | 실험용 90초 알림 필요도·단발 충격 출력부와 합성 대비 학습 (서버 자동 적용 없음) |
| `stage_detector.py`, `stage_model.py` | 보존된 오프라인 단계 모델·실험 코드 (서버 미사용) |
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

## 세탁 단위 이벤트 알림 정책

10초 한 번의 검출로는 알리지 않습니다. 정상 세탁 녹음 43회(고유 녹음, 38.6시간)를 처음부터 끝까지 서버와 같은 방식으로 넣었을 때, 이전 정책(유형별 첫 검출 즉시 알림)은 **43회 모두**에서 이상음 알림을 보냈습니다. 10초 조각의 오검출은 5~7%지만 세탁 1회가 약 300조각이라 거의 항상 한 번은 걸립니다. 정상 세탁이라는 전제는 녹음 제공 정보 기준이며 모든 소리를 사람이 검수하지는 않았습니다.

`alert_policy.py`는 이상 유형마다 `assets/alert_policy.json`의 규칙을 씁니다.

- 창 판정: CRNN 확률이 `threshold` 이상인 40ms 프레임이 탐지기와 같은 중앙값 필터 뒤 `min_frames`개 이상이면 그 10초 창을 센다
- 알림: 같은 유형의 창이 한 세탁(연결 하나)에서 `repeats`개가 되면 그 유형을 한 번 알린다. 다른 검출은 `alert_decision=cooldown`으로 기록만 한다
- 규칙 임계값은 탐지기 임계값(`postproc.json`)보다 낮지 않습니다. 정상 3유형은 그대로 알리지 않습니다
- `EVENT_ALERT_POLICY=immediate`로 이전 동작(첫 검출 즉시 알림)을 쓸 수 있습니다. `/health`의 `event_alert_policy`로 확인합니다

규칙은 `evaluate_wash_alerts.py`가 자동으로 고릅니다(유형별: 볼륨 0·-6·+6dB 중 최악의 경우 정상 세탁의 반복 수보다 `repeats`를 크게, 유형별 예외 녹음 1개 허용, 합성 검증 이벤트의 세탁 검출률 조건 안에서 여유 최대). 데이터는 Git에 없는 `../data/10초_라벨링_결과/10초_라벨링_결과`이며 `SMARTCARE_LABEL_ROOT`로 바꿀 수 있습니다.

```powershell
.\.venv\Scripts\python.exe evaluate_wash_alerts.py dump                  # 확률 캐시 (CPU 약 30분)
.\.venv\Scripts\python.exe evaluate_wash_alerts.py fit                   # 교차검증 보고 → outputs/wash_alert_eval/
.\.venv\Scripts\python.exe evaluate_wash_alerts.py fit --write-policy    # 정상 세탁 43회 전체로 다시 맞춰 assets/alert_policy.json 저장
```

2026-12-08 교차검증(규칙을 고를 때 쓰지 않은 녹음으로 평가, 정상 세탁 43회 중 알림이 간 세탁 수):

| 평가 | 볼륨 0dB | -6dB | +6dB |
|---|---|---|---|
| 이전 정책 (규칙 선택 없음) | 43 | 41 | 43 |
| 무작위 5묶음 | 1 | 1 | 2 |
| 기종 묶음(A/B/C) 하나 빼기 | 1 | 1 | 6 |

0dB에서 남은 1회는 급수 소리가 유난히 큰 녹음(`7.6summer clothes2.55KG.mp3`)의 `inlet_hiss`이며 정상 여부는 [확인 필요]입니다. 녹음이 6dB 커지는 새 기종 조건의 오탐(14%)은 규칙으로 해결하지 못했고 모델 재학습 과제로 남깁니다. 43회는 작은 표본입니다(1/43의 95% 구간 약 0.1~12%).

대가: 합성 test 이벤트의 10초 조각 검출률이 일부 유형에서 낮아집니다(최악 볼륨 기준 동전 0.84, 끽끽 0.84, 쏠림 0.88, 급수 0.93, 덜덜 0.98, 베어링 1.00). 고장 소리가 세탁 중 10개 창(100초) 이상 나타나면 6유형 모두 세탁 단위 검출률 1.00, 5개 창이면 0.81~1.00입니다. 이 값은 창마다 독립 검출을 가정한 계산이며 실제 고장음이 한 세탁에 몇 번 나는지는 [확인 필요]입니다. 한두 번만 나는 소리는 알리지 않고, 알림은 첫 검출이 아니라 `repeats`번째 검출 때 나갑니다. 실험 경과와 결정 사항은 [docs/sohyungpark2/11](../docs/sohyungpark2/11_이벤트음_세탁단위_알림정책_오탐평가.md)에 정리했습니다.

**재학습 실험 (서버 미적용).** `train_wash_negatives.py`로 서비스 CRNN을 정상 세탁 전체('train' 녹음 28개)를 '이상음 아님'으로 넣어 미세조정한 모델과 그에 맞춘 규칙을 [docs/model_records/2026-12-08](docs/model_records/2026-12-08/README.md)에 보존했습니다. 두 모델 모두 보지 않은 테스트 정상 세탁 10회에서 이상 유형을 출력한 10초 창 6.9%→0.65%, 세탁 단위 알림 1/10(볼륨 0·±6dB)이며 합성 검출률은 유지됐습니다. 팀 기본 모델이 아니므로 `assets/`에는 넣지 않았습니다. 이 모델의 규칙은 `evaluate_wash_alerts.py fit --protocol holdout`으로 맞춥니다.

## 긴 시간의 알림 필요도 실험

사용자 결정(NOTE-08): 금속음의 존재만으로 알리지 않습니다. 작고 간헐적인 소리와 주변 운전음에 묻히는 반복음은 허용하고, 두드러지는 반복음 또는 매우 큰 단발 충격은 안내 대상으로 봅니다. ‘동’과 ‘쾅’의 실제 정량 경계는 별도 확인이 필요합니다.

`Detector.frame_features(pcm)`은 기존 CRNN의 40ms 특징 `[1,250,192]`를 반환합니다. 기존 9종류 출력과 가중치 형식은 유지합니다. `temporal_alert.py`는 이를 1초마다 평균·최댓값으로 요약하고, 과거 최대 5초 RMS 중앙값 대비 현재 RMS 및 같은 1초의 피크/RMS 차이를 붙여 386차원 토큰을 만듭니다. 추가 GRU(hidden 32)는 최근 90초를 처리합니다. 같은 토큰을 사용하는 단발 충격 출력부는 90초 누적 전에도 현재 10초 입력에 대한 점수를 반환합니다. 이 출력들은 고장 종류나 보정된 정답 확률이 아닙니다. 60초 하위 분위수를 배경 기준으로 사용한 초기 실험은 `temporal_alert_pilot/`에, 짧은 국소 기준으로 바꾼 비교는 `local_context_v2/`에 보존합니다.

```python
from detector import Detector
from temporal_alert import TemporalAlertSession

detector = Detector(encoder_assets)  # 학습에 사용한 CRNN 자산 폴더
session = TemporalAlertSession.load(detector, head_assets)
result = session.push(pcm)  # 정확히 10초, 16kHz 모노 PCM16
# result: alert_score(90초부터), impact_score(10초부터), calibrated=False
session.reset()  # 새 세탁 또는 입력 공백이 발생하면 초기화
```

각 세탁·기기에 별도 세션을 사용합니다. 특징 버퍼만 최근 90초를 보관하며 전체 원음을 누적하지 않습니다. 첫 90초에는 장기 점수를 만들기 위해 무음을 채우지 않습니다. 로딩 시 CRNN 가중치·정규화 파일의 해시와 특징 정의 버전이 학습 당시와 같은지 확인합니다. 에너지 특징만 쓰는 대조 모델은 서비스용 세션에 로드할 수 없습니다.

실험 결과는 `outputs/larco_eval/temporal_alert_pilot/`에 저장합니다. 실험 데이터는 사람이 정상으로 확인한 15초 배경을 이어 붙이고, 합성 금속 충격 또는 예시음 패턴을 상대 음량·반복 횟수를 달리해 삽입한 비교 데이터입니다. dB·횟수 조건은 실험 가정이며 실제 알림 기준이 아닙니다. 단발 충격 시점은 합성 충격음에만 알려진 정답을 사용하고, 사용자가 제공한 MP3의 발생 시각은 만들지 않습니다. 원본 배경 회차를 학습·검증·평가로 나누며, 예시음 7은 새 출력부 학습에서 제외합니다. 이런 합성 시험 성능을 실제 서비스 정확도로 제시하지 않습니다.

학습 레시피는 `python train_temporal_alert.py`로 실행합니다. 기존 회차 목록·검토 JSON과 Downloads의 두 예시 MP3가 필요합니다. 데이터가 코드와 다른 체크아웃에 있으면 `SMARTCARE_DATA_ROOT`에 데이터와 `outputs/`가 있는 `smartcare_server` 경로를 지정합니다. 기본 출력은 `local_context_v2/`이며 별도 실험은 `TEMPORAL_RUN`으로 분리합니다. 캐시의 모델·검토 파일·특징 버전이 다르면 재사용하지 않습니다.

현재 서버의 알림 경로에는 연결하지 않았습니다. 테스트는 `python -m unittest -v test_temporal_alert test_pipeline`로 실행합니다. 실제 서비스 적용 전에는 연속 녹음의 알림 필요도 정답, 수음 조건별 단발 충격 강도 기준과 독립 평가가 필요합니다.

## 이벤트 판정 내부의 세탁 맥락 층 실험

`context_event.py`는 기존 CRNN의 프레임 특징을 공유하여 급수·세탁·불림·탈수 확률을 추정하고, 확률의 가중 임베딩을 이벤트 출력부에 전달합니다. 원래 이벤트 로짓에 학습된 잔차를 더합니다. 특정 단계에서 특정 이벤트를 강제로 제거하지 않습니다. 단계 출력은 내부 보조 정보이며 사용자에게 단계 안내를 요구하지 않습니다. 현재 10초 안의 맥락을 추정하며, 여러 구간에 걸친 단계 전이 기억은 포함하지 않습니다.

추가 파라미터는 32,429개입니다. 초기 잔차는 0으로 기존 출력을 보존합니다. 실험에서는 CRNN을 고정하고 단계 출력부를 먼저 학습한 뒤 이벤트 잔차 출력부를 학습했습니다. 기존 임계값·중앙값 후처리는 그대로 사용합니다. `train_context_event.py`는 같은 크기의 맥락 없는 출력부, 추정 맥락 출력부, 정답 단계 제공 대조군을 비교하고 추정 맥락을 섞거나 균등하게 바꾼 평가도 저장합니다. 정답 단계 제공 모델은 실제 추론에 사용할 수 없습니다.

```python
from context_event import ContextualDetector

detector = ContextualDetector(encoder_assets, context_assets)  # predicted 체크포인트
result = detector.detect_with_context(pcm)  # 정확히 10초, 16kHz 모노 PCM16
# events, stage_probabilities, stage_probabilities_calibrated=False, experimental=True
```

실행은 `python train_context_event.py`, 검증은 `python -m unittest -v test_context_event test_temporal_alert test_pipeline`입니다. 다른 체크아웃의 데이터는 `SMARTCARE_DATA_ROOT`로 지정합니다. 출력은 `outputs/larco_eval/stage_context_pilot/`이며 추론 시 원본 모델·정규화·후처리 해시를 검증합니다. 서비스에는 자동 적용하지 않습니다.

2026-12-07 예비 시험: 학습 560개, 검증 228개, 평가 300개에서 전체 합성 프레임 macro F1은 기존 0.82046, 맥락 없는 추가 학습 0.85868, 추정 맥락 0.85941입니다. 맥락 자체의 추가 효과는 약 0.00074로 작고, 독립적인 개선 효과를 입증하지 못했습니다. 기존 도메인의 F1은 0.96619에서 0.94453으로 하락했습니다. 제공된 단계 정답 대비 평가 일치율 89%는 사람이 검증한 실제 단계 정확도가 아닙니다. 원음 단위 출력부 학습·평가 분리는 확인했지만 원래 인코더가 접한 자료와의 중복, 합성 정답, 분할별 LARCO 배경 회차 1개라는 제한이 있습니다. 정상 배경의 이벤트 부재를 전부 검수하지 않았으므로 이벤트를 추가하지 않은 구간의 검출 횟수를 실제 오탐률로 제시하지 않습니다.

### 강도 특징을 함께 학습하는 출력부

`intensity_features.py`는 기존 입력의 고정 정규화를 역변환하고 멜 파워를 합산한 후 로그 에너지로 바꿉니다. CRNN과 같은 40ms 간격의 250프레임에 다음 세 특징을 정렬합니다. 특징 계산에 정답 이벤트 시각·종류를 사용하지 않습니다.

| 특징 | 계산 | 의미·제한 |
| --- | --- | --- |
| 에너지 수준 | `10/log(10) * logsumexp(log_mel_power)`의 인접 두 프레임 평균, 80으로 나눔 | 녹음 신호의 멜 에너지 지표. 중첩 필터의 가중합이므로 파형 RMS·dBFS·실제 dB SPL이 아님 |
| 상대 두드러짐 | 에너지 수준에서 같은 10초 구간의 중앙값을 뺀 값, 20으로 나눔 | 전체 볼륨 변화에 불변인 보조 특징. 배경 분리 결과가 아니며 지속·반복음이 중앙값에 포함될 수 있음 |
| 순간 증가 | 직전 프레임 대비 양의 에너지 증가량, 20으로 나눔. 첫 프레임은 0 | 충격의 시작 단서. 큰 소리라는 사실만으로 금속음이나 이상을 확정하지 않음 |

보조 특징 세 개를 CRNN 특징·단계 확률 임베딩과 결합해 이벤트 출력부에서 학습합니다. 강도 포함 모델은 보조 파라미터 총 32,525개이며 이전 맥락 모델보다 96개 늘어납니다. 임계값·후처리·서비스 알림 규칙은 바꾸지 않습니다. `ContextualDetector`는 새 설정의 `intensity_version`을 검증하며 이전 강도 없는 체크포인트도 그대로 로드합니다.

`python train_intensity_context.py`는 기존 원음 분할·정답과 고정 CRNN·고정 단계 출력부를 사용합니다. 동일 크기 모델에서 강도 입력 없음(0), 상대 두드러짐·순간 증가만 사용, 세 특징 모두 사용을 세 시드로 비교합니다. 검증 세트로 에포크와 각 조건의 대표 체크포인트를 선택한 뒤 평가 세트를 측정합니다. 초기 시드 세 개의 차이는 새로운 현장 데이터의 불확실성을 대체하지 않습니다. 출력은 `outputs/larco_eval/intensity_context_pilot/`이며 `SMARTCARE_DATA_ROOT`는 앞 실험과 같습니다.

±6dB 시험은 수치 바닥값을 고려해 멜 파워를 변환한 특징 공간의 민감도 시험입니다. 실제 파형 클리핑·마이크 자동 이득 제어·거리 변화 시험이 아닙니다. 상대 강도 입력만 사용해도 원래 CRNN 특징은 볼륨에 영향을 받을 수 있습니다. 테스트는 `python -m unittest -v test_intensity_features test_context_event test_temporal_alert test_pipeline`입니다. 실제 ‘쾅’과 작은 금속음의 알림 기준을 이 실험으로 확정하지 않습니다.

2026-12-07 비교 결과: 세 시드의 평가 전체 합성 프레임 macro F1 평균은 강도 없음 0.85659, 상대 특징 0.85490, 전체 특징 0.85476입니다. 강도 특징의 안정적인 개선은 관측되지 않았습니다. 검증으로 선택한 각 조건의 대표 모델에서는 이벤트 존재 재현율이 모두 0.91111, 이벤트 미추가 120개 중 이상 유형이 출력된 구간이 모두 13개로 같았습니다. 이 13개는 사람이 이벤트 부재를 검증한 오탐 수가 아닙니다. 특징 공간 ±6dB 시험도 개선 근거를 보여주지 않았습니다. 강도 특징을 기본 서비스 경로에 채택하지 않으며, 결과와 체크포인트는 실험 비교용으로 보존합니다. 대표 모델의 실제 원음 추론, 이전 체크포인트 호환, 잘못된 특징 버전의 로딩 거부를 확인했습니다.

### PANNs 사전학습 특징을 이용한 이벤트 전이학습

`panns_event.py`는 공식 `Cnn14_16k_mAP=0.438.pth`를 엄격히 로드하고 16kHz·FFT 512·hop 160·64 mel·50~8000Hz 전처리를 사용합니다. 기존 CRNN의 정규화된 Log-mel 입력을 재사용하지 않습니다. 원 저자의 모델·전처리 근거는 [PANNs 공식 저장소](https://github.com/qiuqiangkong/audioset_tagging_cnn), 체크포인트는 [공식 배포 기록](https://zenodo.org/records/3987831)입니다. 가중치 다운로드는 공식 MD5와 대조하고 SHA-256을 기록합니다. 서비스 경로에는 자동 연결하지 않습니다.

`prepare_panns_transfer.py`는 기존 합성 레시피로 원음을 재생성해 이전 CRNN Log-mel 캐시와 정답이 비트 단위로 같은지 검증합니다. 기존 학습 560·검증 228·평가 300개 분할과 원음 식별자는 유지합니다. 원본 레시피·메타데이터·음원·센서가 필요하며 데이터 위치는 `SMARTCARE_DATA_ROOT`로 지정합니다. 생성 데이터·가중치·캐시는 `outputs/larco_eval/panns_transfer/`에만 저장합니다.

고정 CNN의 3번째 블록 특징(125×256)과 6번째 블록 특징(31×2048)을 시간 축으로 정렬해 결합합니다. 본 비교의 출력부는 128차원 투영, 단계 확률 임베딩, 시간 합성곱 2층과 9종 이벤트 출력을 학습합니다. 시간 커널은 3, dilation은 1·4입니다. 단계 출력에는 기존 자동·센서 단계 정답의 보조 손실을 사용하며 단계별 강제 차단을 하지 않습니다. CNN 전체를 재학습하는 방식이 아닌 고정 사전학습 특징의 전이학습입니다. 얕은 특징은 80ms, 깊은 특징은 320ms 간격이므로 40ms로 출력 보간해도 잃은 시간 정보가 복원되지는 않습니다.

```powershell
python -m pip install -r requirements-panns.txt
python prepare_panns_transfer.py
python train_panns_transfer.py
python -m unittest -v test_panns_event test_intensity_features test_context_event test_temporal_alert test_pipeline
```

학습은 맥락 층 유무를 같은 크기의 출력부·세 초기 시드로 비교합니다. 검증 데이터로 에포크·대표 시드를 선택한 뒤 평가합니다. 기존 클래스 임계값과 중앙값 후처리를 유지하므로 PANNs 확률에 대한 별도 보정은 하지 않습니다. 이 임계값은 기존 CRNN용이라는 비교 한계도 결과에 기록합니다. 사전학습 AudioSet은 외부 데이터이며 원래 CRNN과 사전학습 예산이 같은 실험은 아닙니다. `PannsDetector(checkpoint, head_assets)`는 체크포인트 SHA-256·특징 버전·클래스 순서를 확인하고 기존 이벤트 반환 형식을 사용합니다.

CPU에서 GRU 출력부의 반복 학습 비용이 커 평가 점수를 측정하기 전에 시간 합성곱 출력부로 본 비교를 확정했습니다. 완료된 GRU 예비 모델과 당시 코드 스냅샷은 보존합니다. 본 비교의 모델·선택·결과는 `panns_transfer/temporal_conv_v1/`에 구분해 저장하며, 추론 로더는 출력부 버전으로 두 구조를 구분합니다. 세 시드는 `--worker-seed 20261207`처럼 각각 실행할 수 있고, 모두 완료한 뒤 `--evaluate-only`로 선택·평가합니다. 특징은 메모리 매핑으로 공유하며 완료된 체크포인트를 재사용합니다. 입력·학습 설정을 바꾸는 별도 실험은 기존 결과를 덮어쓰지 않고 새 실행 폴더로 분리해야 합니다.

출력부 학습 설정은 AdamW, 학습률 `5e-4`, weight decay `1e-3`, 배치 24, 최대 60에포크, 검증 개선이 12에포크 없으면 종료입니다. 손실은 기존 방식의 클래스 가중 BCE와 단계 보조 CE의 `0.1`배 합입니다. 학습·검증·평가의 이벤트 정답과 단계 보조 정답의 성격은 앞 실험의 제한을 그대로 가집니다. 초기 시드는 20261207·20261208·20261209이며 검증 선택 기준은 LARCO 6종 macro F1과 기존 도메인 9종 macro F1의 동일 가중 평균입니다.

`verify_panns_encoder.py`는 공식 코드를 별도 스냅샷으로 보관하고 원래 527종 분류 출력이 같은지 확인합니다. 최초 확인에서는 최대 절대 오차 0, CPU 2스레드의 10초 인코더 처리 약 0.42초를 관측했습니다. 입력 구성·동시 요청 등에 따라 지연은 달라집니다. 오래된 공식 체크포인트의 NumPy 통계는 공식 MD5를 먼저 검증한 다음 지정한 NumPy 생성자만 허용해 `weights_only=True`로 로드합니다.

`evaluate_panns_reviews.py`는 학습·검증으로 체크포인트 선택을 마친 뒤 과거 사람이 검토한 15초 음원에 적용합니다. 실제 10초 두 구간을 겹쳐 넣어 전체 15초를 덮고, 구간 하나에 여러 출력이 생겨도 클립 단위로 한 번 셉니다. 검토 정답이 `normal_operation` 또는 `actual_event`인 경우만 평가하며 불확실 4개는 제외합니다. `actual_event`는 거친 이벤트 존재 정답으로, 세부 유형·시각·고장·알림 필요도 정답을 만들지 않습니다. 과거 모델로 골라낸 사례이므로 전체 정상 운전의 무작위 오탐률이나 새 독립 평가로 표현하지 않습니다. 학습·검증 원음과 겹치지 않는 검토 사례의 수치도 별도로 보존합니다.

2026-12-07 결과: 본 비교의 세 시드 평균 합성 평가 전체 9종 F1은 맥락 없음 0.81511, 맥락 포함 0.81425, 기존 CRNN은 0.82046입니다. 이상 유형 6종만의 F1 평균은 각각 0.86061·0.85288·0.74766으로 일부 유형의 개선이 있습니다. 맥락 없는 PANNs의 `rattle_buzz` F1은 평균 0.89090, 기존 CRNN은 0.44163이지만 `coin_hits`는 0.94028에서 0.90130으로 낮아졌고 기어 동작음도 크게 낮아졌습니다. 학습 전체 F1 평균 0.96758 대비 평가 0.81511의 차이가 커 일반화 위험이 남습니다. 이 결과로 사전학습 PANNs의 모든 구성이나 종단간 미세조정의 성능까지 판단하지 않습니다.

검증으로 선택한 대표 PANNs 두 조건 모두 과거 정상 검토 23개 중 1개에 이상 유형을 출력했고, 이벤트 존재 검토 9개 중 3개에 이상 유형을 출력했습니다. 기존 CRNN은 각각 23개·9개였습니다. 학습·검증 회차가 겹치지 않는 부분집합도 정상 19개 중 1개, 이벤트 8개 중 3개였습니다(기존 CRNN은 각각 19개·8개). 오탐에 해당하는 출력이 감소했지만 미탐이 증가했으므로 서비스 교체를 하지 않습니다. 유형·시각 정답 없는 거친 검토 결과이며 고장 정확도가 아닙니다. 단일 시드 GRU 예비 모델의 합성 전체 F1은 0.79937, 같은 검토 집계는 PANNs 대표 모델들과 같았습니다. GRU 결과는 본 비교의 세 시드 평균과 혼합하지 않습니다. 예비 비교는 `evaluate_panns_gru_pilot.py`로 재현합니다.

실제 원음 추론과 다른 인코더의 체크섬 거부를 확인했습니다. CPU 2스레드의 전체 10초 입력 추론은 관측상 약 0.43~0.56초이며 동시 요청 부하를 검증한 수치는 아닙니다. 가중치와 전체 이력은 `panns_transfer/temporal_conv_v1/`에 보존하고 기존 서비스 모델은 유지합니다.

### PANNs + 맥락으로 원본 ZIP 전체 재검사

사용자 선택에 따라 `context/20261209`를 고정해 원본 ZIP의 고유 녹음 43개를 재검사합니다. 중복 별칭 9개를 제외하며, 이전 CRNN 전체 검사 때 만든 동일한 16kHz 모노 PCM16 FLAC을 사용합니다. 임계값·후처리를 바꾸거나 소리를 합성·음량 보정·제거하지 않습니다. 파일 마지막 10초 미만은 실제 마지막 10초를 겹쳐 입력하고 이미 처리한 시간의 검출을 다시 세지 않습니다. 서비스 모델 교체·알림·DB 기록과는 별개의 오프라인 검사입니다.

출력은 `outputs/raw_zip_panns_context_20261207/`입니다. 원시 검출과 같은 유형의 간격 0.2초 이내를 묶은 청취 구간을 구분하며, 검출 앞뒤 2초를 포함한 음원을 제공합니다. 파일·배치별 체크포인트로 중단 후 이어갈 수 있고, 입력 파일·인코더·출력부·설정 해시를 확인합니다. 완료 후 청취 파일 전체를 입력 PCM과 비트 단위로 비교하고 결과 JSON·음원 ZIP을 검증합니다. 원본의 ‘정상’ 명칭만으로 모든 검출을 오탐으로 확정하지 않습니다.

CPU 실행은 FP32와 동일 가중치를 유지합니다. channels-last와 고정 추론 그래프 최적화의 표본 최대 확률 차이는 약 `3.2e-6` 이내였으며, 배치 출력과 기존 공개 추론 경로의 이벤트 시각을 대조합니다. 로컬 청취 도구는 `http://127.0.0.1:8020/`이며 분석 중에는 완료된 파일만 집계합니다. LG 공식 예시는 별도 원음으로 병치하며 해당 원인의 정답으로 취급하지 않습니다. 로컬 분석·청취 보조 스크립트는 이 체크아웃의 `outputs/simulation_80min/`에 있고 Git에서 제외됩니다.

### 사용자 지정 참고음을 반영한 CRNN + 맥락 실험

`spectral_context_event.py`는 기존 CRNN + 단계 확률 잔차 모델을 바탕으로, 급수 출력에만 학습형 주파수 보조 잔차를 추가합니다. 보조 특징은 2kHz 이상·4kHz 이상 멜 파워 비율, 멜 파워 중심 주파수, 고주파 대역 평탄도, 고·저주파 파워비의 구간 중앙값 대비 차이입니다. 2·4kHz는 특징 계산용 대역 경계이며 수압·이상 판정 임계값이 아닙니다. 학습 분할의 이벤트 미추가·급수 단계 사례에서 특징 정규화 기준을 계산합니다. 이 단계 정답도 기존 자동·센서 라벨이며 실제 수압을 측정한 정답이 아닙니다. 고주파가 많다는 이유만으로 급수 이상을 확정하거나 다른 이벤트를 제거하지 않습니다.

사용자 지정 `C:/Users/aicam/Desktop/LG_SmartCareAI/outputs/reference_audio/`의 Samsung·Bosch 금속음 MP3와 LG 4초 마찰음 WAV를 사용합니다. 금속 참고음은 `coin_hits`라는 음향 유형의 약한 파일 단위 정답이며 통 내부 동전·펌프 고장 등 원인을 확정하지 않습니다. 긴 참고음의 실제 10초 입력들을 하나의 약한 정답 묶음으로 학습하며 모든 프레임에 양성 정답을 붙이지 않습니다. 4초 LG 음원은 사람이 정상으로 분류한 10초 배경에 넣고, 참고음이 삽입된 범위 안에서 존재 여부만 학습합니다. 원음에는 원래의 배경음이 포함돼 있으며 소리 분리는 하지 않습니다.

`train_reference_context.py`는 기존 강한 합성 정답, 사람이 검토한 정상·이벤트 클립, 참고음 혼합의 약한 존재 손실을 함께 사용합니다. 원본 전체 검사 결과를 정상 정답으로 간주해 학습하지 않습니다. 배경 회차는 학습·검증·평가 간 분리하며 같은 참고음의 다른 배경 혼합은 독립 참고음 평가가 아닙니다. 초기 3에포크는 기존 인코더를 고정하고 이후 마지막 CNN 블록·GRU만 작은 학습률로 조정합니다. 원래 이벤트 선형층·BN 통계·정규화·후처리는 고정합니다. 참고음만 추가한 대조 모델과 급수 주파수 특징까지 추가한 모델을 비교합니다.

기본 실행은 `SMARTCARE_DATA_ROOT`를 지정하고 `python train_reference_context.py`입니다. 기본 결과는 `outputs/larco_eval/reference_context_v1/`이며 추가 실행은 `REFERENCE_CONTEXT_RUN`으로 분리합니다. 학습률·기간·참고음과 정상 손실 가중치는 `REFERENCE_HEAD_LR`, `REFERENCE_ENCODER_LR`, `REFERENCE_EPOCHS`, `REFERENCE_POS_WEIGHT`, `REFERENCE_NEG_WEIGHT`로 기록합니다. `REFERENCE_SELECTION_POLICY=balanced`는 검증 합성 F1·사람 검토의 균형 점수·참고음 혼합 검출의 가중 점수를 우선하며 기존 회귀 보존 기준 충족 여부를 별도로 공개합니다. 기준 미달 모델을 서비스에 자동 적용하지 않습니다. 테스트는 `python -m unittest -v test_spectral_context_event test_context_event test_pipeline`입니다.

세 참고음은 모두 학습 자료이므로 그 재검출을 일반화 정확도로 제시하지 않습니다. 평가·검토 데이터도 이전 개발에서 사용한 자료이며 새로운 독립 시험이 아닙니다. 수정 모델의 원본 ZIP 재검사와 기존 CRNN + 맥락의 비교는 `outputs/raw_zip_reference_context_20261207/`, 청취 화면은 `http://127.0.0.1:8021/`에 별도로 저장합니다. 실제 서비스의 확실성·발생 빈도·수압 기준은 이 실험만으로 확정하지 않습니다.

이후 기존 기능 손상을 줄이기 위해 `TargetedContextHead`와 `train_targeted_reference_context.py`를 추가했습니다. 최신 후보는 `outputs/larco_eval/reference_context_targeted_v1/spectral/`입니다. 기존 CRNN 인코더·맥락 출력부를 모두 고정하고 급수(0)·금속 충돌(3)·마찰(4)에만 학습형 잔차를 더합니다. 나머지 6유형의 로짓은 비트 단위로 보존하며 자동 테스트와 학습 결과에서 확인합니다. 원음의 절대 녹음 조건도 반영하도록 Samsung·Bosch 원음 자체와 정상 배경 혼합을 모두 학습에 사용합니다. 원음 재검출 역시 학습 예시 점검입니다. LG 4초 파일은 실제 10초 배경에 삽입한 존재 검사로 평가합니다.

최신 후보의 기존 합성 평가 9종 F1은 83.17%(기존 맥락 모델 85.94%)입니다. 급수 F1은 73.93%(기존 71.41%, 급수 주파수 보조 특징이 없는 대조 후보 70.65%)로 이 개발 평가에서는 개선됐지만 실제 강한 수압 검증은 아닙니다. Samsung·Bosch 원음 모두 목표 금속 충돌 유형을 출력하고, LG 참고음의 평가 배경 혼합 3개에서도 마찰 유형을 출력합니다. 학습에 쓴 예시이므로 독립 정확도가 아닙니다. 과거 정상 검토 5개에서 이상 유형이 나온 클립은 4개에서 5개로 늘었고, 서비스에 적용하지 않습니다. 초기 미세조정 후보의 F1 78.65%와 원본 검사 결과도 별도로 보존합니다.

최신 후보의 원본 전체 재검사 폴더는 `outputs/raw_zip_reference_context_targeted_20261207/`입니다. 로컬 도구 실행 시 `REFERENCE_CONTEXT_SELECTED_RUN=reference_context_targeted_v1`, `CONTEXT_AUDIT_RUN=raw_zip_reference_context_targeted_20261207`을 지정합니다. 청취 서버도 같은 `CONTEXT_AUDIT_RUN`을 사용하며 8021번 포트에서 최신 후보와 기존 맥락 모델을 비교합니다. 검출량은 유형별 출력 합계이며 실제 고장 건수나 고유 물리 사건 수가 아닙니다.

사용자는 금속음·마찰음 참고음 모두 탈수 단계였다고 확인했습니다. `STAGE_WEIGHTED=1`로 실행하면 `reference_context_spin_weighted_v1/`에 단계 가중 후보를 별도로 학습합니다. 기존 CRNN·기존 맥락 출력은 고정하고, 별도 단계 보정 출력과 급수·금속·마찰 잔차에만 학습을 허용합니다. 단계 교차 엔트로피 가중치는 1.0(앞선 공동 미세조정 실험의 0.1 대비 10배), 새 이벤트 보정 층에 넣는 단계 확률 크기는 3배입니다. 이는 실험 하이퍼파라미터이며 더 중요한 판단을 보장하는 보정 확률이나 실제 단계 정확도가 아닙니다. 참고음 출처 단계는 탈수로 학습하되 혼합 배경 전체를 탈수 정답으로 바꾸지 않고 참고음 지원 구간의 특징에 약한 단계 정답을 적용합니다. 탈수 외 구간의 이벤트를 강제로 제거하지 않습니다. 20에포크 한 번을 실행하며 추가 대규모 검토 없이 청취용 원본 검사로 연결합니다.

## 독립 단계 판별 및 날카로운 급수음 실험

`train_separated_stage_event.py`는 기존 CRNN을 고정하고 `assets/stage_cnn/improved`의 독립 단계 CNN을 사용합니다. 이벤트 학습이 단계 판별기를 탈수 쪽으로 끌어가지 않도록 단계 가중치는 고정합니다. 금속·마찰 참고음은 탈수, 사용자 지정 LG `WM_noise3_watersupply.mp3`는 급수 배경에만 혼합합니다. 기존 일반 급수 라벨을 날카로운 이상 급수의 정답으로 재사용하지 않습니다.

사용자가 결정한 정책으로, 급수 점수가 0.5 이상이고 최상위인 10초 창에서는 금속·마찰 출력을 제외하고 급수 참고음 검출만 허용합니다. 다른 단계의 다른 이벤트는 보존합니다. 단계 불확실은 별도로 표시하며, 차단 전 이벤트도 저장합니다. 단계 오류로 실제 금속·마찰이 누락될 수 있습니다. 급수 출력은 참고음 유사성이고 수압·고장·청각적 고통의 측정값이 아닙니다. 단일 급수 참고음의 배경 혼합 재검출은 독립 정확도가 아닙니다. 서비스 모델은 교체하지 않습니다.

실행 시 `SMARTCARE_DATA_ROOT`를 기존 데이터 폴더로 지정합니다. 결과는 `outputs/larco_eval/independent_stage_sharp_water_v1/`, 원본 청취 재분석은 `outputs/raw_zip_independent_stage_20261207/`에 저장합니다. 사용자 확인 구간 `170329_1501.mp3` 360초는 학습에 사용하지 않고 변경 확인에만 사용합니다.

## 단계 추정의 시간 맥락 GRU 실험

`train_temporal_stage.py`는 기존 단계 CNN을 고정하고 516차원 단계 특징을 작은 단방향 GRU(은닉 64)에 넣습니다. 현재 10초와 직전 최대 5개 창(50초)만 사용하며 미래 음원·절대 경과 시간·고정 단계 순서·출력 평활화를 사용하지 않습니다. 단계 출력만 바꾸고 이벤트 CRNN·참고음 출력부와 급수 제외 규칙은 보존합니다. 정상 급수음을 마찰 반례로 추가 학습하지 않습니다.

기존 단계 라벨 중 신뢰도 높음 자료를 기존 CNN과 같은 녹음별 train/val/test로 분리해 30에포크 학습하고 검증 macro F1으로 선택합니다. `170329_1501.mp3`는 학습에서 제외합니다. 라벨에는 의사 라벨이 포함되어 있어 평가 일치율을 실제 기기의 단계 정확도로 제시하지 않습니다. 같은 GRU에 현재 창만 넣는 비교와 기존 독립 CNN 비교도 저장합니다. 결과는 `outputs/larco_eval/temporal_stage_gru_v1/`입니다.

`TemporalStageDetector.forward_sequence(x, history)`와 `detect_with_history(pcm, history)`는 결과와 과거 특징을 반환합니다. 파일·기기·세탁 회차 변경이나 입력 누락 시 호출자가 history를 초기화해야 합니다. 별도 요청의 입력을 같은 history로 섞으면 안 됩니다. 과거 정보를 실수로 버리는 것을 막기 위해 기존 `detect()` 단일 창 API는 이 모델에서 오류를 반환합니다. 원본 재검사 도구는 파일마다 history를 초기화하고 겹치는 마지막 잔여 창도 별도로 초기화합니다. 실제 서버에는 아직 연결하지 않습니다.

2026-12-07 한 번의 실험에서는 검증 macro F1으로 2에포크 체크포인트가 선택됐습니다. 학습에서 분리한 3개 녹음의 의사 단계 라벨 1,056창에 대한 macro F1은 기존 독립 CNN 0.98015, 시간 맥락 GRU 0.98721, 같은 GRU의 현재 창만 사용한 비교 0.97761입니다. 급수 재현율은 기존과 같은 0.97653이므로 급수 문제 전반이 해결됐다는 근거가 아닙니다. 신고 파일 00:50–01:00은 탈수에서 급수로 바뀌어 59.84초 마찰 출력이 제외됐지만, 01:00–01:10은 탈수로 남아 61.68초·63.08초 마찰 출력은 남았습니다. 추가 사례에 맞춘 재튜닝은 하지 않았습니다. 원본 비교는 `outputs/raw_zip_temporal_stage_20261207/`와 8021번 청취 화면에서 제공합니다.

## LG 4초 마찰 참고음 학습 제외

사용자 결정에 따라 `lg_squeak_model_segment_04-08s.wav`와 동일 SHA-256의 복사본을 `reference_policy.py`에서 학습 제외합니다. 해당 참고음의 원음·배경 혼합을 만들지 않고, 이를 학습한 `reference_context_targeted_v1` 출력부도 초기 가중치로 사용하지 않습니다. 참고음 추가 이전 `stage_context_pilot/predicted`에서 새 보정 출력을 초기화해 남은 Samsung·Bosch 금속음과 LG 3번 급수음으로 다시 학습합니다. 기존 데이터의 마찰 클래스 자체는 유지합니다.

제외 후 이벤트 출력부는 `independent_stage_no_lg_squeak_v1/`, 기존 단계 GRU를 그대로 연결한 후보는 `temporal_stage_no_lg_squeak_v1/`입니다. `export_temporal_reference_exclusion.py`가 단계 인코더·GRU 체크섬 일치와 활성 참고음 목록의 제외를 확인합니다. GRU는 원래 이 4초 참고음을 학습하지 않아 재학습할 필요가 없습니다. 이전 후보는 비교용으로 보존하고 서비스에는 적용하지 않습니다.

청취 결과는 `outputs/raw_zip_temporal_no_lg_squeak_20261207/`에 저장하며 화면에서 ‘LG 포함 모델’과 ‘LG 제외 모델’을 비교합니다. LG 4초 원음은 학습 제외라고 표시한 수동 비교용으로만 남깁니다. 초기 가중치와 학습 이력도 달라졌으므로 검출량 차이를 그 참고음 하나의 인과 효과나 실제 탐지 정확도로 해석하지 않습니다. 최종 서비스 채택·실제 이상음 미탐 여부는 사람이 확인해야 합니다.
