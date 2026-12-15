# LG SmartCareAI · 선택 모델

2026-12-09 사용자가 선택한 모델은 **`representative_joint_v1`** 입니다. `selected_model.json`이 모델 묶음과 해시를 고정합니다. 과거 독립 이벤트 출력부·PANNs·NMF·시간 보정 실험은 현재 선택 경로에서 제거했습니다.

## 선택 모델 실행

Python 환경에서 다음을 실행합니다. 모델 파일은 저장소에 포함돼 있어 로컬 `outputs/`나 원본 데이터가 없어도 업로드 분석을 시작할 수 있습니다.

```powershell
python -m pip install -r requirements-model.txt
python serve_prerecorded_demo.py --port 8034
```

브라우저: **http://127.0.0.1:8034/**. 50초 WAV/FLAC 등의 파일을 선택하고 `파일 전체 분석` 또는 `분석하면서 듣기`를 누릅니다. 사전 녹음 파일 전체를 분석하므로 재생 50초를 기다리지 않습니다. 모델 최초 로딩 시간은 개별 파일 처리 시간과 별개입니다.

기존 로컬 시연 음원과 검토 사례도 메뉴에 표시하려면 다음과 같이 데이터 루트를 추가합니다. 시연 음원·DB·개인 검토 결과는 Git에 포함하지 않습니다.

```powershell
python serve_prerecorded_demo.py --data-root "<로컬 smartcare_server 폴더>" --port 8034
```

## 확정한 판정 방식

```text
50초 파일 → 16kHz 모노 PCM → 10초 5구간
  → Log-mel + 고정 CRNN 특징
  → 공동 분류 출력부(정상·배경 + 이벤트 6종)
  → 구간마다 대표 소리 1개
  → 같은 이벤트가 3구간 이상이면 최종 후보 1개
```

대표 점수 0.6 미만 또는 1·2위 점수 차 0.1 미만은 보류합니다. 정상·배경과 보류는 이상 표에 포함하지 않습니다. 한 구간이 한 표만 가지므로 두 종류가 동시에 3표 이상을 얻을 수 없습니다. 이것은 종류 구분이 항상 정확하다는 의미는 아닙니다.

분류 종류는 급수 쉬익·불균형 충격·덜덜 진동·금속 충돌·끽끽 마찰·베어링 마모입니다. 단계 추정은 acoustic_lr로 참고 표시만 하며, 선택 분류기의 입력이나 강제 차단 조건으로 사용하지 않습니다. 출력 구간은 10초 대표 구간이며 정확한 순간 이벤트 경계가 아닙니다.

## 모델 묶음과 코드

| 경로 | 역할 |
| --- | --- |
| `selected_model.json` | 선택 모델·묶음 경로·해시·선택일 |
| `assets/representative_joint_v1/` | 약 1.5MB의 출력부·CRNN 인코더·정규화·단계 표시용 모델·해시·평가 기록 |
| `representative_event.py` | 7종 공동 출력부·대표 선택·3/5 표결 |
| `representative_features.py` | Log-mel·상대 RMS 등 선택 모델의 특징 계산 |
| `representative_runtime.py` | 해시 검증·선택 모델 로드·50초 추론 |
| `serve_prerecorded_demo.py` | 로컬 파일 분석 API와 시연 화면 |
| `waveform_viewer/prerecorded_demo.html` | 대표 5구간·최종 후보·처리 시간·청취 |
| `train_representative_event.py` | 별도 학습 캐시와 원본을 이용한 공동 학습 |
| `save_selected_model.py` | 학습 산출물에서 검증된 선택 모델 묶음 저장 |
| `evaluate_representative_demo.py`, `verify_representative_demo.py` | 로컬 시연 파일의 평가·실 API 검증 |
| `export_representative_comparison.py` | 남은 오류를 포함한 기존·선택 모델 비교 기록 출력 |
| `serve_cycle_waveforms.py` | 기존 로컬 파형·청취 기록 열람용 정적 서버 |

`representative_runtime.py`는 학습 코드나 과거 보정 모델을 import하지 않습니다. 묶음의 파일 해시와 선택 등록 해시가 다르면 실행을 중단합니다. 원본 녹음은 묶음에 포함하지 않습니다.

## 학습 자료와 확인된 한계

고정 CRNN의 250×192 특징, 시간 합성곱, 스펙트럼 형태 및 상대 RMS 140개 요약 특징을 공동 출력부에 사용합니다. 새 금속 양성은 삼성 참고음 **2–13초만** 사용했고, 인공 동전음·Bosch 금속음·이전 마찰 양성은 새 공동 학습에서 제외했습니다. LG 급수·지정 LG 마찰·Bosch/Beko 치우침·LG 진동 참고음을 함께 사용합니다. 진동에는 기존 인공 자료도 보완하며 베어링은 인공 자료만 있습니다. 고정 인코더의 이전 학습 이력은 남아 있습니다.

학습/검증/평가 10초 입력은 1520/540/580개이며, 검증 기준으로 epoch26을 선택했습니다. 배경 원본은 분할했지만 동일 참고음이 여러 분할에 재사용됩니다. 새로운 기기나 새로운 고장 원음의 일반화 정확도로 제시하지 않습니다.

- 같은 시연 8파일은 목표 종류 하나만 최종 통과했습니다. 이는 학습 참고음을 다시 합성한 개발 점검입니다.
- 기존 어려운 7파일 중 1·2·4번은 치우침, 3·5·7번은 보류, **6번 LG 진동 참고음은 여전히 금속으로 잘못 통과**했습니다.
- 별도 정상·배경 10초 입력 200개 중 5개가 이벤트 대표로 선택됐습니다. 50초 단위 오탐률은 아닙니다.
- 구간마다 대표 하나만 고르므로 같은 10초에 섞인 부차적인 이벤트는 놓칠 수 있습니다.
- 음량 증폭은 시연 재생 또는 명시된 시연 파일에만 적용합니다. 학습 원본을 시연 음량으로 덮어쓰지 않습니다.

이 모델은 사용자가 선택한 **시연용 기준 모델**이며 실제 고장 확정이나 서비스 일반화 검증을 완료했다는 의미는 아닙니다.

## 파일 분석 API

| 요청 | 내용 |
| --- | --- |
| `GET /api/examples` | 선택 모델·준비 상태·로컬 시연 파일 목록. 파일이 없어도 모델 실행 가능 |
| `POST /api/analyze-example` | JSON `{ "id": "..." }`의 허용된 로컬 시연 파일 분석 |
| `POST /api/analyze` | 음원 바이트 본문 업로드. 파일명으로 종류를 판단하지 않음 |

파일은 24MB 이하, 49.95–50.05초, 1/2채널, 8–96kHz로 검증하고 16kHz 모노로 변환합니다. 응답에는 `model`, `decision_mode`, `window_representatives`, `decisions`, `events`, `stages`, `context_usage`, 입력 해시와 실제 처리 시간이 포함됩니다. 업로드는 메모리에서 처리하며 저장하지 않습니다. 서버 분석 제한 30초·화면 제한 35초이며, 입력 오류·동시 처리·시간 초과는 안내합니다. 점수는 보정된 고장 확률이 아닙니다.

## 검증과 재학습

```powershell
python -m unittest test_representative_event test_selected_model test_prerecorded_demo
```

로컬 시연 자료가 있으면 `python verify_representative_demo.py --data-root "<데이터 루트>"`로 실제 HTTP 분석을 검증합니다. 새 모델 선택 이후에는 기존 독립 모델 비교 서비스 경로를 실행 코드에서 제거하고 과거 결과만 보존했습니다. 이전 15개 파일의 대표·최종 표결과 입력 해시를 비교해 정리 전후 결과가 같은지 점검합니다.

재학습에는 저장소에 없는 로컬 원본과 이전 학습 캐시가 필요합니다. 기존 참고음의 출처 해시와 배경 분할을 그대로 검사합니다.

```powershell
python train_representative_event.py --data-root "<데이터 루트>"
python save_selected_model.py --data-root "<데이터 루트>"
```

## 정리한 실험 기록

현재 실행에서 참조되지 않는 Python 실험 파일 109개, 옛 화면 템플릿 22개, PANNs 전용 requirements를 제거했습니다. 삭제 전에 코드 173개를 로컬 `outputs/model_cleanup_backup_20261209.zip`에 백업했습니다. 과거 `outputs` 평가 결과·검토 정답·원본 음원과 `docs/model_records` 기록은 보존하며 Git에는 원본·DB·로컬 실행 비밀정보를 추가하지 않습니다. 최종 선택 근거와 한계는 `assets/representative_joint_v1/evaluation.json` 및 팀 문서의 NOTE-62 이후 기록에 정리합니다.

## 기존 실시간 API·DB 서버

**아래 8000번 서버는 기존 10초 CRNN·k-NN·DB 경로입니다. 선택한 대표소리 모델의 실시간 마이크 통합은 아직 하지 않았습니다.** 기존 DB·사용자·기기·알림 기능을 임의로 변경하지 않고 보존했습니다. 위 8034번 파일 분석과 구분해서 실행합니다.

### 실행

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

### 정상 범위 이탈 판정 (becken_정상범위_이탈_판정기 연결)

`anomaly.py`가 서버 입력(16kHz)을 11,025Hz로 바꿔 `becken_정상범위_이탈_판정기/src/pipeline.py`에 넣습니다. 판정 내용과 근거는 [becken_정상범위_이탈_판정기/README.md](../becken_정상범위_이탈_판정기/README.md).

- **단계 정보를 쓰지 않습니다.** 단계 CNN은 becken 녹음에서 센서 단계와 54%만 일치했고, 단계 구분 없는 판정기가 오히려 오탐이 적었습니다(정상 교차검증 1.1%, 3단계 3.3%; 25℃ 정상 0%, 3단계 8.7%; 고장 경보 모두 100%).
- 10초 결과는 1초 특징 계산 때문에 **다음 10초를 받을 때** 나오며, 다음 `detection` 메시지의 `anomaly` 목록에 담깁니다(창마다 `detection` 하나는 그대로). 연결이 끝나면 마지막 조각까지 판정해 `wash_sessions.anomaly_summary`에 세탁 요약을 남깁니다.
- 정상에서 가장 조용한 조각보다 6dB 더 조용하면 '무음'으로 두고 판정하지 않습니다(마이크 끊김).
- 이벤트 CRNN의 `event` 알림은 즉시 보냅니다. k-NN은 분석·DB 저장만 계속하고, 중간 `anomaly`·`combined` 알림을 보내지 않습니다. 과거 알림 기록은 보존합니다.
- `{"type":"end"}`를 받은 경우에만 세탁 완료로 확정합니다. 이번 세탁에 경보가 있으면 `wash_summary` 알림을 한 번 보내고, 동일 기기의 최근 완료 세탁 3회 중 2회 이상 경보이면 그 대신 `repeat` 알림을 한 번 보냅니다. 정상 완료는 푸시 없이 요약만 저장합니다.
- 네트워크 연결 종료·오류는 중단 기록이며 완료 알림과 반복 이력에 넣지 않습니다. 마지막 미완성 10초 창은 버리고 `discarded_bytes`로 반환합니다. 연결 재개 시 이전 세션과 자동 합치지는 않습니다.
- 반복 기록은 PostgreSQL의 `wash_sessions`에서 `device_id`별로 비교합니다. 사용자·기기가 미지정인 과거/익명 기록과 30구간(5분) 미만 세션은 제외합니다(`ANOMALY_MIN_WINDOWS`). `ANOMALY_HISTORY`는 독립 실행 실험용이며 서버의 반복 판단에는 사용하지 않습니다.
- 판정기는 LARCO becken 한 기종의 정상 소리로 만들었습니다. 다른 세탁기·마이크에서는 그 기기로 녹음한 정상 세탁으로 다시 만들어야 합니다(`live.py fit-own --groups 1`).

### CE 세탁 단계 표시 (선택, 기본 꺼짐)

`.env`에 `CE_STAGE_ENABLED=1`을 넣으면 `ce_stage.py`(이건웅 CE 모델, `assets/ce_stage_v1/`)가 연결(세탁) 하나를 처음부터 따라가며 10초 창마다 단계를 추정합니다. 근거와 검증은 [docs/geonwoong-lee/07_stage_segmentation.md](../docs/geonwoong-lee/07_stage_segmentation.md)의 SEG-24·SEG-25입니다.

- **표시 전용입니다.** 이벤트 알림·k-NN 판정·DB 기록에는 쓰지 않으며, 클라이언트가 보내는 `stage` 맥락도 바꾸지 않습니다.
- 켜면 `detection` 메시지에 `stage_model`이 붙습니다: `{"model":"ce_stage_v1","windows":[{"start_s","end_s","label","stage","after_first_spin","action_probabilities","final"}]}`.
  - `label`은 기존 화면과 같은 4종(`inlet`·`wash`·`soak`·`spin`), `stage`는 세부 7종(`inlet`·`heat`·`wash`·`rinse`·`drain`·`spin`·`pause`)입니다. 가열·헹굼 회전·배수는 `label=wash`, 긴 정지는 `soak`입니다.
  - `after_first_spin`은 첫 탈수 이후(헹굼 기간 이후)인지입니다.
  - 창 결과는 **10초 뒤에 확정**됩니다. 확정 전에는 `final:false`로 보내고, 다음 메시지에서 같은 `start_s`를 `final:true`로 다시 보냅니다.
- 세탁 시작부터 들어야 정확합니다. 재연결하면 새 세션이라 앞 맥락이 사라집니다. 50초 파일 하나만으로는 탈수를 거의 못 잡아서(SEG-24 V3) 파일 분석 서버(8034)에는 넣지 않았습니다.
- 정확도(LARCO, 처음 보는 기종, 세탁 전체 입력): 큰 기간 약 84~90%, 10초 창 4종 82.6%, 탈수 F1 0.72. LG 세탁기 정확도는 [확인 필요]입니다.
- 모델 로드나 추론이 실패하면 로그만 남기고 이벤트 검출은 그대로 계속합니다(`stage_model.error = "stage_failed"`, 그 세션은 이후 단계 표시 안 함). `GET /health`의 `stage_model`이 켜짐 여부(`ce_stage_v1` 또는 `null`)를 알려 줍니다.
- 10초 창 하나 처리에 약 0.05초(최대 약 0.3초, CPU)가 걸립니다.

### 사용자·기기와 완료 입력

기존 DB에는 `python -m alembic upgrade head`로 새 마이그레이션을 적용해야 합니다. 과거 기록에는 ID를 추측해 채우지 않고 `null`을 유지합니다.

1. `POST /api/users`에 `{"name":"사용자"}`를 보내 반환된 UUID를 받습니다.
2. `POST /api/devices`에 `{"user_id":"사용자 UUID","name":"세탁기"}`를 보내 기기 UUID를 받습니다.
3. `/ws/audio?device_id=기기UUID`로 연결합니다. 기기 소유자 ID를 세션에 함께 기록합니다. `user_id`도 보내면 소유자와 일치해야 합니다. 연결 도중에는 ID를 바꿀 수 없습니다.
4. 세탁을 마친 입력 장치가 `{"type":"end"}`를 보내면 `session_ended` 응답 후 연결을 닫습니다. `replay.py`도 파일 전송을 마치면 이 메시지를 보냅니다. 재생 예: `python replay.py 녹음.flac --device-id 기기UUID`.
5. `GET /api/sessions?device_id=기기UUID&user_id=사용자UUID`로 해당 기록을 필터링합니다.

ID는 기록 식별용입니다. 현재 API는 로그인 없는 로컬 검증용이고 ntfy 채널도 기존 공용 설정을 사용합니다. 계정 인증·권한·기기별 푸시 수신 경로는 별도 구현 범위입니다.

### 동전 소음 시연

준비된 10초 음원을 실제 모델에 입력합니다. **설정된 휴대폰 채널로 푸시를 전송합니다.**

```powershell
.\.venv\Scripts\python.exe verify_pipeline.py outputs/metal_collision_new.wav --expected-label coin_hits --result outputs/coin_demo_result.json
```

음원이 없다면 `synth_metal.py`로 생성합니다. 실제 녹음을 실시간 전송하려면 `replay.py 녹음파일`을 실행하세요.

`accepted_by_provider`는 푸시 서비스 접수 결과이며 휴대폰 표시·열람 확인은 아닙니다. 같은 세탁 세션에서 같은 이벤트 유형의 알림 내용은 최초 한 번만 생성·DB 기록합니다. 이후 검출 이력과 증거 음원은 모두 보존하며 다른 유형은 별도로 알립니다. 푸시 실패도 새 알림 생성을 허용하지 않습니다. 재연결은 새 세션이므로 억제 상태가 초기화됩니다.

### 검증

```powershell
.\.venv\Scripts\python.exe -m unittest -v test_pipeline test_anomaly test_audio_evidence test_selected_model test_database test_ce_stage
```

`test_anomaly`는 정상 범위 이탈 판정의 알림 규칙·문구·서버 흐름을 시험하고, 판정기 파일이 있으면 실제 판정기도 불러 봅니다. 자동 테스트는 LLM·푸시를 대체하며, DB 테스트는 로컬 DB가 필요합니다. 실제 모델·LLM·푸시 검증은 위 시연 명령으로 실행합니다.

## 푸시 전 셀프 리뷰 · 2026-12-10

- 선택 가중치·인코더·정규화는 원래 학습 산출물과 같은 바이트이며, 묶음 해시를 확인했습니다.
- 원본·로컬 outputs·자격정보가 없는 임시 폴더에서 업로드 서버와 선택 모델을 실행했습니다. 검증은 현재 PC의 설치 환경을 사용했습니다.
- 별도 임시 PostgreSQL에서 전체 회귀 테스트 47개가 통과했고, 기존 DB는 변경하지 않았습니다.
- 서버 재시작 후 실제 15파일의 구간 대표·최종 표결이 이전 결과와 동일했습니다.
- 새 변경에서 주요 비밀키 패턴·50MB 초과 파일·남은 삭제 모듈 import·공백 오류를 확인했습니다. 원본·DB·.env·개인 검토 결과는 Git 제외 상태입니다.
- 모델의 남은 오류와 서비스 실시간 미연동은 위에 명시했습니다. 커밋·push는 사용자 확인 전에는 수행하지 않습니다.

## 6종 시연 음원 · 2026-12-10

`prepare_six_kind_demo.py --data-root <로컬 데이터 루트>`로 기존 4종에 LG 덜덜 진동과 베어링 학습 합성 참고음을 추가합니다. 6종 × 원본 음량/피크 제한 +24dB 사전 증폭 = 50초 합성음 12개이며, 8034 메뉴에서 재생·실제 분석하고 ZIP으로 받을 수 있습니다. 실제 RMS 증폭량은 제한기로 줄어들 수 있습니다.

베어링은 실제 고장 녹음이 아니라 기존 배경을 포함한 학습 합성 참고음입니다. 같은 참고음을 사용한 개발 확인이며 일반화 성능이 아닙니다. 추가 4개 중 진동 원본은 보류, 베어링 원본은 금속 충돌로 오분류, 두 증폭본은 목표 종류로 통과했습니다. 재학습이나 선택 모델 가중치 변경은 없습니다.

## 최종 시연 묶음 · 베어링 제외

`demo_five_kinds_plus24_20261210`의 5종(급수 쉬익·금속 충돌·끽끽 마찰·불균형 충격·덜덜 진동) +24dB 피크 제한 참고음과 50초 배경 합성음만 기본 메뉴에 표시합니다. 이전 음원은 보존합니다. 선택 모델로 5개 모두 목표 종류가 3/5 기준을 통과했습니다.

사용자 요청으로 삼성 금속 합성음의 실제 파일 분석 결과를 기존 로컬 DB에 저장하고 시험 푸시 1건을 보냈습니다. 5개 증거 음원·알림 1건이 저장됐고 공급자 접수를 확인했습니다. 휴대폰 표시 여부는 별도 확인이 필요합니다. 이 시험은 파일 분석→기존 DB 저장 함수·푸시 함수 연결이며 실시간 서버 모델 교체는 아닙니다. 기존 시연 DB는 사용자/기기 ID 및 완료 상태가 없는 옛 스키마라 식별자는 세션으로 기록하고 disconnected로 마감했습니다. 배포 전 스키마 통합은 별도 확인이 필요합니다.
