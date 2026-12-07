# 소리 기반 동작 단계 모델

현재 서버에서는 동작 단계 CNN을 실행하지 않습니다. 이 문서는 보존된 오프라인 학습·과거 통합 검증 기록입니다. 실시간 동작은 [README](../README.md)를 따릅니다.

[README](../README.md) · [고정 모델 기록](model_records/2026-11-27/README.md)

아래 명령은 프로젝트 루트에서 실행합니다.

`prepare_stage_data.py`는 제공된 `10초_라벨링_결과.zip`의 신뢰도 높은 15개 원본 녹음에서 급수·세탁·불림·탈수 5,662개 클립을 읽습니다. 전환 구간과 종료·무음은 네 단계 학습에서 제외합니다. ZIP 내부 코드를 실행하지 않습니다. 기본 ZIP 위치는 사용자 제공 경로이며 `--archive`로 지정할 수 있습니다.

클립을 무작위로 섞어 분할하지 않습니다. 원본 녹음 기준 학습 10개(3,924클립), 검증 2개(682클립), 평가 3개(1,056클립)로 고정하고 원본과 PCM 해시가 집합 간 겹치지 않는지 검사합니다. 실제 분할 목록과 해시는 `data/stage_cnn/manifest.json`에 저장합니다. 서로 다른 녹음 사이의 기종·환경 독립성까지 보장하는 분할은 아닙니다.

- 입력: 16kHz mono 10초. FFT 1,024, hop 320, mel 64, 20–8,000Hz, log 후 인접 두 프레임 평균 → 64×250. 각 클립 평균·표준편차로 정규화합니다.
- 기준 CNN: 원본 비교 코드의 4개 convolution/pooling 블록과 전역 평균 분류 구조를 참고해 같은 분할·최대 학습 횟수로 다시 학습합니다. 원본 실험의 정확한 재현은 아닙니다.
- 개선 CNN: 네 주파수 구역과 시간 변화량(mean/std pooling)을 보존한 분류기, SpecAugment·주파수 기울기·작은 잡음·mixup, 클래스 가중치와 label smoothing을 사용합니다.
- 검증 macro F1로 체크포인트와 배포 구조를 먼저 선택한 뒤 평가 집합 점수를 계산합니다. 검증 데이터로 temperature와 거절 기준을 정하며, 낮은 점수는 `unknown`으로 반환합니다. 검증의 98% 목표는 운영 정확도 보장이 아닙니다.
- 네 단계 이외의 종료·전환·미지 기종을 별도 클래스로 학습하지 않았습니다. 디지털 무음은 미확인으로 처리하지만 점수 임계값만으로 모든 미지 소리를 거를 수 없습니다.

```powershell
.\.venv\Scripts\python.exe prepare_stage_data.py
.\.venv\Scripts\python.exe train_stage_cnn.py --epochs 24 --batch 48 --threads 4
.\.venv\Scripts\python.exe -m unittest -v test_stage_detector test_pipeline test_audio_evidence test_database
.\.venv\Scripts\python.exe verify_stage_model.py
```

두 모델의 epoch 이력·평가·혼동행렬·단계별 precision/recall/F1·원본별 성능·거절 후 정확도와 처리 비율은 `outputs/stage_training/`에 생성됩니다. 배포 가중치는 `assets/stage_cnn/best.pt`, 설정과 버전·해시는 `assets/stage_cnn/config.json`입니다. 배포 가중치(`assets/stage_cnn/`)는 Git에 포함되고, 학습 캐시(`data/stage_cnn/`)와 평가 산출물은 Git 제외 대상이므로 다른 PC에서 재학습하려면 따로 복사해야 합니다. PyTorch 버전과 CPU 환경에 따라 재학습 수치는 달라질 수 있습니다.

2026-11-27 로컬 CPU 학습 결과(동일한 평가 클립 1,056개):

| 모델 | 검증 정확도 | 검증 macro F1 | 평가 정확도 | 평가 macro F1 |
|---|---:|---:|---:|---:|
| 기준 CNN (9 epoch 체크포인트) | 98.24% | 97.89% | 97.54% | 97.06% |
| 개선 CNN (11 epoch 체크포인트) | 98.24% | 97.82% | 98.11% | 97.79% |

개선형은 평가 오류가 26개에서 20개로 줄었고 탈수 recall은 91.33%에서 95.38%로 높아졌습니다. 평가 결과를 보고 모델을 고르지 않는 규칙에 따라 기본 배포는 검증 macro F1이 근소하게 높은 기준형입니다. 두 후보 모두 `assets/stage_cnn/baseline/`, `assets/stage_cnn/improved/`에 설정과 가중치를 보관합니다. 개선형을 별도로 실험하려면 서버 실행 전에 `$env:STAGE_MODEL_DIR='assets/stage_cnn/improved'`를 설정하세요. 해당 평가 결과로 개선형을 선택했다면 같은 평가 집합을 새로운 독립 평가로 다시 주장하지 않아야 합니다.

기본 모델은 검증에서 정한 0.5 점수 기준으로 평가 입력의 98.96%를 분류했고 그 안의 일치율은 97.89%였습니다. 나머지는 미확인입니다. 모델 점수는 정답 여부를 확정하는 값이 아닙니다. 가중치를 다시 학습하지 않고 설정 파일을 재생성하려면 `train_stage_cnn.py --export-only`를 실행합니다.

서버는 매 10초마다 SED와 별도로 단계를 추정하고 `audio_windows`의 기존 단계 칼럼에 저장합니다. `detection.stage` 응답에도 같은 값을 포함합니다. 고객·기기·검증 자료에서 명시적으로 제공한 단계는 유지합니다. 단계 모델 오류가 발생하면 미확인으로 남기고 소음 감지를 계속합니다. `/health`의 `stage_model`로 로드된 버전을 확인할 수 있습니다. 새로운 가중치를 적용하려면 서버를 재시작하세요.

`verify_stage_model.py`는 평가용 녹음의 단계별 한 클립을 실제 단계 CNN → WebSocket → PostgreSQL로 입력해 결과의 일치를 확인하고 `outputs/stage_training/db_replay.json`에 남깁니다. 이 검증에서는 SED를 대체하여 단계 저장만 확인하고 LLM·푸시는 호출하지 않습니다. DB 이력에는 검증 표시가 남습니다.

데이터의 단계 라벨에는 자동 생성된 라벨이 포함됩니다. 보고되는 정확도는 이 라벨과의 일치율이며 실제 세탁기에서 사람이 확인한 정확도가 아닙니다. 실사용 정확도를 확인하려면 새로운 세탁기의 전체 사이클을 녹음하고 실제 단계·전환 구간을 사람이 표기한 독립 데이터로 검증해야 합니다. 소음 이벤트 이름으로 동작 단계를 정답 처리하지 않습니다.

