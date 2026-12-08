# 2026-12-08 이벤트음 CRNN 재학습 (정상 세탁 전체를 음성 예시로)

sohyungpark2의 실험 모델이다. **서비스 CRNN(`assets/best.pt`)에는 적용하지 않았다**(팀원마다 개발한 모델이 따로 있어 팀 기본 모델로 두지 않음). 구조·정규화(`norm.npz`)·후처리(`postproc.json`)는 서비스 CRNN과 같아, 아래 두 파일을 `assets/best.pt`·`assets/alert_policy.json`에 덮어쓰면 서버에서 쓸 수 있다.

| 파일 | 내용 |
| --- | --- |
| `crnn_wash_negatives_epoch4.pt` | 미세조정 가중치 (출발점: 서비스 CRNN v3 FA, SHA-256 `c1281b84287a5282…`) |
| `alert_policy_wash_negatives.json` | 이 가중치에 맞춘 세탁 단위 알림 규칙 (`evaluate_wash_alerts.py fit --protocol holdout --write-policy`) |
| `history.json` | 에포크별 검증 결과 (합성 val 검출률, 검증 정상 세탁 5회의 창 오탐) |
| `selected.json` | 에포크 선택 규칙과 결과 (`epoch4`) |
| `evaluation.json` | 테스트 정상 세탁 10회·합성 test에서 이전/새 모델 비교 |
| `normal_full_scan/` | 서비스 CRNN(재학습 전)으로 정상 세탁 43회 전체를 돌린 결과표 (`normal_scan/scan.py`: summary.json, 검출 detections.csv, 창별 windows.csv). 청취용 음원은 제공 녹음에서 잘라낸 것이라 Git 제외 |
| `wash_alert_eval/` | `evaluate_wash_alerts.py fit` 보고서 (서비스 CRNN 교차검증 설정별, 재학습 CRNN holdout). 확률 캐시(약 150MB)는 Git 제외 |

미세조정 가중치 SHA-256: `f765b9fffff377a8e9a7be6638a73af5d717bc9ed5eed31491eb9c93526393dd`. 재현: `python train_wash_negatives.py features && python train_wash_negatives.py train && python train_wash_negatives.py evaluate` (가중치는 `outputs/wash_negative_finetune/run1/`에 생성) (데이터는 Git 제외 `data/`, CPU 6스레드 에포크당 약 5.6분).

## 학습

- 출발점: 서비스 가중치(CRNN v3 FA). AdamW lr 3e-4, 8에포크, 배치 32, 코사인 감쇠
- 양성: 합성 데이터셋 v3 train 6,300클립(정답 구간)
- 음성: CRNN 학습 분할(dataset_v4) 'train' 녹음 28개의 정상 세탁 전체 10초 창 9,073개. 에포크마다 6,300개를 뽑고, 이전 모델이 이상 유형을 출력한 407개 창은 4배 가중. 정상 세탁에서는 이상 6유형만 0으로 학습하고 문·기어 3유형은 손실에서 제외(실제 세탁에 라벨 없는 문·기어 소리가 있음)
- 증강: 볼륨 ±6dB, FilterAugment(±6dB, 3~6대역), 원형 시간 이동
- 선택: 합성 val 평균 검출률이 이전 모델보다 0.01, 최저 유형이 0.03 이상 떨어지지 않는 에포크 중 검증 정상 세탁 5회의 창 오탐 최소 → `epoch4`

## 결과 (두 모델 모두 학습·선택에 쓰지 않은 테스트 정상 세탁 10회, 합성 test)

| 지표 | 이전 | 새 모델 |
| --- | --- | --- |
| 정상 10초 창 중 이상 유형 출력 (0 / -6 / +6dB) | 6.9% / 4.4% / 11.1% | 0.65% / 0.22% / 0.87% |
| 합성 test 조각 검출률 (0dB) 급수·쏠림·덜덜·동전·끽끽·베어링 | .993 .976 1.0 .987 .961 1.0 | 1.0 .960 1.0 .993 .972 1.0 |
| 첫 검출 즉시 알림 시 알림 난 세탁 (0dB) | 10/10 | 8/10 |
| 검증 세탁으로 맞춘 세탁 단위 규칙 (0 / -6 / +6dB) | 2 / 1 / 2 | 1 / 1 / 1 |

새 모델의 규칙 임계값은 0.5~0.8로 이전 모델(0.97~0.999)보다 덜 극단적이다. 남은 1회는 `180316towel quilt2.4KG.mp3`(A 기종) 약 34분 지점이다.

## 한계

- 테스트 정상 세탁 10회는 작은 표본이다(1/10의 95% 구간 약 0.3~45%).
- 음성 예시에 B·C 기종 녹음 일부가 들어 있어 기종을 통째로 뺀 평가는 아니다.
- 검출률은 합성 이벤트 기준이다. 실제 마찰음 등을 '정상'으로 학습했으므로 비슷한 실제 고장음을 놓칠 수 있는지는 실제 고장 녹음으로 확인해야 한다.
- 정상 세탁 녹음은 제공 정보상 정상이며 모든 소리를 사람이 검수하지 않았다.
