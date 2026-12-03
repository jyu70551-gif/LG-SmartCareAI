# 세탁기 기기 결함 소음 판정 (LARCO becken · 정상 범위 이탈 탐지)

같은 세탁기의 정상기 소리와 고장기 소리가 주파수 모양에서 다르고 구분된다는 것을 보이고, 10초 단위 고장 소리 판정기를 만든다.

- **팀 구조에서의 위치:** 소리 수집 → 운전 단계 추정 → **② 정상 범위 이탈 탐지 ("이 단계의 정상음과 다른가?")** → 결과 통합.
  ① 이벤트음 탐지(동전 덜그럭 같은 짧은 소리)는 다른 팀원 파트이다. 이 폴더는 소리 파형 자체가 계속 달라지는 기기 결함만 다룬다.
- **데이터:** LARCO 데이터셋의 becken BWM5381IX 정상기(`becken_`)와 고장기(`becken-flt_`) 녹음만 쓴다. 실내 16℃ 녹음(cotton, eco 코스) 정상 30회, 고장 35회. 다른 기기 데이터는 쓰지 않는다.

## 판정기 (`src/detector.py`)

```
정상 운전 녹음
 → 세탁 단계별 구간 분리 (급수 / 가열 / 세탁 / 헹굼 / 배수 / 탈수, 센서 라벨)
 → 10초 창마다 특징: 로그-멜 128밴드(10초 중앙값) + 주파수 대역 에너지 6개
 → 단계별 정상 특징 저장
 → 새 10초 창과 같은 단계 정상 특징 사이의 k-NN 평균 거리 (k=5)
 → 단계별 기준 초과 여부 + 지속 여부
```

**판정 기준 (팀 결정):** 거리가 그 단계 정상 거리의 **99.5% 지점을 넘는 창이 2개(20초) 연속**이면 경보.

| 채택 기준 결과 (세탁 회차 단위 교차검증) | 증명 1: 녹음 설정 동일 (정상 30 vs 고장 10) | 증명 2: 고장 전체, 배수 기준 보정 (정상 30 vs 고장 35) |
| --- | --- | --- |
| 고장 회차 중 경보 난 회차 | 100% | 100% |
| 고장: 첫 경보까지 (중앙값) | 2.8분 | 2.5분 |
| 정상: 시간당 오경보 | 0.17회 | 0.17회 |
| 정상: 오경보 1번 이상 난 회차 | 15.6% | 18.9% |

10초 창 하나만 볼 때의 AUC는 0.89이고, 탈수 단계가 가장 높다(0.99 / 0.91). 고장 신호는 주로 탈수 단계 200~2000Hz 소리가 커지는 것이다.

**녹음 설정 주의:** 2023-10-09부터 녹음 설정이 바뀌어 고장 녹음 35회 중 25회는 정상 녹음과 녹음 조건이 다르다. 그래서 두 방식으로 보였다.
- **증명 1:** 녹음 설정이 같은 회차만 쓴다.
- **증명 2:** 회차마다 배수(펌프) 소리 스펙트럼을 빼서 녹음 설정 차이를 보정한다. 이 경우 배수 단계는 판정에서 빠진다.

## 실행 순서

`src/` 폴더에서 실행한다. Python 3.12, numpy, pandas, scikit-learn, librosa, soundfile, matplotlib가 필요하다.

| 순서 | 명령 | 하는 일 |
| --- | --- | --- |
| 1 | `python build_index.py` | becken 163회 목록과 라벨 정리 → `outputs/index/becken_cycles.csv` |
| 2 | `python extract_features.py` | 1초 단위 로그-멜, 세탁 단계 라벨 → `outputs/features/` (6개 프로세스로 약 11분) |
| 3 | `python detector.py 동일설정 raw` / `python detector.py 주평가 drain` | 판정기 평가, 기준값 × 지속 규칙 후보별 성능표 → `outputs/results/detector_*/` |
| 4 | `python train_models.py 동일설정 raw` / `python train_models.py 주평가 drain` | 회차 단위 이상 탐지(정상만 학습)와 분류(정상+고장) 비교 |
| 5 | `python confound_check.py`, `python compare_norms.py` | 녹음 설정 대조 시험, 보정 방법 비교 |
| 6 | `python make_figures.py`, `python make_evidence.py`, `python detector_figures.py` | 그림 → `outputs/figures/` |
| 7 | `python unsupervised_test.py [3\|6]` | 비지도 시험: 정상 80%로 정상 분포(거리·확률)를 만들고 남은 정상 20%와 고장이 얼마나 벗어나는지 비교, 히스토그램 → `outputs/results/unsupervised/`, `outputs/figures/unsupervised/` |
| 8 | `python test_cases.py` | 시험 케이스: 정상 변화(크기·생활 소음·온도·단계 어긋남), 실제 고장, 고장 소리를 섞어 만든 케이스(베어링·순음·충격음·배수 펌프·속도 저하·끊김·짧은 딸깍)에서 경보가 나는지 → `outputs/results/test_cases/`, `outputs/figures/test_cases/` (약 5분) |
| 9 | `python noise_gate.py prepare` → `python noise_gate.py train` | 생활 소음 판별기(딥러닝 CRNN) 학습·평가. `data/noise/`에 ESC-50과 Mini LibriSpeech dev-clean-2 필요 → `outputs/model/noise_crnn.pt`, `outputs/results/noise_gate/` (약 10분) |
| 10 | `python pipeline_test.py` | 파이프라인 시험: 1) k-NN → 2) 생활 소음 판별 → 3) 카운트 → 4) 반복 알림을 진짜 생활 소음(판별기가 처음 듣는 클립)·센서 크기 변화·고장 흉내·실제 고장에 적용 → `outputs/results/pipeline_test/`, `outputs/figures/pipeline_test/` |
| (부수) | `python tone_extract.py` → `python tone_figures.py` | 고장기 861Hz 봉우리 분석 (출처 미확인, 판정에는 쓰지 않음) |

## 실시간 판정기 (아두이노 + 노트북)

증명 1(raw) 방식 판정기를 실제로 쓰는 코드. 결과 통합 형식과 근거는 [통합_안내.md](통합_안내.md).

| 파일 | 내용 |
| --- | --- |
| `arduino/piezo_stream/piezo_stream.ino` | 피에조 A0를 11,025Hz 10비트로 읽어 USB 시리얼(1,000,000 baud)로 보냄. D2 버튼 = 세탁 시작/끝 |
| `src/realtime.py` | 판정기 학습·저장, 10초 판정(`Judge`, `LiveJudge`), 861Hz 보조 신호, 세탁 요약(`summarize_wash`) |
| `src/live.py` | 실행 도구 (아래) |
| `src/realtime_check.py` | 3단계 묶음, 861Hz, 10비트 모의 시험 → `outputs/results/realtime_check/summary.txt` |
| `src/pipeline.py` | 판정 파이프라인: 1) k-NN 이상 (+ (가) 크기 변화 검사) → 2) 생활 소음 판별 → 3) 소음 아니면 카운트 (2번 연속 = 세탁 경보) → 4) 최근 세탁 3번 중 2번 같은 단계 경보 = '고장 의심 (반복)' |
| `src/noise_gate.py` | 2) 생활 소음 판별기 (CRNN, 10초 프레임 멜 입력) |

`pip install pyserial` 후 `src/`에서:

```
python live.py fit-larco [--groups 3|1]      # LARCO 정상 30회로 판정기 만들기 → outputs/model/ (서버용은 --groups 1)
python live.py sim <cycle_id> [--groups 3]   # 아두이노 없이 녹음을 흘려 넣어 시험
python live.py ports                         # 아두이노 포트 찾기
python live.py record --port COM3            # 우리 장치로 정상 세탁 녹음 (5회 이상) → recordings/normal/
python live.py fit-own --rec ../recordings/normal [--groups 3]
python live.py live --port COM3 --model ../outputs/model/detector_own.pkl
```

`sim`과 `live`는 파이프라인 4단계를 모두 거친다. 세탁 기록은 `--history` 파일에 쌓여 반복 알림에 쓰인다(`sim` 기본 `outputs/live/history_sim.json`). 소음 판별기를 끄려면 `--no-gate`.

`--groups 1`은 단계를 구분하지 않는 판정기다(운전 중 모든 단계의 정상 조각을 한 모음에). 단계 정보가 없거나 믿기 어려운 곳에 쓴다. 정상 30회 교차검증(크기 검사 포함, 2번 연속 경보)에서 오탐 1.1%(3단계 3.3%), 고장 A 경보 100%, 첫 경보 1.0분(3단계 1.7분)이었다. 학습에 안 쓴 25℃ 정상은 오탐 0%(3단계 8.7%), 고장 B·25℃·32℃는 모두 100%였다. 이때 반복 알림의 '같은 단계'는 단계 하나('전체')로 본다.

정상에서 가장 조용한 10초 조각(하위 0.1%)보다 6dB 더 조용한 조각은 '무음'으로 두고 판정하지 않는다(마이크 끊김·빈 녹음은 정상과 멀어 이상으로 나오기 때문). 모두 무음이면 세탁 결과는 '판정 없음 (소리 없음)'.

팀 실시간 서버(`../smartcare_server/`)는 `anomaly.py`로 이 파이프라인을 `--groups 1` 판정기로 불러 쓴다. 서버의 소리 단계 CNN은 becken 녹음에서 센서 단계와 54%만 맞아 단계 정보를 쓰지 않는다.

실행 중 키보드로 단계를 알려 준다: 1 급수, 2 가열, 3 세탁, 4 헹굼, 5 배수, 6 탈수, 0 정지, q 끝내기. 팀 단계 추정이 붙으면 그 값을 넣는다. **실제 세탁기 시험에는 `fit-own` 판정기를 쓴다.** LARCO 판정기는 녹음 장비가 달라서 연결 확인용이다.

## 데이터 받기

`data/`는 용량(약 24GB) 때문에 올리지 않았다. LARCO 데이터셋을 받아 아래처럼 둔다.

```
data/audio/aggregated_data_audio.csv
data/audio/audio/washing_machine/becken_BWM5381IX/...       (FLAC)
data/audio/audio/washing_machine/becken-flt_BWM5381IX/...
data/general/laboratory/washing_machine/<기기>/<코스>/<회차>.csv   (1초 단위 센서)
```

`outputs/features/`, `outputs/tone/`(중간 특징)과 `window_scores.csv`(10초 창별 거리)도 용량 때문에 올리지 않았다. 위 순서대로 실행하면 다시 생긴다.

## 폴더

| 위치 | 내용 |
| --- | --- |
| `src/` | 전체 코드. 경로와 단계 정의는 `common.py`, 10초 조각과 녹음 설정 보정은 `dataset.py` |
| `outputs/index/` | 회차 목록 (경로는 이 폴더 기준 상대경로) |
| `outputs/results/` | 결과표: `detector_*/rule_table.csv`(판정 기준 후보별 성능), `rule_cycles.csv`(회차별 경보), `동일설정_raw/`, `주평가_drain/`(회차 단위 모델), `compare_norms.csv`, `confound_check.csv`, `unsupervised/`(비지도 시험 요약·회차별 점수) |
| `outputs/figures/` | 그림: `detector/`(판정기), `evidence/`(녹음 설정 근거, 같은 조건 짝 비교), `waveforms/`(같은 조건 정상/고장 파형), `tone/`(861Hz), `unsupervised/`(비지도 시험 히스토그램), 단계별 AUC와 평균 스펙트럼 |
