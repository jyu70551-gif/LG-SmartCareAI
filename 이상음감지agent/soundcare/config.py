"""모든 경로와 설정값. 값의 근거 실험은 오른쪽 주석(experiments/stepXX)에 있다."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"
CACHE = OUT / "cache"                     # 중간 데이터(세탁 전체 특징, 구간표, 정속 구간)
MODELS = OUT / "models"                   # 학습된 모델
RESULTS = OUT / "results"                 # 평가 결과 (tools/)
AUDIO_DIR = DATA / "audio" / "audio"
SENSOR_DIR = DATA / "general" / "laboratory" / "washing_machine"
AUDIO_META = DATA / "audio" / "aggregated_data_audio.csv"
DENSE_DIR = CACHE / os.environ.get("SOUNDCARE_DENSE", "dense")   # 세탁 전체 3초 창 특징 캐시 (experiments/step23a, tools/build_feature_cache.py)
STAGE_MODEL = MODELS / "stage_cnn.pt"        # 3초 MFCC 단계 CNN (experiments/step06, 4기종 전체 학습)

SR = 11025                                # LARCO 녹음 표본율
STAGES = ["급수", "세탁", "배수"]          # ① 단계 (배수 = 배수 + 탈수)

# 3초 창 MFCC
WIN_S = 3
N_MFCC, NFFT, HOP = 40, 1024, 256
_t = os.environ.get("SOUNDCARE_TOPDB", "80")
FEAT_TOP_DB = None if _t == "none" else float(_t)   # ②-c 특징: 멜 dB 하한. 80 = 세탁 전체 최댓값 - 80 dB(기기에서 실시간 불가), None = 고정 하한 -100 dB

# ②-c 지속 이상음 (자기 기준선)
BASE_WASHES = 7        # 처음 기준 세탁 수 / 누적 기준에 더하는 최근 세탁 수 (10→7: 판정 86→90%, 오탐 동일; 5는 오탐 알림 발생, tools/baseline_period.py)
RECENT_WASHES = 7      # 누적 기준에 더하는 '사건 없던 최근 세탁' 수
CLEAN_LAG = 0          # 사건 없던 세탁을 몇 회 지난 뒤 기준에 넣나 (고장이 기준에 스며드는 것 방지, tools/onset_variants.py)
CLEAN_MAX_RUN = 0      # >0이면 이 창 수 이상 이어진 범위 밖이 있는 세탁은 기준에 넣지 않음. 3(9초)은 정상기 오탐 3→8%·잘못된 알림 2회라 보류, 2차 비교 중 (tools/onset_variants.py)
CLEAN_FREEZE = False   # True면 의심 기간(최근 5회 중 사건 1회 이상)의 세탁은 기준에 넣지 않음
REFIT_EVERY = 5        # 누적 기준을 다시 맞추는 간격(판정 세탁 수)                  (step27)
PCT = 99.5             # 임계값: 기준 세탁 하나씩 빼기 점수의 백분위                (step21)
ALPHA = 1.0            # 임계값 배율. 낮추면 탐지·오탐이 함께 올라 균형점 없음      (step25)
M_EVENT = 5            # 범위 밖 창이 5개(15초) 이상 이어지면 사건 = '길게 지속'    (팀 결정, step29)
GAP_WINDOWS = 1        # 연속으로 볼 때 허용하는 범위 안 창 수
COURSE_AWARE = True    # ThinQ 세탁 코스를 씀: 처음 쓰는 코스의 첫 세탁은 알림 없음(판정·기준 갱신은 평소대로). 정상 사건 3.4→1.1%, 잘못된 알림 0 (tools/course_baseline_test.py, 2026-12-02)
COURSE_MIN = 0         # >0이면 기준 세탁이 이만큼 쌓인 코스는 코스별 기준 모델 사용. 코스마다 3~7회뿐이라 기준이 좁아져 오탐 29%라 끔(0)
COURSE_LEARN = 1       # 처음 쓰는 코스의 처음 몇 회를 '새 코스'(알림 없음)로 둘지
COURSE_KEEP = 7        # 코스마다 보관하는 최근 세탁 수
ADAPT_WASHES = 3       # 사용자가 '세제 바꿈/세탁기 옮김/새 코스'를 알리면 다음 3회는 알림 없이 기준에 넣어 새 상태를 배움 (2026-12-02)
RECOLLECT_LAST = 10    # 안전장치: 최근 판정 10회 중                                (step30)
RECOLLECT_RATE = 0.5   #           사건 비율이 이 값을 넘으면 고장 판단 대신 기준 재수집

# ②-c 보조: 평소보다 큰 소리 (soundcare/level.py, tools/evaluate_loudness.py)
LEVEL_ON = True        # 단계 음량도 판정 (정상 오탐 +3.5%p, 알림 0; tools/evaluate_loudness.py)
LEVEL_REF = "fill"     # "fill" = 같은 세탁 급수 음량 기준 상대 음량 / "abs" = 단계 음량 그대로
LEVEL_MARGIN = 1.0     # 임계값 = 기준 세탁의 그 단계 음량 최댓값 + 이 값(dB)
LEVEL_MIN_WIN = 10     # 단계 창이 이보다 적으면 그 단계는 음량 판정 안 함

# ②-b 탈수 rpm (자기 기준선)
MAINS_HZ = 50           # 전원 주파수. LARCO(유럽) 50 Hz, 국내 60 Hz. 시계 보정 험 = 2×, 걸러낼 험 대역 = 0.5× 배수
RPM_BASE_WASHES = 5    # 정속 구간이 있는 처음 세탁 수                              (step20)
RPM_CLUSTER_TOL = 0.006
RPM_LEARN_N = 3        # 기준에 없던 rpm 단계는 서로 다른 세탁 3회 관찰 후 추가
RPM_MAX = 1600         # 넘으면 배음 착시
RPM_SLOW = 0.995       # 세탁 점수(정속 구간 비율 중앙값)가 이보다 작으면 '탈수 느림'
PLATEAU_MIN_SHARP, PLATEAU_MIN_DUR = 10, 20   # 정속 구간 신뢰 조건 (선명도 6~10은 불안정) (step11, step13)
MODEL_REF_WASHES = 10  # 모델 기준 rpm = 같은 모델 정상기의 정속 구간 있는 처음 10회 (실서비스는 제조사 설계값)

# ⑤ 반복 집계
N_REPEAT = 3           # 같은 종류 사건이 있었던 세탁 수                           (step17, step31)
CAUTION_N = 2          # 단계 안내: 최근 5회 중 2회면 '주의'(지켜보는 중), 3회면 '고장 의심' (2026-12-02 결정)
REPEAT_LAST = 5        # 최근 세탁 5회 안에서 센다. 날짜(14·7·5일)로 세면 주 2회 세탁하는 집은 7일·5일 규칙이 작동하지 않음 (tools/repeat_window.py, 2026-12-02 결정)
