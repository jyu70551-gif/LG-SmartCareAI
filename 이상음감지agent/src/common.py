"""공통 설정: 경로, 라벨 이름, 세탁 단계 정의.

사용 데이터: LARCO data/audio 의 becken BWM5381IX 정상기(becken_) / 고장기(becken-flt_) 만.
세탁 단계 라벨은 같은 회차의 data/general 센서 CSV(1초 단위)에서 가져온다.
모델 입력은 오디오 특징만 사용한다.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUDIO_ROOT = ROOT / "data" / "audio"
AUDIO_CSV = AUDIO_ROOT / "aggregated_data_audio.csv"
GENERAL_ROOT = ROOT / "data" / "general" / "laboratory" / "washing_machine"

OUT = ROOT / "outputs"
INDEX_CSV = OUT / "index" / "becken_cycles.csv"
FEAT_DIR = OUT / "features"
RESULT_DIR = OUT / "results"


def abs_path(rel):
    """인덱스 CSV의 경로(프로젝트 폴더 기준 상대경로) -> 이 PC의 절대경로."""
    return str(ROOT / rel)

MACHINES = {"becken_BWM5381IX": "정상", "becken-flt_BWM5381IX": "고장"}

# 원본 영문 열 -> 알기 쉬운 이름
RENAME = {
    "program_name": "세탁코스",
    "program_heat": "온도",          # 세탁 물 온도 설정 (0 = 냉수)
    "target_load": "세탁무게",        # 넣은 빨래 무게(kg, 계획값)
    "actual_weight": "실제세탁무게",  # 실측 마른 빨래 무게(kg)
    "ambient_temp": "실내온도",       # 실험실 실내 온도(℃): 16 / 25 / 32
}

COURSE_KO = {
    "cotton": "면", "eco": "에코 40-60", "wool": "울", "delicate": "섬세",
    "synthetic": "합성섬유", "sport": "스포츠", "mix": "혼합", "fast-15": "쾌속 15분",
    "fast-45": "쾌속 45분", "jeans": "청바지", "20-deg": "20도", "15-min": "15분",
    "intensive": "강력", "sterilization": "살균",
}

# 세탁 단계 (1초 단위). 센서 라벨 우선순위: 가열 > 탈수 > 급수 > 배수 > 회전/정지
PHASES = ["급수", "가열", "세탁", "헹굼", "배수", "탈수", "정지"]
PHASE_ID = {p: i for i, p in enumerate(PHASES)}
IDLE_POWER_W = 15.0   # 라벨이 모두 0이고 소비전력이 이보다 작으면 '정지'

SR = 11025
N_FFT = 2048
HOP = 512
N_MELS = 128
