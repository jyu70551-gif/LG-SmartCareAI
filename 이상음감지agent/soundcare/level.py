"""②-c 보조 규칙: '평소보다 큰 소리' — 이번 세탁의 한 단계가 통째로 평소보다 큰가 (MFCC 판정은 절대 음량을 보지 않으므로 따로 본다).

단계 음량 = 그 단계 3초 창 RMS(dB)의 중앙값 (창이 LEVEL_MIN_WIN개 이상인 단계만).
LEVEL_REF
  "fill" : 같은 세탁의 급수 음량 중앙값을 빼 상대 음량으로 → 센서 감도·증폭이 바뀌어도 상쇄. 급수는 기준이라 판정하지 않음.
  "abs"  : 단계 음량 그대로 (자기 기준선이 기기마다의 평소 크기를 흡수).
임계값 = 기준 세탁(②-c 누적 기준과 같은 세탁)들의 그 단계 음량 최댓값 + LEVEL_MARGIN dB.
  창 하나하나를 보면 빨래 양·탈수 단계 따라 음량이 크게 출렁여 오탐이 28~37%였다(tools/evaluate_loudness.py 기록).
사건 = [(단계 이름, 임계값 넘은 dB)]. 작아지는 쪽은 보지 않는다.
"""
import numpy as np
from . import config as cfg
from .config import CACHE, STAGES

LEVEL_DIR = CACHE / "level"


def window_level(y, start, sr=cfg.SR):
    """y 안의 3초 창(시작초 start) RMS dB."""
    return np.array([10 * np.log10(np.mean(y[int(s) * sr:(int(s) + cfg.WIN_S) * sr].astype(np.float64) ** 2) + 1e-12) for s in start])


def load_level(cycle):
    """세탁 캐시에 음량이 같이 들어 있으면(소리만 경로 캐시) 그것을, 아니면 outputs/cache/level을 읽는다."""
    z = np.load(cfg.DENSE_DIR / f"{cycle}.npz")
    if "level" in z.files:
        return z["level"].astype(np.float64)
    return np.load(LEVEL_DIR / f"{cycle}.npz")["level"].astype(np.float64)


def stage_levels(L, stage):
    """{단계 번호: 단계 음량 dB}. 급수 기준인데 급수 창이 3개 미만이면 None(이 세탁은 음량 판정 안 함)."""
    ref = 0.0
    if cfg.LEVEL_REF == "fill":
        k = stage == 0
        if k.sum() < 3:
            return None
        ref = np.median(L[k])
    judge = [1, 2] if cfg.LEVEL_REF == "fill" else [0, 1, 2]
    return {s: float(np.median(L[stage == s]) - ref) for s in judge if (stage == s).sum() >= cfg.LEVEL_MIN_WIN}


class LevelRange:
    def __init__(self, base):
        """base: 기준 세탁들의 stage_levels() 결과 목록 (None 제외)."""
        self.th = {}
        for s in range(3):
            v = [b[s] for b in base if s in b]
            if len(v) >= 3:
                self.th[s] = max(v) + cfg.LEVEL_MARGIN

    def events(self, lv):
        return [(STAGES[s], round(v - self.th[s], 1)) for s, v in lv.items() if s in self.th and v > self.th[s]]
