"""공통 경로/설정."""
import _paths  # noqa: F401  experiments 하위 폴더를 import 경로에 추가
from pathlib import Path
import glob, os

ROOT = Path(__file__).resolve().parents[2]   # experiments/common/ → 프로젝트 루트
DATA = ROOT / "data"
AUDIO_DIR = DATA / "audio" / "audio"
SENSOR_DIR = DATA / "general" / "laboratory" / "washing_machine"
AUDIO_META = DATA / "audio" / "aggregated_data_audio.csv"
class _OutDir:
    """outputs/ 를 용도별로 나눈 뒤에도 실험 코드의 OUT / "파일" 이 그대로 동작하게 한다.
    읽을 때: cache → models → results → experiments → figures 순으로 있는 곳을 찾는다.
    새로 쓸 때(어디에도 없으면): outputs/experiments/ 에 둔다."""
    SUBS = ["cache", "models", "results", "experiments", "figures"]

    def __init__(self, base):
        self.base = base

    def __truediv__(self, name):
        for s in self.SUBS:
            p = self.base / s / name
            if p.exists():
                return p
        return self.base / "experiments" / name

    def __fspath__(self):
        return str(self.base)

    def __str__(self):
        return str(self.base)


OUT = _OutDir(ROOT / "outputs")
SR = 11025

# 1초 프레임용 대역 (Hz): 로그 간격 24개
import numpy as np
BAND_EDGES = np.r_[0, np.geomspace(40, SR / 2, 24)]


def cycle_files():
    """{cycle_id: (flac_path, sensor_csv_path)}"""
    flac = {Path(p).stem: p for p in glob.glob(str(AUDIO_DIR / "**" / "*.flac"), recursive=True)}
    sens = {Path(p).stem: p for p in glob.glob(str(SENSOR_DIR / "**" / "*.csv"), recursive=True)}
    return {k: (flac[k], sens[k]) for k in sorted(flac) if k in sens}
