"""LARCO 기기의 기준을 캐시에서 만든다 (파일 판정·퀴즈 채점용).

machine_reference(기기) → (NormalRange, rpm 기준 단계, 기준 세탁 목록)
  ②-c 기준 = 그 기기의 처음 BASE_WASHES회 세탁(시간순), ②-b 기준 = 정속 구간이 있는 처음 RPM_BASE_WASHES회.
"""
import numpy as np, pandas as pd
from .config import CACHE, AUDIO_META, DENSE_DIR, BASE_WASHES, RPM_BASE_WASHES, PLATEAU_MIN_SHARP, PLATEAU_MIN_DUR, MODEL_REF_WASHES
from .features import load_cached
from .normal_range import NormalRange
from .rpm import centers_from, clean_rpms


def washes(machine):
    am = pd.read_csv(AUDIO_META); am["cycle"] = am.file_name.str.replace(".wav", "", regex=False)
    am["t"] = pd.to_datetime(am.timestamp)
    a = am[(am.machine == machine) & am.cycle.map(lambda c: (DENSE_DIR / f"{c}.npz").exists())]
    return list(a.sort_values("t").cycle)


def machine_reference(machine):
    order = washes(machine)
    base = order[:BASE_WASHES]
    parts = [load_cached(c) for c in base]
    F = np.concatenate([p[0] for p in parts]); st = np.concatenate([p[2] for p in parts])
    cyc = np.concatenate([np.full(len(p[0]), i) for i, p in enumerate(parts)])
    nr = NormalRange(F, st, cyc)
    return nr, rpm_reference(machine, RPM_BASE_WASHES), base


def cached_plateaus():
    """캐시된 정속 구간 (BWM: experiments/step15 소리 전용 구간, KUBO·KUNFT: step18)."""
    pl = pd.concat([pd.read_csv(CACHE / "step15_plateaus.csv"), pd.read_csv(CACHE / "step18_plateaus.csv")])
    return pl[(pl.sharp >= PLATEAU_MIN_SHARP) & (pl.end - pl.start >= PLATEAU_MIN_DUR)]


def rpm_reference(machine, n=MODEL_REF_WASHES):
    """기기의 정속 구간 있는 처음 n회 세탁 → rpm 단계 중심. 같은 모델 정상기로 만들면 '모델 기준 rpm'."""
    pl = cached_plateaus()
    have = [c for c in washes(machine) if c in set(pl.cycle)][:n]
    return centers_from(clean_rpms(pl[pl.cycle.isin(have)].rpm.values))
