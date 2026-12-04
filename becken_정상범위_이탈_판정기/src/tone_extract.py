"""860Hz 근처 단일 톤 검출용: 1초 창, 1Hz 해상도 스펙트럼.

회차별 출력 outputs/tone/<cycle_id>.npz
  spec      (T, 251) float16  750~1000Hz 1Hz 간격 파워(dB)
  ref       (T,)     float32  600~1200Hz 중앙 파워(dB) = 주변 바닥
  phase     (T,)     int8     세탁 단계 (features 와 동일)
  water, power (T,) float32   센서 급수 유량(mL/s), 소비전력(W)
"""
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
import soundfile as sf

from common import FEAT_DIR, OUT, SR, abs_path
from dataset import load_index

TONE_DIR = OUT / "tone"
F = np.fft.rfftfreq(SR, 1 / SR)          # 1Hz 간격
BAND = (F >= 750) & (F <= 1000)
REF = (F >= 600) & (F <= 1200)
WIN = np.hanning(SR).astype(np.float32)
CHUNK = 600


def process(row):
    cid, audio_path, sensor_path = row
    out = TONE_DIR / f"{cid}.npz"
    if out.exists():
        return cid
    n_sec = int(sf.info(audio_path).frames // SR)
    spec = np.zeros((n_sec, BAND.sum()), np.float16)
    ref = np.zeros(n_sec, np.float32)
    with sf.SoundFile(audio_path) as f:
        for s0 in range(0, n_sec, CHUNK):
            ns = min(CHUNK, n_sec - s0)
            y = f.read(ns * SR, dtype="float32")
            ns = len(y) // SR
            P = 10 * np.log10(np.abs(np.fft.rfft(y[:ns * SR].reshape(ns, SR) * WIN, axis=1)) ** 2 + 1e-10)
            spec[s0:s0 + ns] = P[:, BAND]
            ref[s0:s0 + ns] = np.median(P[:, REF], axis=1)
    ph = np.load(FEAT_DIR / f"{cid}.npz")["phase"][:n_sec]
    c = pd.read_csv(sensor_path, usecols=["timestamp", "water_inlet", "power"])
    sec = np.round(c.timestamp.values - c.timestamp.values[0]).astype(int)
    keep = (sec >= 0) & (sec < n_sec)
    water = np.full(n_sec, np.nan, np.float32)
    power = np.full(n_sec, np.nan, np.float32)
    water[sec[keep]] = c.water_inlet.values[keep]
    power[sec[keep]] = c.power.values[keep]
    water = pd.Series(water).ffill().bfill().values
    power = pd.Series(power).ffill().bfill().values
    np.savez_compressed(out, spec=spec, ref=ref, phase=ph, water=water, power=power)
    return cid


def main():
    TONE_DIR.mkdir(parents=True, exist_ok=True)
    idx = load_index("주평가")
    rows = list(zip(idx.cycle_id, idx.audio_path.map(abs_path), idx.sensor_path.map(abs_path)))
    n_proc = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    with Pool(n_proc) as p:
        for k, cid in enumerate(p.imap_unordered(process, rows), 1):
            print(f"[{k}/{len(rows)}] {cid}", flush=True)


if __name__ == "__main__":
    main()
