"""세탁 한 회 오디오 -> 1초 단위 특징 + 세탁 단계 라벨.

회차별 출력 outputs/features/<cycle_id>.npz
  mel        (T,128) float16  1초 평균 멜 파워(dB)
  rms        (T,)    float32  1초 RMS(dB)
  phase      (T,)    int8     세탁 단계 id (common.PHASES)
  phase_spec (7,1025) float32 단계별 평균 선형 파워 스펙트럼(dB), 5.4Hz 해상도
  phase_n    (7,)    int32    단계별 초 수
"""
import sys
import time
from multiprocessing import Pool

import librosa
import numpy as np
import pandas as pd
import soundfile as sf

from common import (abs_path, FEAT_DIR, HOP, IDLE_POWER_W, INDEX_CSV, N_FFT, N_MELS,
                    PHASE_ID, PHASES, SR)

CHUNK_SEC = 600
MEL_FB = librosa.filters.mel(sr=SR, n_fft=N_FFT, n_mels=N_MELS, fmin=0, fmax=SR / 2)
WIN = np.hanning(N_FFT).astype(np.float32)


def phase_labels(sensor_path, n_sec):
    c = pd.read_csv(sensor_path, usecols=["timestamp", "power", "heating_label",
                                          "water_label", "centrifuge_label"])
    sec = np.round(c.timestamp.values - c.timestamp.values[0]).astype(int)
    keep = (sec >= 0) & (sec < n_sec)
    df = pd.DataFrame(index=np.arange(n_sec), columns=c.columns[1:], dtype=float)
    df.iloc[sec[keep]] = c.iloc[keep, 1:].values
    df = df.ffill().bfill()

    ph = np.full(n_sec, PHASE_ID["정지"], dtype=np.int8)
    spin = df.centrifuge_label.values == 1
    first_spin = np.argmax(spin) if spin.any() else n_sec
    rot = df.power.values >= IDLE_POWER_W
    tumble_id = np.where(np.arange(n_sec) < first_spin, PHASE_ID["세탁"], PHASE_ID["헹굼"])
    ph[rot] = tumble_id[rot]
    ph[df.water_label.values == -1] = PHASE_ID["배수"]
    ph[df.water_label.values == 1] = PHASE_ID["급수"]
    ph[spin] = PHASE_ID["탈수"]
    ph[df.heating_label.values == 1] = PHASE_ID["가열"]
    return ph


def process(row):
    cid, audio_path, sensor_path = row
    out = FEAT_DIR / f"{cid}.npz"
    if out.exists():
        return cid, "skip", 0.0
    t0 = time.time()
    info = sf.info(audio_path)
    n_sec = int(info.frames // SR)
    mel_sum = np.zeros((n_sec, N_MELS), np.float64)
    pow_sec = np.zeros((n_sec, N_FFT // 2 + 1), np.float32)
    cnt = np.zeros(n_sec, np.int32)
    sq = np.zeros(n_sec, np.float64)

    pos = 0
    with sf.SoundFile(audio_path) as f:
        while pos < n_sec * SR:
            # 청크 끝에 N_FFT 만큼 겹쳐 읽어 경계 프레임 손실을 막는다
            f.seek(pos)
            y = f.read(CHUNK_SEC * SR + N_FFT, dtype="float32")
            if len(y) < N_FFT:
                break
            n_fr = 1 + (len(y) - N_FFT) // HOP
            starts = np.arange(n_fr) * HOP
            starts = starts[pos + starts < min(pos + CHUNK_SEC * SR, n_sec * SR)]
            if len(starts) == 0:
                break
            frames = np.lib.stride_tricks.sliding_window_view(y, N_FFT)[starts] * WIN
            P = np.abs(np.fft.rfft(frames, axis=1)) ** 2
            s_idx = (pos + starts) // SR
            np.add.at(pow_sec, s_idx, P.astype(np.float32))
            np.add.at(cnt, s_idx, 1)
            seg = y[:min(len(y), CHUNK_SEC * SR)]
            ns = len(seg) // SR
            s0 = pos // SR
            ns = min(ns, n_sec - s0)
            sq[s0:s0 + ns] = (seg[:ns * SR].reshape(ns, SR) ** 2).mean(1)
            pos += CHUNK_SEC * SR

    cnt = np.maximum(cnt, 1)
    pow_sec /= cnt[:, None]
    mel = 10 * np.log10(pow_sec @ MEL_FB.T + 1e-10)
    rms = 10 * np.log10(sq + 1e-12)

    ph = phase_labels(sensor_path, n_sec)
    phase_spec = np.zeros((len(PHASES), N_FFT // 2 + 1), np.float32)
    phase_n = np.zeros(len(PHASES), np.int32)
    for i in range(len(PHASES)):
        m = ph == i
        phase_n[i] = m.sum()
        if m.any():
            phase_spec[i] = 10 * np.log10(pow_sec[m].mean(0) + 1e-10)

    np.savez_compressed(out, mel=mel.astype(np.float16), rms=rms.astype(np.float32),
                        phase=ph, phase_spec=phase_spec, phase_n=phase_n)
    return cid, "ok", time.time() - t0


def main():
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    idx = pd.read_csv(INDEX_CSV)
    rows = list(zip(idx.cycle_id, idx.audio_path.map(abs_path), idx.sensor_path.map(abs_path)))
    if len(sys.argv) > 1:
        rows = rows[: int(sys.argv[1])]
    n_proc = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    t0 = time.time()
    with Pool(n_proc) as p:
        for k, (cid, st, dt) in enumerate(p.imap_unordered(process, rows), 1):
            print(f"[{k}/{len(rows)}] {cid} {st} {dt:.0f}s  (elapsed {time.time()-t0:.0f}s)",
                  flush=True)


if __name__ == "__main__":
    main()
