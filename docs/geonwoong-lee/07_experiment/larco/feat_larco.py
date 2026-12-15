"""LARCO 세탁 1회 → 1초 특징(로그멜 64 평균·표준편차 + 로그 RMS) + 센서 단계 라벨.
단계 라벨은 becken 판정기(extract_features.phase_labels)와 같은 규칙:
  우선순위 가열 > 탈수 > 급수 > 배수 > 회전(전력>=15W: 첫 탈수 전=세탁, 후=헹굼) / 정지
"""
import glob
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio

B = os.path.join(os.environ["USERPROFILE"], "Desktop", "3rd Project", "LARCO")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "feats")
PHASES = ["급수", "가열", "세탁", "헹굼", "배수", "탈수", "정지"]
PID = {p: i for i, p in enumerate(PHASES)}
IDLE_POWER_W = 15.0


def phase_labels(sensor_path, n_sec):
    c = pd.read_csv(sensor_path, usecols=["timestamp", "power", "heating_label", "water_label", "centrifuge_label"])
    sec = np.round(c.timestamp.values - c.timestamp.values[0]).astype(int)
    keep = (sec >= 0) & (sec < n_sec)
    df = pd.DataFrame(index=np.arange(n_sec), columns=c.columns[1:], dtype=float)
    df.iloc[sec[keep]] = c.iloc[keep, 1:].values
    df = df.ffill().bfill()
    ph = np.full(n_sec, PID["정지"], dtype=np.int8)
    spin = df.centrifuge_label.values == 1
    first_spin = np.argmax(spin) if spin.any() else n_sec
    rot = df.power.values >= IDLE_POWER_W
    tumble = np.where(np.arange(n_sec) < first_spin, PID["세탁"], PID["헹굼"])
    ph[rot] = tumble[rot]
    ph[df.water_label.values == -1] = PID["배수"]
    ph[df.water_label.values == 1] = PID["급수"]
    ph[spin] = PID["탈수"]
    ph[df.heating_label.values == 1] = PID["가열"]
    return ph, df.water_label.values.astype(np.int8), spin.astype(np.int8)


def one(args):
    audio, sensor = args
    cid = os.path.basename(audio)[:-5]
    o = os.path.join(OUT, cid + ".npz")
    if os.path.exists(o):
        return cid, "skip"
    torch.set_num_threads(1)
    info = sf.info(audio)
    sr = info.samplerate
    hop = sr // 50
    mel = torchaudio.transforms.MelSpectrogram(sr, n_fft=1024 if sr <= 16000 else 2048, hop_length=hop, n_mels=64, f_min=20, f_max=min(8000, sr / 2))
    feats = []
    with sf.SoundFile(audio) as f:
        while True:
            y = f.read(60 * sr, dtype="float32", always_2d=True)
            n = len(y) // sr
            if n == 0:
                break
            y = torch.from_numpy(y[: n * sr].mean(1))
            m = torch.log(mel(y) + 1e-8).numpy()[:, : n * 50].reshape(64, n, 50)
            r = y.reshape(n, sr).pow(2).mean(1).add(1e-10).log().numpy()
            feats.append(np.concatenate([m.mean(2).T, m.std(2).T, r[:, None]], 1))
    X = np.concatenate(feats).astype(np.float32)
    ph, water, spin = phase_labels(sensor, len(X))
    np.savez_compressed(o, X=X, ph=ph, water=water, spin=spin, sr=sr)
    return cid, len(X)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    jobs = []
    for a in sorted(glob.glob(os.path.join(B, "audio", "washing_machine", "*", "*", "*.flac"))):
        p = a.split(os.sep)
        s = os.path.join(B, "general", "laboratory", "washing_machine", p[-3], p[-2], os.path.basename(a)[:-5] + ".csv")
        if os.path.exists(s):
            jobs.append((a, s))
    print("jobs", len(jobs), flush=True)
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 6) as pool:
        for k, r in enumerate(pool.imap_unordered(one, jobs), 1):
            print(k, r, flush=True)
    print("ALLDONE")
