"""세탁 단계 소리 분류기 (불림·급수·세탁·탈수) — 10초 클립 단위.

데이터: file_summary.zip 의 10초 클립 중 신뢰도 '높음' 파일 15개 (labels_10s.csv, 전환이 없는 클립만)
특징: 16kHz 모노, 1초 창 log-mel 64밴드의 클립 내 평균·표준편차 + RMS 통계 (131차원)
모델: StandardScaler + LogisticRegression
평가: ① 파일 단위 GroupKFold(5) — 같은 녹음이 학습·평가에 섞이지 않게
      ② 정답 검증 파일(ordinary clothes.mp3)을 학습에서 빼고 따로 평가

실행: ../crawling/.venv/Scripts/python.exe sound_model.py [--zip 경로]
출력: data/sound/feats_high.npz (특징 캐시), data/sound/stage_model.joblib, out/sound_model_eval.json
"""
import argparse
import io
import json
import os
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
SOUND = os.path.join(BASE, "data", "sound")
DEFAULT_ZIP = os.path.join(os.path.expanduser("~"), "Downloads", "file_summary.zip")
SR, NMEL = 16000, 64
GT_FILE = "ordinary clothes.mp3"
STAGES = ["불림", "급수", "세탁", "탈수"]


def _mel_fb(sr=SR, nfft=1024, nmel=NMEL, fmin=20):
    m = lambda f: 2595 * np.log10(1 + f / 700)
    im = lambda x: 700 * (10 ** (x / 2595) - 1)
    pts = im(np.linspace(m(fmin), m(sr / 2), nmel + 2))
    bins = np.fft.rfftfreq(nfft, 1 / sr)
    fb = np.zeros((nmel, len(bins)), np.float32)
    for i in range(nmel):
        l, c, r = pts[i:i + 3]
        fb[i] = np.clip(np.minimum((bins - l) / (c - l), (r - bins) / (r - c)), 0, None)
    return fb


FB = _mel_fb()


def decode(data: bytes):
    import soundfile as sf
    from scipy.signal import resample_poly
    y, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    y = y.mean(1)
    if sr != SR:
        g = np.gcd(sr, SR)
        y = resample_poly(y, SR // g, sr // g).astype(np.float32)
    return y


def features(y):
    win, hop, nfft = 1024, 512, 1024
    n = max(1, (len(y) - win) // hop + 1)
    frames = np.lib.stride_tricks.sliding_window_view(y, win)[::hop][:n] * np.hanning(win).astype(np.float32)
    spec = np.abs(np.fft.rfft(frames, nfft)) ** 2
    lm = np.log(spec @ FB.T + 1e-8)
    rms = np.log(np.sqrt((frames ** 2).mean(1)) + 1e-6)
    return np.concatenate([lm.mean(0), lm.std(0), [rms.mean(), rms.std(), rms.max() - rms.min()]]).astype(np.float32)


def clip_feature(data: bytes):
    return features(decode(data))


def _work(args):
    zpath, names = args
    z = zipfile.ZipFile(zpath)
    idx = {os.path.basename(i.filename): i for i in z.infolist() if i.filename.endswith(".mp3")}
    out = []
    for n in names:
        try:
            out.append(clip_feature(z.read(idx[n])))
        except Exception:
            out.append(None)
    return out


def build(zpath, files=None):
    lab = pd.read_csv(os.path.join(SOUND, "labels_10s.csv"))
    lab = lab[lab.reliability.str.startswith("높음", na=False) & lab.state.isin(STAGES)]
    if files:
        lab = lab[lab.file.isin(files)]
    names = lab.clip_name.tolist()
    chunks = [names[i:i + 200] for i in range(0, len(names), 200)]
    t0, feats = time.time(), []
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) - 1)) as ex:
        for k, res in enumerate(ex.map(_work, [(zpath, c) for c in chunks])):
            feats += res
            print(f"  {min((k + 1) * 200, len(names))}/{len(names)} 클립, {time.time() - t0:.0f}초", flush=True)
    ok = [i for i, f in enumerate(feats) if f is not None]
    lab = lab.iloc[ok]
    X = np.stack([feats[i] for i in ok])
    np.savez_compressed(os.path.join(SOUND, "feats_high.npz"), X=X, clip=lab.clip_name.values, n_fail=len(feats) - len(ok),
                        src=lab.file.values, y=lab.state.values)
    return X, lab


def train_eval():
    import joblib
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    d = np.load(os.path.join(SOUND, "feats_high.npz"), allow_pickle=True)
    X, y, g = d["X"], d["y"].astype(str), d["src"].astype(str)
    print("디코딩 실패", int(d["n_fail"]), "개")
    make = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced"))
    pred = np.empty_like(y)
    for tr, te in GroupKFold(5).split(X, y, g):
        pred[te] = make().fit(X[tr], y[tr]).predict(X[te])
    gt = g == GT_FILE
    m_gt = make().fit(X[~gt], y[~gt])
    p_gt = m_gt.predict(X[gt])
    ev = {
        "n_clips": int(len(y)), "n_files": int(len(set(g))),
        "groupkfold_acc": round(accuracy_score(y, pred), 4),
        "groupkfold_macro_f1": round(f1_score(y, pred, average="macro"), 4),
        "per_stage_f1": dict(zip(STAGES, np.round(f1_score(y, pred, labels=STAGES, average=None), 4).tolist())),
        "confusion(rows=true, cols=pred)": {"labels": STAGES, "matrix": confusion_matrix(y, pred, labels=STAGES).tolist()},
        "gt_file_holdout_acc": round(accuracy_score(y[gt], p_gt), 4), "gt_file_clips": int(gt.sum()),
        "note": "라벨은 정답 1개 파일 + 그 파일로 만든 추정 라벨. 같은 기종·같은 코스 녹음이라 다른 세탁기에서는 성능이 낮을 수 있음.",
    }
    model = make().fit(X, y)
    joblib.dump(model, os.path.join(SOUND, "stage_model.joblib"))
    os.makedirs(os.path.join(BASE, "out"), exist_ok=True)
    with open(os.path.join(BASE, "out", "sound_model_eval.json"), "w", encoding="utf-8") as f:
        json.dump(ev, f, ensure_ascii=False, indent=2)
    print(json.dumps(ev, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default=DEFAULT_ZIP)
    ap.add_argument("--skip-build", action="store_true")
    a = ap.parse_args()
    if not a.skip_build:
        build(a.zip)
    train_eval()
