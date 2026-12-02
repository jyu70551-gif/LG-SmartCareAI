"""STEP 12. 소리만으로: 구간 분류 CNN → 탈수(배수) 구간 → 회전 속도 정속 구간.

센서 사용 없음. 구간 분류 CNN은 BWM5381IX를 한 번도 보지 않도록 KUBO·KUNFT로만 학습한다.
  1) outputs/stage_cnn_noBWM.pt  (없으면 학습)
  2) BWM5381IX 사이클 전체를 3초 창(3초 간격)으로 MFCC → CNN → 구간 확률
  3) 11창(33초) 최빈값으로 다듬고, '배수' 구간(틈 10창 이하 메움, 30초 이상)을 잘라냄
  4) 그 구간에서 step10의 회전 주파수 추적(25Hz 배수 전원 험 노치) → 정속 구간 rpm
출력: outputs/sound_only/<cycle>_stage.npy (창별 확률), outputs/step12_plateaus.csv
"""
import _paths  # noqa: F401  experiments 하위 폴더를 import 경로에 추가
import os
import numpy as np, pandas as pd, soundfile as sf, librosa, torch
from scipy.stats import mode
from concurrent.futures import ProcessPoolExecutor
from common import OUT, SR, cycle_files
from step05_mfcc_windows import STAGES3, N_MFCC, NFFT, HOP, WIN
from step03_stage_segments import runs, fill_gaps
from step10_spin_rpm_audio import frame_track, plateaus
from cnn import MfccCNN, Norm, train

MODEL = OUT / "stage_cnn_noBWM.pt"
DST = OUT / "sound_only"
SMOOTH = 11
DRAIN = STAGES3.index("배수")


def get_model():
    if not MODEL.exists():
        X = np.load(OUT / "mfcc_windows.npz")["X"]
        meta = pd.read_csv(OUT / "mfcc_windows_meta.csv")
        sel = ~meta.machine.str.contains("BWM5381").values
        y = meta.stage.map({s: i for i, s in enumerate(STAGES3)}).values
        print(f"구간 CNN 학습 (KUBO·KUNFT만, 창 {sel.sum()})", flush=True)
        model, norm = train(X[sel], y[sel], 3)
        torch.save({"state": model.state_dict(), "mu": norm.mu, "sd": norm.sd}, MODEL)
    ck = torch.load(MODEL, weights_only=False)
    model = MfccCNN(3); model.load_state_dict(ck["state"]); model.eval()
    norm = Norm(); norm.mu, norm.sd = ck["mu"], ck["sd"]
    return model, norm


def one(cid):
    torch.set_num_threads(1)
    model, norm = get_model()
    flac = cycle_files()[cid][0]
    # 2) 창별 구간 확률 (이미 계산돼 있으면 재사용)
    if (DST / f"{cid}_stage.npy").exists():
        P = np.load(DST / f"{cid}_stage.npy").astype(np.float32)
    else:
        P = stage_probs(model, norm, flac)
        np.save(DST / f"{cid}_stage.npy", P.astype(np.float16))
    return finish(cid, flac, P)


def stage_probs(model, norm, flac):
    probs = []
    for blk in sf.blocks(flac, blocksize=SR * 60, dtype="float32"):
        n = len(blk) // (SR * WIN)
        if n == 0:
            continue
        M = np.stack([librosa.feature.mfcc(y=blk[i * SR * WIN:(i + 1) * SR * WIN], sr=SR, n_mfcc=N_MFCC,
                                           n_fft=NFFT, hop_length=HOP) for i in range(n)]).astype(np.float32)
        with torch.no_grad():
            probs.append(torch.softmax(model(torch.from_numpy(norm(M))), 1).numpy())
    return np.concatenate(probs)


def finish(cid, flac, P):
    # 3) 다듬기 → 배수 구간
    lab = P.argmax(1)
    pad = np.pad(lab, SMOOTH // 2, mode="edge")
    sm = np.array([mode(pad[i:i + SMOOTH], keepdims=False).mode for i in range(len(lab))])
    m = fill_gaps(sm == DRAIN, 10)
    segs = [(s * WIN, e * WIN) for s, e, c in runs(m.astype(int)) if c == 1 and (e - s) * WIN >= 30]
    # 4) 회전 속도 정속 구간
    rows = []
    for s, e in segs:
        x, _ = sf.read(flac, start=s * SR, stop=e * SR, dtype="float32")
        tr = frame_track(x, notch=True)
        for p in plateaus(tr, s) if len(tr) else []:
            p.update(cycle=cid, seg_start=s, seg_end=e); rows.append(p)
    return cid, len(segs), rows


if __name__ == "__main__":
    DST.mkdir(exist_ok=True)
    get_model()
    import sys
    cyc = [c for c in cycle_files() if "BWM5381" in c]
    if len(sys.argv) > 1:
        cyc = [c for c in cyc if any(a in c for a in sys.argv[1:])]
    rows = []
    with ProcessPoolExecutor(10) as ex:
        for i, (cid, ns, r) in enumerate(ex.map(one, cyc), 1):
            rows += r
            print(f"{i}/{len(cyc)} {cid}: 배수구간 {ns}, 정속구간 {len(r)}", flush=True)
    df = pd.DataFrame(rows)
    df["rpm_raw"] = df.f0 * 60
    df["hum_cycle"] = df.groupby("cycle").hum.transform("median")
    df["rpm"] = df.rpm_raw * 100.0 / df.hum_cycle
    df.to_csv(OUT / ("step12_plateaus.csv" if len(sys.argv) == 1 else "step12_plateaus_test.csv"), index=False)
    print("완료:", len(df), "정속 구간")
