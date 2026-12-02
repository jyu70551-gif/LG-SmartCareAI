"""STEP 23a. 세탁 전체를 이어진 3초 창으로 → step19 특징(80차원). '범위 밖이 이어지는지' 판정용.

step05 창은 단계마다 24개 무작위라 시간 연속성이 없다. 여기서는 구간표(segments.csv, 센서 기준) 안의 모든 3초 창.
  - 세탁 창은 step05와 같이 모터 동작 비율 ≥ 0.5 만 (드럼 휴지 무음 제외)
  - MFCC는 구간을 최대 600초 덩어리로 읽어 한 번에 계산 후 3초(129프레임)씩 자름
출력: outputs/dense/<cycle>.npz  (F [n,80] float32, start [n], stage [n] 0=급수 1=세탁 2=배수, seg [n] 구간 번호)
"""
import _paths  # noqa: F401  experiments 하위 폴더를 import 경로에 추가
import numpy as np, pandas as pd, soundfile as sf, librosa
from concurrent.futures import ProcessPoolExecutor
from common import OUT, SR, cycle_files
from step19_normal_range import feats, N_MFCC, NFFT, HOP

WIN = 3
FPW = int(WIN * SR / HOP)          # 129 프레임
STAGE3 = {"급수": 0, "세탁": 1, "배수": 2, "탈수": 2}
CHUNK = 600
D = OUT / "dense"


def window_feats(y, t0=0):
    """y의 이어진 3초 창들 → (F, 시작초)."""
    M = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=N_MFCC, n_fft=NFFT, hop_length=HOP)
    n = int(len(y) / SR) // WIN
    F, S = [], []
    for k in range(n):
        f0 = int(k * WIN * SR / HOP)
        if f0 + FPW > M.shape[1]:
            break
        F.append(feats(M[:, f0:f0 + FPW])); S.append(t0 + k * WIN)
    return F, S


def one(args):
    cid, segs = args
    out = D / f"{cid}.npz"
    if out.exists():
        return cid, 0
    flac = cycle_files()[cid][0]
    motor = np.load(OUT / "frame_labels" / f"{cid}.npz")["motor"]
    F, S, ST, SG = [], [], [], []
    for j, r in enumerate(segs.itertuples()):
        if r.stage not in STAGE3:
            continue
        for c0 in range(r.start, r.end - WIN + 1, CHUNK):
            c1 = min(r.end, c0 + CHUNK)
            y, _ = sf.read(flac, start=c0 * SR, stop=c1 * SR, dtype="float32")
            if len(y) < WIN * SR:
                continue
            f, s = window_feats(y, c0)
            for fi, si in zip(f, s):
                if r.stage == "세탁" and motor[si:si + WIN].mean() < 0.5:
                    continue
                F.append(fi); S.append(si); ST.append(STAGE3[r.stage]); SG.append(j)
    np.savez(out, F=np.array(F, np.float32), start=np.array(S), stage=np.array(ST, np.int8), seg=np.array(SG))
    return cid, len(F)


if __name__ == "__main__":
    D.mkdir(exist_ok=True)
    seg = pd.read_csv(OUT / "segments.csv").sort_values(["cycle", "start"])
    groups = [(c, g) for c, g in seg.groupby("cycle")]
    tot = 0
    with ProcessPoolExecutor(4) as ex:
        for i, (cid, n) in enumerate(ex.map(one, groups), 1):
            tot += n
            if i % 25 == 0:
                print(f"{i}/{len(groups)}  창 {tot}", flush=True)
    print("done", tot)
