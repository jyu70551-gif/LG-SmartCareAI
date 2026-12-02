"""STEP 5. 구간표 → 3초 창 MFCC 데이터셋.

3구간: 급수 / 세탁 / 배수(=배수+탈수)
  - 사이클·구간마다 최대 N_PER개 창 (서로 겹치지 않게 무작위)
  - 세탁 창은 모터 동작 비율 ≥ 0.5 (드럼 휴지 무음 제외)
MFCC: 40계수, n_fft 1024, hop 256 → [40, 130]
출력: outputs/mfcc_windows.npz  (X float16 [N,40,130], stage, cycle, start, sub_stage)
"""
import _paths  # noqa: F401  experiments 하위 폴더를 import 경로에 추가
import zlib
import numpy as np, pandas as pd, soundfile as sf, librosa
from concurrent.futures import ProcessPoolExecutor
from common import OUT, SR, cycle_files

WIN = 3
N_PER = 24
N_MFCC, NFFT, HOP = 40, 1024, 256
STAGE3 = {"급수": "급수", "세탁": "세탁", "배수": "배수", "탈수": "배수"}
STAGES3 = ["급수", "세탁", "배수"]


def candidate_starts(segs, motor, rng):
    """구간들 안에서 겹치지 않는 3초 창 시작점 후보 (sub_stage 포함)."""
    out = []
    for r in segs.itertuples():
        for s in range(r.start, r.end - WIN + 1, WIN):
            if r.stage == "세탁" and motor[s : s + WIN].mean() < 0.5:
                continue
            out.append((s, r.stage))
    rng.shuffle(out)
    return out


def one(args):
    cid, segs = args
    rng = np.random.default_rng(zlib.crc32(cid.encode()))
    flac = cycle_files()[cid][0]
    motor = np.load(OUT / "frame_labels" / f"{cid}.npz")["motor"]
    X, rows = [], []
    for st3 in STAGES3:
        sub = segs[segs.stage.map(STAGE3) == st3]
        for s, st in candidate_starts(sub, motor, rng)[:N_PER]:
            y, _ = sf.read(flac, start=s * SR, stop=(s + WIN) * SR, dtype="float32")
            if len(y) < WIN * SR:
                continue
            m = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=N_MFCC, n_fft=NFFT, hop_length=HOP)
            X.append(m.astype(np.float16))
            rows.append((st3, s, st))
    return cid, X, rows


if __name__ == "__main__":
    seg = pd.read_csv(OUT / "segments.csv")
    groups = [(c, g) for c, g in seg.groupby("cycle")]
    Xs, meta = [], []
    with ProcessPoolExecutor(12) as ex:
        for i, (cid, X, rows) in enumerate(ex.map(one, groups), 1):
            Xs += X
            meta += [(cid, *r) for r in rows]
            if i % 40 == 0:
                print(f"{i}/{len(groups)}", flush=True)
    meta = pd.DataFrame(meta, columns=["cycle", "stage", "start", "sub_stage"])
    info = seg.drop_duplicates("cycle").set_index("cycle")[["machine", "state", "program", "heat", "load"]]
    meta = meta.join(info, on="cycle")
    np.savez_compressed(OUT / "mfcc_windows.npz", X=np.stack(Xs))
    meta.to_csv(OUT / "mfcc_windows_meta.csv", index=False, encoding="utf-8-sig")
    print("창 수:", len(meta), "형태:", np.stack(Xs[:1]).shape)
    print(meta.pivot_table(index="machine", columns="stage", values="start", aggfunc="count"))
