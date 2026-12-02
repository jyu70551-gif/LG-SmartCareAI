"""세탁 전체 3초 창 특징 캐시 다시 만들기 (experiments/4_sustained_anomaly/step23a와 같은 창·단계, 특징 계산만 soundcare.features).

구간표(segments.csv) 안의 모든 3초 창, 세탁 단계는 모터 동작 비율 ≥ 0.5인 창만. 600초 덩어리로 읽어 계산.
멜 dB 하한은 config.FEAT_TOP_DB (환경변수 SOUNDCARE_TOPDB=none|80), 저장 위치는 config.DENSE_DIR (SOUNDCARE_DENSE).
실행 예: SOUNDCARE_TOPDB=none SOUNDCARE_DENSE=dense_fw python tools/build_feature_cache.py 4
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd, soundfile as sf
from concurrent.futures import ProcessPoolExecutor
from soundcare.config import CACHE, SR, AUDIO_DIR, DENSE_DIR, FEAT_TOP_DB
from soundcare.features import window_feats

STAGE3 = {"급수": 0, "세탁": 1, "배수": 2, "탈수": 2}
CHUNK, WIN = 600, 3


def one(args):
    cid, segs, flac = args
    out = DENSE_DIR / f"{cid}.npz"
    if out.exists():
        return 0
    motor = np.load(CACHE / "frame_labels" / f"{cid}.npz")["motor"]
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
    np.savez(out, F=np.array(F, np.float32).reshape(-1, 80), start=np.array(S), stage=np.array(ST, np.int8), seg=np.array(SG))
    return len(F)


if __name__ == "__main__":
    DENSE_DIR.mkdir(exist_ok=True)
    print(f"저장: {DENSE_DIR}, 멜 dB 하한 top_db={FEAT_TOP_DB}", flush=True)
    flac = {p.stem: p for p in AUDIO_DIR.rglob("*.flac")}
    seg = pd.read_csv(CACHE / "segments.csv").sort_values(["cycle", "start"])
    jobs = [(c, g, flac[c]) for c, g in seg.groupby("cycle") if c in flac]
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as ex:
        for i, n in enumerate(ex.map(one, jobs), 1):
            if i % 25 == 0:
                print(f"  {i}/{len(jobs)}", flush=True)
    print("done", flush=True)
