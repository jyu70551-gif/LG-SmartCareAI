"""STEP 18. 다른 모델 정상기(KUBO-1 KBWM8321, KUNFT KWM5316)의 탈수 정속 rpm (소리만, step10 방식 + 험 노치).

질문: 정상 세탁기는 설계 회전수를 정확히 지키는가? (고장기 -1%가 정상 공차 밖인지)
출력: outputs/step18_plateaus.csv, outputs/step18_report.txt
"""
import _paths  # noqa: F401  experiments 하위 폴더를 import 경로에 추가
import numpy as np, pandas as pd, soundfile as sf
from concurrent.futures import ProcessPoolExecutor
from common import cycle_files, OUT, SR
from step10_spin_rpm_audio import spin_candidates, frame_track, plateaus


def one(cid):
    flac = cycle_files()[cid][0]
    cands, n = spin_candidates(cid)
    rows = []
    for s, e in cands:
        s0 = max(0, s - 10); e0 = min(n, e + 10)
        x, _ = sf.read(flac, start=s0 * SR, stop=e0 * SR, dtype="float32")
        tr = frame_track(x, notch=True)
        if len(tr) == 0:
            continue
        for p in plateaus(tr, s0):
            p.update(cycle=cid)
            rows.append(p)
    return cid, rows


if __name__ == "__main__":
    cyc = [c for c in cycle_files() if "KUBO" in c or "KUNFT" in c]
    rows = []
    with ProcessPoolExecutor(4) as ex:
        for i, (cid, r) in enumerate(ex.map(one, cyc), 1):
            rows += r
            if i % 20 == 0:
                print(f"{i}/{len(cyc)}", flush=True)
    df = pd.DataFrame(rows)
    df["hum_cycle"] = df.groupby("cycle").hum.transform("median")
    df["rpm"] = df.f0 * 60 * 100.0 / df.hum_cycle
    df["machine"] = df.cycle.str.split("_").str[1]
    df.to_csv(OUT / "step18_plateaus.csv", index=False)
    print("done", len(df))
