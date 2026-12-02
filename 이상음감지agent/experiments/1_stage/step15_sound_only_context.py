"""STEP 15. 소리 전용 흐름 v3 — 구간 분류를 시간축 CNN(step14, BWM5381IX 미학습)으로 교체.

  1) 1초 MFCC(step01 캐시 → 사이클별 CMVN → DCT) → 시간축 CNN → 초마다 급수/세탁/배수
  2) '배수' 초(틈 10초 이하 메움, 30초 이상)를 탈수 후보 구간으로 자름
  3) 그 구간에서 회전 주파수 추적(전원 험 노치) → 정속 구간 rpm  (step10과 동일)
센서 사용 없음. 평가는 step13 (--src context).
출력: outputs/sound_only_ctx/<cycle>_sec.npy (초별 구간), outputs/step15_plateaus.csv
"""
import _paths  # noqa: F401  experiments 하위 폴더를 import 경로에 추가
import numpy as np, pandas as pd, soundfile as sf, torch
from scipy.fft import dct
from scipy.ndimage import median_filter
from concurrent.futures import ProcessPoolExecutor
from common import OUT, SR, cycle_files
from step03_stage_segments import runs, fill_gaps
from step10_spin_rpm_audio import frame_track, plateaus
from step14_stage_context_cnn import TemporalCNN

MODEL = OUT / "stage_context_cnn_noBWM.pt"
DST = OUT / "sound_only_ctx"
DRAIN = 2


def stage_seconds(cid):
    ck = torch.load(MODEL, weights_only=False)
    model = TemporalCNN(); model.load_state_dict(ck["state"]); model.eval()
    A = np.load(OUT / "band_energy" / f"{cid}.npy").astype(np.float32)
    X = dct(A - np.median(A, 0), type=2, norm="ortho", axis=1)
    with torch.no_grad():
        return model(torch.tensor(((X - ck["mu"]) / ck["sd"]).T[None].astype(np.float32)))[0].argmax(0).numpy()


def one(cid):
    torch.set_num_threads(1)
    flac = cycle_files()[cid][0]
    lab = stage_seconds(cid)
    np.save(DST / f"{cid}_sec.npy", lab.astype(np.int8))
    m = fill_gaps(median_filter(lab, 5) == DRAIN, 10)
    segs = [(s, e) for s, e, c in runs(m.astype(int)) if c == 1 and e - s >= 30]
    rows = []
    for s, e in segs:
        x, _ = sf.read(flac, start=s * SR, stop=e * SR, dtype="float32")
        tr = frame_track(x, notch=True)
        for p in plateaus(tr, s) if len(tr) else []:
            p.update(cycle=cid, seg_start=s, seg_end=e); rows.append(p)
    return cid, len(segs), rows


if __name__ == "__main__":
    DST.mkdir(exist_ok=True)
    cyc = [c for c in cycle_files() if "BWM5381" in c]
    rows = []
    with ProcessPoolExecutor(10) as ex:
        for i, (cid, ns, r) in enumerate(ex.map(one, cyc), 1):
            rows += r
            print(f"{i}/{len(cyc)} {cid}: 배수구간 {ns}, 정속구간 {len(r)}", flush=True)
    df = pd.DataFrame(rows)
    df["rpm_raw"] = df.f0 * 60
    df["hum_cycle"] = df.groupby("cycle").hum.transform("median")
    df["rpm"] = df.rpm_raw * 100.0 / df.hum_cycle
    df.to_csv(OUT / "step15_plateaus.csv", index=False)
    print("완료:", len(df), "정속 구간")
