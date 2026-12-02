"""STEP 10. 소리만으로 탈수 회전속도(rpm) 추정 — 정상기 vs 고장기.

센서는 쓰지 않는다 (마지막 검증에서 '소리로 찾은 탈수 구간이 맞는지'만 센서로 확인).
  1) 탈수 후보: 1초 저음(<300Hz) 에너지가 사이클 기준 상위 수준인 구간 (step01 캐시, 소리)
  2) 후보 구간 8초 창·2초 간격 FFT → 기본음+배음(1~4차) 합 점수로 회전 주파수 f0 (5~30Hz)
  3) 정속 구간: f0가 ±0.3% 안에서 20초 이상 유지
  4) 시계 보정: 같은 창의 전원 험(100Hz 부근) 주파수로 녹음기 시계 오차 보정
출력: outputs/step10_plateaus.csv
"""
import _paths  # noqa: F401  experiments 하위 폴더를 import 경로에 추가
import sys
import numpy as np, pandas as pd, soundfile as sf
from scipy.ndimage import median_filter
from concurrent.futures import ProcessPoolExecutor
from common import cycle_files, OUT, SR, BAND_EDGES
from step03_stage_segments import runs, fill_gaps

BC = np.sqrt(BAND_EDGES[:-1] * BAND_EDGES[1:] + 1)
WIN, HOP = 8, 2                       # 초
NFFT = 2 ** 18                        # 0으로 채워 주파수 격자를 촘촘히 (~0.042Hz)
F0 = np.arange(5.0, 30.0, 0.005)      # 후보 기본주파수 (Hz), 300~1800rpm
FREQ = np.fft.rfftfreq(NFFT, 1 / SR)
DF = FREQ[1]


def spin_candidates(cid):
    """소리만 사용: 저음 에너지 상위 구간."""
    A = np.load(OUT / "band_energy" / f"{cid}.npy").astype(np.float32)
    lf = median_filter(A[:, BC < 300].mean(1), 9)
    lo, hi = np.median(lf), np.percentile(lf, 99.5)
    m = fill_gaps(lf > lo + 0.5 * (hi - lo), 20)
    return [(s, e) for s, e, c in runs(m.astype(int)) if c == 1 and e - s >= 30], len(lf)


HUM_MASK = (FREQ > 20) & (np.abs(FREQ - 25 * np.round(FREQ / 25)) < 0.4)  # 25Hz 배수(전원 험 계열) ±0.4Hz
BAND = (FREQ > 3) & (FREQ < 200)


def frame_track(x, notch=False):
    """8초 창마다 (f0, 험 주파수, 선명도).
    notch=True: 25Hz 배수 근처를 지워, 회전음이 약한 코스에서 추적기가 전원 험에 붙는 것을 막음."""
    out = []
    win = np.hanning(WIN * SR)
    for i in range(0, len(x) - WIN * SR + 1, HOP * SR):
        P = np.abs(np.fft.rfft(x[i:i + WIN * SR] * win, NFFT)) ** 2
        L = np.log(P + 1e-12)
        hb = (FREQ > 99) & (FREQ < 101)
        hp = np.flatnonzero(hb)[0] + int(np.argmax(L[hb]))
        a, b, g = L[hp - 1], L[hp], L[hp + 1]
        hum = (hp + 0.5 * (a - g) / (a - 2 * b + g)) * DF
        if notch:
            L = L.copy(); L[HUM_MASK] = np.median(L[BAND])
            P = np.exp(L)
        # (1) 대략 f0: 기본음+배음(1~4차) 위치 ±2빈 최대값의 로그 합
        sc = np.zeros(len(F0))
        for k in range(1, 5):
            idx = np.round(k * F0 / DF).astype(int)
            sc += np.max(np.stack([L[np.clip(idx + d, 0, len(L) - 1)] for d in range(-2, 3)]), 0)
        j = int(np.argmax(sc))
        sharp = sc[j] - np.median(sc)  # 선명도
        # (2) 정밀 f0: 1~6차 배음 각각의 피크를 ±0.6% 안에서 찾아 포물선 보간 → 피크/k의 가중 중앙값
        ests, wts = [], []
        for k in range(1, 7):
            c = k * F0[j]
            lo_i, hi_i = int(c * 0.994 / DF), int(c * 1.006 / DF) + 1
            if hi_i + 1 >= len(L):
                break
            p = lo_i + int(np.argmax(L[lo_i:hi_i]))
            a, b, g = L[p - 1], L[p], L[p + 1]
            off = 0.5 * (a - g) / (a - 2 * b + g) if (a - 2 * b + g) != 0 else 0.0
            ests.append((p + off) * DF / k); wts.append(P[p])
        o = np.argsort(ests); cw = np.cumsum(np.array(wts)[o])
        f0 = float(np.array(ests)[o][np.searchsorted(cw, cw[-1] / 2)])
        out.append((f0, hum, sharp))
    return np.array(out)


def plateaus(track, t0):
    """f0가 ±0.3% 안에서 20초(10프레임) 이상 유지되는 구간."""
    f0 = track[:, 0]
    res, i = [], 0
    while i < len(f0):
        j = i
        while j + 1 < len(f0) and abs(f0[j + 1] - np.median(f0[i:j + 2])) / f0[i] < 0.003:
            j += 1
        if j - i + 1 >= 10:
            seg = track[i:j + 1]
            res.append(dict(start=t0 + i * HOP, end=t0 + j * HOP + WIN, f0=float(np.median(seg[:, 0])),
                            hum=float(np.median(seg[:, 1])), sharp=float(np.median(seg[:, 2]))))
        i = j + 1
    return res


def one(cid):
    flac = cycle_files()[cid][0]
    cands, n = spin_candidates(cid)
    rows = []
    for s, e in cands:
        s0 = max(0, s - 10); e0 = min(n, e + 10)
        x, _ = sf.read(flac, start=s0 * SR, stop=e0 * SR, dtype="float32")
        tr = frame_track(x)
        if len(tr) == 0:
            continue
        for p in plateaus(tr, s0):
            p.update(cycle=cid, cand_start=s, cand_end=e)
            rows.append(p)
    return cid, len(cands), rows


if __name__ == "__main__":
    cyc = [c for c in cycle_files() if "BWM5381" in c]
    if len(sys.argv) > 1:
        cyc = [c for c in cyc if any(a in c for a in sys.argv[1:])]
    rows = []
    with ProcessPoolExecutor(4) as ex:
        for i, (cid, nc, r) in enumerate(ex.map(one, cyc), 1):
            rows += r
            print(f"{i}/{len(cyc)} {cid}: 후보 {nc}, 정속구간 {len(r)}", flush=True)
    df = pd.DataFrame(rows)
    df["rpm_raw"] = df.f0 * 60
    df["hum_cycle"] = df.groupby("cycle").hum.transform("median")
    df["rpm"] = df.rpm_raw * 100.0 / df.hum_cycle  # 사이클 험 중앙값이 100Hz가 되도록 시계 보정
    name = "step10_plateaus_test.csv" if len(sys.argv) > 1 else "step10_plateaus.csv"
    df.to_csv(OUT / name, index=False)
    print(df[["cycle", "start", "end", "rpm_raw", "rpm", "hum", "sharp"]].round(2).to_string())
