"""STEP 2. 사이클별 오디오↔센서 시간 지연(lag) 추정.

audio_sec = sensor_sec + lag

센서 신호 3개(급수 유량, 배수 유량, 모터 전력[히터 제외])를 각각
오디오 24대역 에너지로 선형 회귀했을 때 상관이 최대가 되는 lag를 따로 구한다.
서로 독립인 단서들의 lag가 일치하면 정렬을 믿을 수 있다.
  최종 lag = 세 단서 상관곡선 평균의 최대점
  ok       = 유효 단서 ≥2개, 모두 최종 lag ±3초 이내
출력: outputs/alignment.csv
"""
import _paths  # noqa: F401  experiments 하위 폴더를 import 경로에 추가
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from common import cycle_files, OUT

LAG_MIN, LAG_MAX = -300, 600
CUES = ["inlet", "outlet", "motor"]


def load_sensor(path):
    """센서 CSV → 1초 격자(0..T) DataFrame (빈 초는 직전 값으로 채움)."""
    d = pd.read_csv(path)
    t = np.round(d.timestamp.values - d.timestamp.values[0]).astype(int)
    n = t[-1] + 1
    out = {}
    for c in ["water_inlet", "water_outlet", "centrifuge_label", "power", "heating_label", "water_label"]:
        v = np.full(n, np.nan)
        v[t] = d[c].values
        out[c] = pd.Series(v).ffill().values
    return pd.DataFrame(out)


def cue_targets(S):
    return {
        "inlet": (S.water_inlet.values > 0).astype(float),
        "outlet": (S.water_outlet.values > 0).astype(float),
        "motor": np.log1p(S.power.values * (S.heating_label.values == 0)),
    }


def regcorr(A, y, lags):
    """각 lag에서 오디오 대역에너지로 y를 선형예측한 상관계수."""
    na, ns = len(A), len(y)
    r = np.full(len(lags), np.nan)
    for i, L in enumerate(lags):
        s0, s1 = max(0, -L), min(ns, na - L)
        if s1 - s0 < 600:
            continue
        t = y[s0:s1]
        if t.std() == 0 or (t > 0).sum() < 20:
            continue
        X = np.c_[A[s0 + L : s1 + L], np.ones(s1 - s0)]
        b, *_ = np.linalg.lstsq(X, t, rcond=None)
        r[i] = np.corrcoef(X @ b, t)[0, 1]
    return r


def best_lag(A, y):
    """거친 탐색(3초 간격) → ±4초 정밀 탐색."""
    coarse = np.arange(LAG_MIN, LAG_MAX + 1, 3)
    rc = regcorr(A, y, coarse)
    if np.all(np.isnan(rc)):
        return np.nan, np.nan, np.nan
    i = int(np.nanargmax(rc))
    fine = np.arange(coarse[i] - 4, coarse[i] + 5)
    rf = regcorr(A, y, fine)
    j = int(np.nanargmax(rf))
    other = rc.copy()
    other[np.abs(coarse - fine[j]) <= 15] = np.nan  # 피크 주변 제외한 2등
    margin = rf[j] - (np.nanmax(other) if np.any(~np.isnan(other)) else 0)
    return int(fine[j]), float(rf[j]), float(margin)


def align(args):
    cid, sens = args
    A = np.load(OUT / "band_energy" / f"{cid}.npy").astype(np.float32)
    S = load_sensor(sens)
    row = dict(cycle=cid, audio_sec=len(A), sensor_sec=len(S))
    for name, y in cue_targets(S).items():
        L, r, m = best_lag(A, y)
        row.update({f"lag_{name}": L, f"r_{name}": r, f"margin_{name}": m})
    row.update(decide(row))
    return row


def decide(row):
    """단서 중 서로 ±3초 안에 모이는 가장 큰 묶음(≥2개)의 중앙값을 lag로."""
    lags = [row[f"lag_{c}"] for c in CUES
            if not pd.isna(row[f"lag_{c}"]) and row[f"r_{c}"] > 0.5 and row[f"margin_{c}"] > 0.02]
    best = []
    for l0 in lags:
        grp = [l for l in lags if abs(l - l0) <= 3]
        if len(grp) > len(best):
            best = grp
    if len(best) >= 2:
        lag = int(np.median(best))
        return dict(lag=lag, n_cues=len(best), spread=int(max(abs(l - lag) for l in best)), ok=True)
    return dict(lag=np.nan, n_cues=len(best), spread=np.nan, ok=False)


if __name__ == "__main__":
    import sys, os
    if "--recheck" in sys.argv:  # 저장된 단서별 lag로 판정만 다시
        df = pd.read_csv(OUT / "alignment.csv")
        df = df.drop(columns=["lag", "n_cues", "spread", "ok"]).join(pd.DataFrame([decide(r) for _, r in df.iterrows()]))
    else:
        os.environ["OMP_NUM_THREADS"] = "1"
        items = [(k, v[1]) for k, v in cycle_files().items()]
        with ProcessPoolExecutor(14) as ex:
            rows = list(ex.map(align, items, chunksize=2))
        df = pd.DataFrame(rows)
    df.to_csv(OUT / "alignment.csv", index=False)
    df["machine"] = df.cycle.str.split("_").str[1]
    print(df[[c for c in df.columns if c.startswith(("r_", "margin_"))]].describe().round(3))
    print("\n정렬 OK:", int(df.ok.sum()), "/", len(df))
    print(df.groupby("machine").agg(n=("ok", "size"), ok=("ok", "sum"),
                                    lag_med=("lag", "median"), lag_max=("lag", "max")))
    print("\n실패 사례:")
    print(df[~df.ok][["cycle", "lag_inlet", "r_inlet", "lag_outlet", "r_outlet", "lag_motor", "r_motor"]].to_string())
