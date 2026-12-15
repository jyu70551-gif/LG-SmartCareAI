"""라벨 점검: (1) 센서 기록이 빠져 앞 값으로 채운 초 비율, 오디오·센서 길이 차이
(2) 오디오·센서 시작 시각 어긋남: 오디오 로그 RMS와 센서 log(전력)의 상관이 최대인 지연(±120초)."""
import glob
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.join(os.environ["USERPROFILE"], "Desktop", "3rd Project", "LARCO")
LAGS = np.arange(-120, 121)

rows = []
for a in sorted(glob.glob(os.path.join(B, "audio", "washing_machine", "*", "*", "*.flac"))):
    p = a.split(os.sep)
    cid = os.path.basename(a)[:-5]
    s = os.path.join(B, "general", "laboratory", "washing_machine", p[-3], p[-2], cid + ".csv")
    fz = os.path.join(HERE, "feats", cid + ".npz")
    if not (os.path.exists(s) and os.path.exists(fz)):
        continue
    X = np.load(fz)["X"]
    n = len(X)
    c = pd.read_csv(s, usecols=["timestamp", "power"])
    sec = np.round(c.timestamp.values - c.timestamp.values[0]).astype(int)
    keep = (sec >= 0) & (sec < n)
    have = np.zeros(n, bool)
    have[sec[keep]] = True
    pw = np.full(n, np.nan)
    pw[sec[keep]] = c.power.values[keep]
    pw = pd.Series(pw).ffill().bfill().values
    a_ = X[:, 128]
    b_ = np.log1p(np.maximum(pw, 0))
    a_ = (a_ - a_.mean()) / (a_.std() + 1e-9)
    b_ = (b_ - b_.mean()) / (b_.std() + 1e-9)
    cors = []
    for L in LAGS:  # L>0: 센서가 오디오보다 L초 늦음
        if L >= 0:
            cors.append(np.mean(a_[: n - L] * b_[L:]))
        else:
            cors.append(np.mean(a_[-L:] * b_[: n + L]))
    cors = np.array(cors)
    rows.append(dict(cid=cid, machine=cid.split("_")[1], n=n, sensor_sec=int(sec.max()) + 1,
                     missing=float(1 - have.mean()), lag=int(LAGS[cors.argmax()]),
                     r0=float(cors[LAGS == 0][0]), rbest=float(cors.max())))

df = pd.DataFrame(rows)
df.to_csv(os.path.join(HERE, "check_align.csv"), index=False, encoding="utf-8-sig")
out = {"회차": len(df),
       "빠진초_비율_전체": round(float((df.missing * df.n).sum() / df.n.sum()), 4),
       "빠진초_비율_회차별_p50_p95_max": [round(float(v), 4) for v in df.missing.quantile([.5, .95, 1.0])],
       "센서-오디오_길이차_초_p5_p50_p95": [int(v) for v in (df.sensor_sec - df.n).quantile([.05, .5, .95])],
       "지연_분포": {k: int(v) for k, v in df.lag.value_counts().sort_index().items()},
       "|지연|<=2초_비율": round(float((df.lag.abs() <= 2).mean()), 3),
       "|지연|>10초_회차": df.loc[df.lag.abs() > 10, ["cid", "lag", "r0", "rbest"]].round(3).values.tolist(),
       "기종별_지연_중앙값": df.groupby("machine").lag.median().to_dict(),
       "상관_지연0_중앙값": round(float(df.r0.median()), 3)}
print(json.dumps(out, ensure_ascii=False, indent=1))
