"""헹굼 오분류 원인 분석 (T1, 평가 B 예측 pred8 사용)
1) 헹굼(센서 원단계=헹굼 회전) 초의 정답률을 '가장 가까운 급수/배수/탈수 경계까지 거리'별로
2) 헹굼 회전 구간 길이 분포 vs 세탁 회전 구간, 길이별 정답률
3) 소리 자체 구분: 1초 특징(회차 정규화)으로 로지스틱 회귀, 회차 5겹, AUC
   헹굼회전 vs 배수 / 세탁회전 vs 배수 / 헹굼회전 vs 세탁회전
4) 헹굼 회전 중 센서: 전력 중앙값 비교(세탁 회전 vs 헹굼 회전 vs 배수)
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seg_larco as L  # noqa: E402
from seg_larco_tcn import norm  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
P = L.PH7
res = {}

# 1, 2
dist_bins = [0, 10, 30, 60, 120, 10**9]
acc_by_dist = np.zeros((len(dist_bins) - 1, 2))
run_rows = []
pred_of_rinse_by_dist = {i: np.zeros(7) for i in range(len(dist_bins) - 1)}
for f in sorted(glob.glob(os.path.join(HERE, "pred8", "*.npz"))):
    z = np.load(f)
    ph, gt, pr = z["ph"].astype(int), z["gt"].astype(int), z["T1"].astype(int)
    n = len(ph)
    edge = np.zeros(n, bool)
    for k in (0, 4, 5):
        m = (ph == k).astype(int)
        d = np.flatnonzero(np.diff(m)) + 1
        edge[d[d < n]] = True
    ei = np.flatnonzero(edge)
    idx = np.arange(n)
    if len(ei):
        pos = np.searchsorted(ei, idx)
        dl = np.abs(idx - ei[np.clip(pos - 1, 0, len(ei) - 1)])
        dr = np.abs(ei[np.clip(pos, 0, len(ei) - 1)] - idx)
        dist = np.minimum(dl, dr)
    else:
        dist = np.full(n, 10**9)
    sel = ph == 3
    b = np.digitize(dist[sel], dist_bins[1:-1])
    for i in range(len(dist_bins) - 1):
        s = b == i
        acc_by_dist[i] += [(pr[sel][s] == 3).sum(), s.sum()]
        pred_of_rinse_by_dist[i] += np.bincount(pr[sel][s], minlength=7)
    for t, s, e in L.runs(ph):
        if t in (2, 3):
            run_rows.append(dict(kind=P[t], len=e - s, acc=float((pr[s:e] == gt[s:e]).mean())))
labels = ["0-10s", "10-30s", "30-60s", "60-120s", ">120s"]
res["1_경계거리별_헹굼정답률"] = {labels[i]: [round(acc_by_dist[i, 0] / max(1, acc_by_dist[i, 1]), 3), int(acc_by_dist[i, 1])] for i in range(len(labels))}
res["1_경계거리별_헹굼예측분포"] = {labels[i]: {P[k]: round(v / max(1, pred_of_rinse_by_dist[i].sum()), 3) for k, v in enumerate(pred_of_rinse_by_dist[i]) if v > 0} for i in range(len(labels))}
rr = pd.DataFrame(run_rows)
res["2_회전구간길이_초_p25_p50_p75"] = {k: [float(v) for v in g.len.quantile([.25, .5, .75])] for k, g in rr.groupby("kind")}
res["2_회전구간수"] = rr.kind.value_counts().to_dict()
rr["bin"] = pd.cut(rr.len, [0, 30, 60, 120, 300, 10**6], labels=["<=30", "30-60", "60-120", "120-300", ">300"])
res["2_헹굼회전_길이별_정답률(초가중)"] = {str(k): round(float((g.acc * g.len).sum() / g.len.sum()), 3) for k, g in rr[rr.kind == "헹굼"].groupby("bin", observed=True)}

# 3, 4
data = {}
for f in sorted(glob.glob(os.path.join(HERE, "feats", "*.npz"))):
    z = np.load(f)
    data[os.path.basename(f)[:-4]] = (norm(z["X"]), z["ph"].astype(int))
ids = sorted(data)
perm = list(np.random.RandomState(0).permutation(ids))
pairs = {"헹굼회전 vs 배수": (3, 4), "세탁회전 vs 배수": (2, 4), "헹굼회전 vs 세탁회전": (3, 2), "헹굼회전 vs 급수": (3, 0), "헹굼회전 vs 탈수": (3, 5)}
rng = np.random.RandomState(0)
for name, (a, bb) in pairs.items():
    aucs = []
    for k in range(5):
        te = set(perm[k::5])
        def take(cs):
            X, y = [], []
            for c in cs:
                Xc, ph = data[c]
                s = np.flatnonzero((ph == a) | (ph == bb))
                if len(s) > 400:
                    s = rng.choice(s, 400, replace=False)
                X.append(Xc[s]); y.append(ph[s] == a)
            return np.concatenate(X), np.concatenate(y)
        Xtr, ytr = take([c for c in ids if c not in te])
        Xte, yte = take(te)
        clf = LogisticRegression(max_iter=300, C=0.1, class_weight="balanced").fit(Xtr, ytr)
        aucs.append(roc_auc_score(yte, clf.decision_function(Xte)))
    res.setdefault("3_1초소리만_구분AUC", {})[name] = round(float(np.mean(aucs)), 3)
    print(name, np.round(aucs, 3), flush=True)

lvl = {k: [] for k in ("세탁", "헹굼", "배수", "급수", "탈수")}
for c in ids:
    Xc, ph = data[c]
    for k, v in lvl.items():
        s = ph == P.index(k)
        if s.sum() > 20:
            v.append(float(np.median(Xc[s, 128])))
res["4_소리크기(회차정규화 로그RMS)_중앙값"] = {k: round(float(np.median(v)), 2) for k, v in lvl.items()}
json.dump(res, open(os.path.join(HERE, "rinse_why_result.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False, indent=1))
