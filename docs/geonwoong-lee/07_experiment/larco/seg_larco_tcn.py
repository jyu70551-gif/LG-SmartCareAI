"""
[프로토콜 6 — 결과 보기 전 고정]
- 큰 단계 정답: 센서 7단계에서 30초 이하 '정지'는 앞 단계(맨 앞이면 뒤 단계)에 붙임.
  근거: 정지 구간 99%가 25초 이하, 세탁 사이 정지 중앙값 9초·p99 12초(드럼 회전/휴지 리듬). 긴 정지만 남김.
- 모델: TCN(1초 특징, 회차별 중앙값 정규화, 팽창 합성곱 6층, 수용영역 약 ±2분, 비인과), 동작 6종 출력.
  1800초 무작위 구간, 배치 16, AdamW 1e-3, 클래스 균형 CE, 30에포크(에포크당 400구간).
  학습 회차의 15%를 검증으로 떼어 macro-F1로 에포크 선택. 시드 0.
- 기준선: 프로토콜 5의 선형 분류(같은 큰 단계 정답으로 다시 학습).
- 디코더: raw / free / v3 (프로토콜 5와 동일 구현).
- 평가 B: 회차 5겹(프로토콜 5와 같은 분할), 평가 A: 기종 빼기.
- 합격: (TCN+v3) - (선형+v3) macro-F1 회차 단위 짝지은 부트스트랩 95% CI 하한 > 0 (평가 B 기준, A는 보고만).
"""
import collections
import glob
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seg_larco as L  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
torch.set_num_threads(6)


def macro_labels(ph, max_stop=30):
    y = ph.copy()
    rs = L.runs(y)
    for k, (t, s, e) in enumerate(rs):
        if t == 6 and e - s <= max_stop:
            if k > 0:
                y[s:e] = y[rs[k - 1][1]] if y[rs[k - 1][1]] != 6 else y[s - 1]
            elif k + 1 < len(rs):
                y[s:e] = rs[k + 1][0]
    return y


def norm(X):
    return ((X - np.median(X, 0)) / (X.std(0) + 1e-6)).astype(np.float32)


class Block(nn.Module):
    def __init__(self, c, d):
        super().__init__()
        self.c1 = nn.Conv1d(c, c, 3, padding=d, dilation=d)
        self.c2 = nn.Conv1d(c, c, 1)
        self.bn = nn.BatchNorm1d(c)
        self.dp = nn.Dropout(0.2)

    def forward(self, x):
        return x + self.dp(self.c2(torch.relu(self.bn(self.c1(x)))))


class TCN(nn.Module):
    def __init__(self, i=129, c=64, n=6):
        super().__init__()
        self.inp = nn.Conv1d(i, c, 5, padding=2)
        self.blocks = nn.Sequential(*[Block(c, d) for d in [1, 2, 4, 8, 16, 32]])
        self.out = nn.Conv1d(c, n, 1)

    def forward(self, x):  # x [B, T, F]
        return self.out(self.blocks(torch.relu(self.inp(x.transpose(1, 2))))).transpose(1, 2)


def train_tcn(tr_ids, data):
    rng = np.random.RandomState(0)
    ids = list(rng.permutation(tr_ids))
    nv = max(1, int(0.15 * len(ids)))
    va, tr = ids[:nv], ids[nv:]
    Xn = {c: norm(data[c][0]) for c in tr_ids}
    ya = {c: L.P7_TO_ACT[data[c][1]] for c in tr_ids}
    cnt = np.bincount(np.concatenate([ya[c] for c in tr]), minlength=6).astype(np.float32)
    w = torch.tensor(cnt.sum() / (6 * np.maximum(cnt, 1)))
    torch.manual_seed(0)
    net = TCN()
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3)
    best = (-1, None)
    for ep in range(30):
        net.train()
        for b in range(25):
            xs, ys = [], []
            for _ in range(16):
                c = tr[rng.randint(len(tr))]
                T = len(Xn[c])
                s = rng.randint(0, max(1, T - 1800))
                xs.append(Xn[c][s:s + 1800])
                ys.append(ya[c][s:s + 1800])
            m = min(len(x) for x in xs)
            x = torch.tensor(np.stack([v[:m] for v in xs]))
            y = torch.tensor(np.stack([v[:m] for v in ys]))
            loss = nn.functional.cross_entropy(net(x).reshape(-1, 6), y.reshape(-1), weight=w)
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            f1s = []
            for c in va:
                p = net(torch.tensor(Xn[c])[None])[0].argmax(1).numpy()
                g = ya[c]
                f = [2 * ((p == k) & (g == k)).sum() / max(1, (p == k).sum() + (g == k).sum()) for k in range(6) if (g == k).any()]
                f1s.append(np.mean(f))
        v = float(np.mean(f1s))
        if v > best[0]:
            best = (v, {k: t.clone() for k, t in net.state_dict().items()}, ep)
    net.load_state_dict(best[1])
    net.eval()
    return net, best[0], best[2]


def decode_tcn(lp, g3, fr, gt7):
    return L.decode_one((lp, None, g3, fr, gt7))


def run_fold(tr, te, data, pool):
    mn, mean, trans, st, mna, meana = L.stats([data[c][1] for c in tr])
    g3 = L.grammar_v3(mn, mean, trans, st)
    fr = L.free_hmm(mna, meana)
    # 선형 기준선
    Xs = [L.featurize(data[c][0])[::5] for c in tr]
    ys = [L.P7_TO_ACT[data[c][1]][::5] for c in tr]
    clf = L.Clf().fit(np.concatenate(Xs), np.concatenate(ys))
    jl = [(clf.logpost(L.featurize(data[c][0])), None, g3, fr, data[c][1]) for c in te]
    # TCN
    net, vf1, ep = train_tcn(tr, data)
    with torch.no_grad():
        jt = [(torch.log_softmax(net(torch.tensor(norm(data[c][0]))[None])[0], 1).numpy(), None, g3, fr, data[c][1]) for c in te]
    rl = pool.map(L.decode_one, jl)
    rt = pool.map(L.decode_one, jt)
    print(f"  fold: 검증F1 {vf1:.3f} (epoch {ep})", flush=True)
    return {c: {"lin": a, "tcn": b} for c, a, b in zip(te, rl, rt)}


def summarize(res, label):
    out = {}
    for mod in ["lin", "tcn"]:
        for m in ["raw", "free", "v3"]:
            cm = sum(r[mod][m]["cm"] for r in res.values())
            out[f"{mod}+{m}"] = dict(
                acc=round(float(np.mean([r[mod][m]["acc"] for r in res.values()])), 4),
                macro_f1=round(float(np.mean([r[mod][m]["macro_f1"] for r in res.values()])), 4),
                recall={L.PH7[c]: round(float(cm[c, c] / max(1, cm[c].sum())), 3) for c in range(7)},
                water_precision=round(float(cm[0, 0] / max(1, cm[:, 0].sum())), 3),
                water_as_spin=int(cm[0, 5]), spin_as_water=int(cm[5, 0]),
                seg_ratio=round(float(np.mean([r[mod][m]["n_seg"] / r[mod][m]["n_seg_gt"] for r in res.values()])), 2))
    for a, b in [(("tcn", "v3"), ("lin", "v3")), (("tcn", "v3"), ("tcn", "raw")), (("tcn", "v3"), ("tcn", "free"))]:
        d = np.array([res[c][a[0]][a[1]]["macro_f1"] - res[c][b[0]][b[1]]["macro_f1"] for c in res])
        bs = [d[np.random.RandomState(i).randint(0, len(d), len(d))].mean() for i in range(2000)]
        out[f"{a[0]}+{a[1]} - {b[0]}+{b[1]}"] = [round(float(d.mean()), 4), [round(float(v), 4) for v in np.percentile(bs, [2.5, 97.5])]]
    print(label, json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk in ("acc", "macro_f1")}) for k, v in out.items()}, ensure_ascii=False), flush=True)
    return out


if __name__ == "__main__":
    data = {}
    for f in sorted(glob.glob(os.path.join(HERE, "feats", "*.npz"))):
        z = np.load(f)
        data[os.path.basename(f)[:-4]] = (z["X"], macro_labels(z["ph"].astype(int)))
    ids = sorted(data)
    c7 = collections.Counter(np.concatenate([data[c][1] for c in ids]).tolist())
    print("큰 단계 분포", {L.PH7[k]: round(v / sum(c7.values()) * 100, 1) for k, v in sorted(c7.items())}, flush=True)
    result = {}
    with Pool(7) as pool:
        perm = list(np.random.RandomState(0).permutation(ids))
        resB = {}
        for k in range(5):
            te = perm[k::5]
            tr = [c for c in ids if c not in te]
            resB.update(run_fold(tr, te, data, pool))
            print("B fold", k, flush=True)
        result["B_회차5겹"] = summarize(resB, "B")
        resA = {}
        for m in sorted({L.machine(c) for c in ids}):
            te = [c for c in ids if L.machine(c) == m]
            tr = [c for c in ids if L.machine(c) != m]
            r = run_fold(tr, te, data, pool)
            resA.update(r)
            result[f"A_{m}"] = summarize(r, f"A[{m}]")
        result["A_전체"] = summarize(resA, "A[전체]")
    json.dump(result, open(os.path.join(HERE, "larco_tcn_result.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("ALLDONE")
