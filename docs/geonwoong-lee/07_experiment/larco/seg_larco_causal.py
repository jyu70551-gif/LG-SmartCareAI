"""
[프로토콜 13 — 결과 보기 전 고정] 실시간(지금까지 들은 소리만) 방식 측정
- 측정이 목적이라 합격선 없음. 채택 모델 E(오프라인)와의 차이를 CI로 보고한다.
- 정규화(인과): 특징별 누적 평균·표준편차. 시작 불안정을 막으려고 학습 회차 전체의 평균·표준편차를 '가상 관측 60초'로 미리 넣음
  (학습 회차에서만 계산 → 미래·시험 정보 없음).
- 모델(인과): T1·U1과 같은 구조·설정이되 합성곱을 왼쪽(과거)만 보게 바꿈(수용영역 과거 약 17분). CT1(비틀기 없음), CU1(비틀기 U1),
  CE = 두 로그확률 평균. 학습 설정(30에포크, 시드 0, 3600초 구간, 검증 15%)은 프로토콜 9와 동일.
- 디코딩(인과): 문법 v3 상태에서 최대곱 전진만 하고, 지연 L초: 시각 t의 답 = 시각 t+L까지의 최선 경로를 L초 되짚은 상태.
  L = 0 / 10(주 지표, GATE-01 여유 ±10초와 같음) / 60.
- 비교 대상: 오프라인 E(프로토콜 11 로그확률 logits11 재사용, 같은 분할).
- 지표: 동작 정확도, 큰 기간 정확도, 급수→탈수(G.act_metrics). 평가 A·B 모두.
"""
import glob
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seg_larco as L  # noqa: E402
import seg_larco_adapt as A  # noqa: E402
import seg_larco_aug2 as G  # noqa: E402
import seg_larco_tcn2 as P  # noqa: E402
from seg_larco_tcn import macro_labels  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
torch.set_num_threads(6)
DIL = [1, 2, 4, 8, 16, 32, 64, 128, 256]
LAGS = [0, 10, 60]
PRIOR_N = 60.0


def causal_norm(X, mu, sd):
    X = X.astype(np.float64)
    n = PRIOR_N + np.arange(1, len(X) + 1)[:, None]
    s1 = PRIOR_N * mu + np.cumsum(X, 0)
    s2 = PRIOR_N * (sd ** 2 + mu ** 2) + np.cumsum(X ** 2, 0)
    m = s1 / n
    v = np.maximum(s2 / n - m ** 2, 1e-8)
    return ((X - m) / (np.sqrt(v) + 1e-6)).astype(np.float32)


class CBlock(nn.Module):
    def __init__(self, c, d):
        super().__init__()
        self.d = d
        self.c1 = nn.Conv1d(c, c, 3, dilation=d)
        self.c2 = nn.Conv1d(c, c, 1)
        self.bn = nn.BatchNorm1d(c)
        self.dp = nn.Dropout(0.2)

    def forward(self, x):
        h = self.c1(nn.functional.pad(x, (2 * self.d, 0)))
        return x + self.dp(self.c2(torch.relu(self.bn(h))))


class CNet(nn.Module):
    def __init__(self, i=129, c=64):
        super().__init__()
        self.inp = nn.Conv1d(i, c, 5)
        self.blocks = nn.Sequential(*[CBlock(c, d) for d in DIL])
        self.out = nn.Conv1d(c, 6, 1)

    def forward(self, x):
        h = self.inp(nn.functional.pad(x.transpose(1, 2), (4, 0)))
        return self.out(self.blocks(torch.relu(h))).transpose(1, 2)


def train(tr_ids, data, aug, mu, sd):
    rng = np.random.RandomState(0)
    ids = list(rng.permutation(tr_ids))
    nv = max(1, int(0.15 * len(ids)))
    va, tr = ids[:nv], ids[nv:]
    Xn = {c: causal_norm(data[c]["X"], mu, sd) for c in tr_ids}
    ya = {c: L.P7_TO_ACT[data[c]["y"]] for c in tr_ids}
    w = A.class_w([ya[c] for c in tr])
    torch.manual_seed(0)
    net = CNet()
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3)
    best = (-1, None, -1)
    for ep in range(30):
        net.train()
        for b in range(25):
            xs, ys = A.batch_from(tr, Xn, ya, 16, rng, aug)
            m = min(len(v) for v in xs)
            x = torch.tensor(np.stack([v[:m] for v in xs]))
            y = torch.tensor(np.stack([v[:m] for v in ys]))
            loss = nn.functional.cross_entropy(net(x).reshape(-1, 6), y.reshape(-1), weight=w)
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = float(np.mean([A.macro_f1(net(torch.tensor(Xn[c])[None])[0].argmax(1).numpy(), ya[c], 6) for c in va]))
        if v > best[0]:
            best = (v, {k: t.clone() for k, t in net.state_dict().items()}, ep)
    net.load_state_dict(best[1])
    net.eval()
    return net, best[0], best[2]


def online_decode(args):
    E, hmm, lags = args
    typ, pha, pi, pl, start = hmm
    T, n = len(E), len(typ)
    d = start + E[0, typ]
    bp = np.zeros((T, n), np.int32)
    ar = np.arange(n)
    best = np.zeros(T, np.int64)
    best[0] = int(d.argmax())
    for t in range(1, T):
        cand = d[pi] + pl
        k = cand.argmax(1)
        bp[t] = pi[ar, k]
        d = cand[ar, k] + E[t, typ]
        best[t] = int(d.argmax())
    out = {}
    for lag in lags:
        st = np.zeros(T, np.int64)
        for t in range(T):
            tt = min(T - 1, t + lag)
            s = best[tt]
            for u in range(tt, t, -1):
                s = bp[u, s]
            st[t] = s
        out[lag] = L.to7(typ[st], pha[st]).astype(np.int8)
    return out


def offline_decode(args):
    E, hmm = args
    a, p = L.viterbi(E, hmm)
    return L.to7(a, p).astype(np.int8)


if __name__ == "__main__":
    data = {}
    for f in sorted(glob.glob(os.path.join(HERE, "feats", "*.npz"))):
        z = np.load(f)
        ph = z["ph"].astype(int)
        data[os.path.basename(f)[:-4]] = dict(X=z["X"], ph=ph, y=macro_labels(ph))
    ids = sorted(data)
    machines = sorted({L.machine(c) for c in ids})
    perm = list(np.random.RandomState(0).permutation(ids))
    SPL = {"A": [([c for c in ids if L.machine(c) != m], [c for c in ids if L.machine(c) == m]) for m in machines],
           "B": [([c for c in ids if c not in perm[k::5]], perm[k::5]) for k in range(5)]}
    os.makedirs(os.path.join(HERE, "pred13"), exist_ok=True)
    res = {}
    names = ["E_offline"] + [f"CE_lag{l}" for l in LAGS] + [f"CT1_lag{l}" for l in LAGS]
    with Pool(7) as pool:
        for ev in ("A", "B"):
            pr = {m: {} for m in names}
            for k, (tr, te) in enumerate(SPL[ev]):
                mn, mean, trans, st, _, _ = L.stats([data[c]["y"] for c in tr])
                g3 = L.grammar_v3(mn, mean, trans, st)
                allX = np.concatenate([data[c]["X"] for c in tr]).astype(np.float64)
                mu, sd = allX.mean(0), allX.std(0)
                lp = {}
                for name, aug in (("CT1", False), ("CU1", True)):
                    t0 = time.time()
                    net, vf, ep = train(tr, data, aug, mu, sd)
                    with torch.no_grad():
                        lp[name] = [torch.log_softmax(net(torch.tensor(causal_norm(data[c]["X"], mu, sd))[None])[0], 1).numpy() for c in te]
                    print(f"  [{ev}{k}] {name} 검증F1 {vf:.3f} ep{ep} {time.time() - t0:.0f}s", flush=True)
                lp["CE"] = [0.5 * (a + b) for a, b in zip(lp["CT1"], lp["CU1"])]
                for name in ("CE", "CT1"):
                    outs = pool.map(online_decode, [(l, g3, LAGS) for l in lp[name]])
                    for c, o in zip(te, outs):
                        for lag in LAGS:
                            pr[f"{name}_lag{lag}"][c] = o[lag].astype(int)
                lt = [np.load(os.path.join(HERE, "logits11", f"{ev}{k}_{c}.npz")) for c in te]
                eo = pool.map(offline_decode, [(0.5 * (z["T1"].astype(np.float32) + z["U1"].astype(np.float32)), g3) for z in lt])
                for c, o in zip(te, eo):
                    pr["E_offline"][c] = o.astype(int)
                for c in te:
                    np.savez_compressed(os.path.join(HERE, "pred13", f"{ev}_{c}.npz"), gt=data[c]["y"].astype(np.int8),
                                        **{m.replace("_", "-"): pr[m][c].astype(np.int8) for m in names})
                print(ev, "fold", k, flush=True)
            S = G.summarize({("T1" if m == "E_offline" else m): v for m, v in pr.items()}, data,
                            ["T1"] + [m for m in names if m != "E_offline"])
            S = {("E_offline" if k == "T1" else k.replace("-T1 ", "-E_offline ")): v for k, v in S.items()}
            res[ev] = S
            print(ev, json.dumps(S, ensure_ascii=False), flush=True)
            json.dump(res, open(os.path.join(HERE, "causal_result.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("ALLDONE")
