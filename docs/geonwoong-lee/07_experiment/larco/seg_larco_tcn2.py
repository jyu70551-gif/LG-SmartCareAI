"""
[프로토콜 8 — 결과 보기 전 고정] 하위 동작 보조 학습 + 긴 문맥 TCN
- 정답/특징/분할/디코더(v3): 프로토콜 6과 동일 (큰 단계 = 30초 이하 정지 흡수, 회차 5겹 perm 시드 0, 기종 빼기).
- 모델 3종 (모두 시드 0, AdamW 1e-3, 30에포크x25배치x16, 클래스 균형 CE, 검증 15% macro-F1로 에포크 선택):
  T0 = 프로토콜 6 TCN 그대로 (팽창 1~32, 수용영역 약 ±2분, 1800초 구간)
  T1 = 긴 문맥 (팽창 1~256, 9층, 수용영역 약 ±8.5분, 3600초 구간)
  T2 = T1 + 보조 출력: (a) 센서 원 7단계를 동작 6종으로 바꾼 하위 동작(짧은 정지 포함), 클래스 균형 CE
       (b) 급수 밸브(water==1)·배수(water==-1)·탈수(spin==1) 이진 BCE. 손실 = 주 + 0.5*(a) + 0.5*(b). 가중치 사전 고정.
- 주 비교: (T2+v3) - (T0+v3) macro-F1, 평가 B, 회차 단위 짝지은 부트스트랩 95% CI 하한 > 0 이면 합격.
- 보조 지표(보고만, CI 포함): 헹굼 재현율, 급수→탈수 비율, 배수→탈수 비율, 맥락별 재현율(헹굼 회전 등).
- T1은 평가 B만(어느 쪽이 효과인지 분리용), 평가 A는 T0·T2만.
"""
import collections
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
from seg_larco_tcn import macro_labels, norm, Block  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
torch.set_num_threads(6)

CFG = {
    "T0": dict(dil=[1, 2, 4, 8, 16, 32], crop=1800, aux=False),
    "T1": dict(dil=[1, 2, 4, 8, 16, 32, 64, 128, 256], crop=3600, aux=False),
    "T2": dict(dil=[1, 2, 4, 8, 16, 32, 64, 128, 256], crop=3600, aux=True),
}


class Net(nn.Module):
    def __init__(self, dil, aux, i=129, c=64):
        super().__init__()
        self.inp = nn.Conv1d(i, c, 5, padding=2)
        self.blocks = nn.Sequential(*[Block(c, d) for d in dil])
        self.out = nn.Conv1d(c, 6, 1)
        self.aux = aux
        if aux:
            self.out_micro = nn.Conv1d(c, 6, 1)
            self.out_bin = nn.Conv1d(c, 3, 1)

    def forward(self, x):
        h = self.blocks(torch.relu(self.inp(x.transpose(1, 2))))
        o = self.out(h).transpose(1, 2)
        if not self.aux:
            return o, None, None
        return o, self.out_micro(h).transpose(1, 2), self.out_bin(h).transpose(1, 2)


def train(tr_ids, data, cfg):
    rng = np.random.RandomState(0)
    ids = list(rng.permutation(tr_ids))
    nv = max(1, int(0.15 * len(ids)))
    va, tr = ids[:nv], ids[nv:]
    Xn = {c: norm(data[c]["X"]) for c in tr_ids}
    ya = {c: L.P7_TO_ACT[data[c]["y"]] for c in tr_ids}
    ym = {c: L.P7_TO_ACT[data[c]["ph"]] for c in tr_ids}
    yb = {c: np.stack([data[c]["water"] == 1, data[c]["water"] == -1, data[c]["spin"] == 1], 1).astype(np.float32) for c in tr_ids}

    def cw(d):
        cnt = np.bincount(np.concatenate([d[c] for c in tr]), minlength=6).astype(np.float32)
        return torch.tensor(cnt.sum() / (6 * np.maximum(cnt, 1)))

    w, wm = cw(ya), cw(ym)
    torch.manual_seed(0)
    net = Net(cfg["dil"], cfg["aux"])
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3)
    best = (-1, None, -1)
    L_ = cfg["crop"]
    for ep in range(30):
        net.train()
        for b in range(25):
            pick = []
            for _ in range(16):
                c = tr[rng.randint(len(tr))]
                s = rng.randint(0, max(1, len(Xn[c]) - L_))
                pick.append((c, s))
            m = min(min(L_, len(Xn[c]) - s) for c, s in pick)
            sl = lambda d: torch.tensor(np.stack([d[c][s:s + m] for c, s in pick]))
            o, om, ob = net(sl(Xn))
            loss = nn.functional.cross_entropy(o.reshape(-1, 6), sl(ya).reshape(-1), weight=w)
            if cfg["aux"]:
                loss = loss + 0.5 * nn.functional.cross_entropy(om.reshape(-1, 6), sl(ym).reshape(-1), weight=wm)
                loss = loss + 0.5 * nn.functional.binary_cross_entropy_with_logits(ob, sl(yb))
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            f1s = []
            for c in va:
                p = net(torch.tensor(Xn[c])[None])[0][0].argmax(1).numpy()
                g = ya[c]
                f = [2 * ((p == k) & (g == k)).sum() / max(1, (p == k).sum() + (g == k).sum()) for k in range(6) if (g == k).any()]
                f1s.append(np.mean(f))
        v = float(np.mean(f1s))
        if v > best[0]:
            best = (v, {k: t.clone() for k, t in net.state_dict().items()}, ep)
    net.load_state_dict(best[1])
    net.eval()
    return net, best[0], best[2]


def decode(args):
    lp, g3, gt7 = args
    a, p = L.viterbi(lp, g3)
    pred = L.to7(a, p)
    r = L.evaluate(pred, gt7)
    r["pred"] = pred.astype(np.int8)
    return r


def run_fold(tr, te, data, pool, models):
    mn, mean, trans, st, mna, meana = L.stats([data[c]["y"] for c in tr])
    g3 = L.grammar_v3(mn, mean, trans, st)
    out = {c: {} for c in te}
    for name in models:
        t0 = time.time()
        net, vf1, ep = train(tr, data, CFG[name])
        with torch.no_grad():
            jobs = [(torch.log_softmax(net(torch.tensor(norm(data[c]["X"]))[None])[0][0], 1).numpy(), g3, data[c]["y"]) for c in te]
        for c, r in zip(te, pool.map(decode, jobs)):
            out[c][name] = r
        print(f"  {name}: 검증F1 {vf1:.3f} (epoch {ep}) {time.time() - t0:.0f}s", flush=True)
    return out


CONTEXTS = ["세탁 회전", "세탁 짧은정지", "급수(첫탈수 전)", "급수(첫탈수 후)", "배수(첫탈수 전)", "배수(첫탈수 후)",
            "헹굼 회전", "헹굼 짧은정지", "탈수", "가열"]


def context_of(ph, y):
    sp = np.where(y == 5)[0]
    fs = sp[0] if len(sp) else len(y)
    after = np.arange(len(y)) >= fs
    ctx = np.full(len(y), -1)
    ctx[ph == 2] = 0
    ctx[(ph == 6) & (y == 2)] = 1
    ctx[(ph == 0) & ~after] = 2
    ctx[(ph == 0) & after] = 3
    ctx[(ph == 4) & ~after] = 4
    ctx[(ph == 4) & after] = 5
    ctx[ph == 3] = 6
    ctx[(ph == 6) & (y == 3)] = 7
    ctx[ph == 5] = 8
    ctx[ph == 1] = 9
    return ctx


def per_cycle_metrics(r, data, c):
    pred, y = r["pred"], data[c]["y"]
    ctx = context_of(data[c]["ph"], y)
    m = {"macro_f1": r["macro_f1"], "acc": r["acc"]}
    for name, k in [("헹굼재현율", 3), ("급수재현율", 0), ("배수재현율", 4)]:
        m[name] = float((pred[y == k] == k).mean()) if (y == k).any() else np.nan
    m["급수→탈수"] = float((pred[y == 0] == 5).mean()) if (y == 0).any() else np.nan
    m["배수→탈수"] = float((pred[y == 4] == 5).mean()) if (y == 4).any() else np.nan
    for i, nm in enumerate(CONTEXTS):
        sel = ctx == i
        m["맥락:" + nm] = (int((pred[sel] == y[sel]).sum()), int(sel.sum()))
    return m


def boot(d):
    d = np.asarray([v for v in d if not np.isnan(v)], float)
    bs = [d[np.random.RandomState(i).randint(0, len(d), len(d))].mean() for i in range(2000)]
    return [round(float(d.mean()), 4), [round(float(v), 4) for v in np.percentile(bs, [2.5, 97.5])]]


def summarize(res, data, models, label):
    met = {c: {m: per_cycle_metrics(res[c][m], data, c) for m in models} for c in res}
    out = {}
    for m in models:
        o = {}
        for k in ["macro_f1", "acc", "헹굼재현율", "급수재현율", "배수재현율", "급수→탈수", "배수→탈수"]:
            o[k] = round(float(np.nanmean([met[c][m][k] for c in met])), 4)
        cm = sum(res[c][m]["cm"] for c in res)
        o["recall"] = {L.PH7[k]: round(float(cm[k, k] / max(1, cm[k].sum())), 3) for k in range(7)}
        for nm in CONTEXTS:
            a = np.array([met[c][m]["맥락:" + nm] for c in met])
            o["맥락:" + nm] = [round(float(a[:, 0].sum() / max(1, a[:, 1].sum())), 3), int(a[:, 1].sum())]
        out[m] = o
    for a in models:
        if a == "T0":
            continue
        for k in ["macro_f1", "헹굼재현율", "급수→탈수", "배수→탈수"]:
            out[f"{a}-T0 {k}"] = boot([met[c][a][k] - met[c]["T0"][k] for c in met])
    print(label, json.dumps({m: {k: out[m][k] for k in ["macro_f1", "acc", "헹굼재현율", "급수→탈수", "배수→탈수"]} for m in models}, ensure_ascii=False), flush=True)
    print(label, json.dumps({k: v for k, v in out.items() if "-T0" in k}, ensure_ascii=False), flush=True)
    return out


if __name__ == "__main__":
    data = {}
    for f in sorted(glob.glob(os.path.join(HERE, "feats", "*.npz"))):
        z = np.load(f)
        ph = z["ph"].astype(int)
        data[os.path.basename(f)[:-4]] = dict(X=z["X"], ph=ph, y=macro_labels(ph), water=z["water"].astype(int), spin=z["spin"].astype(int))
    ids = sorted(data)
    result = {}
    os.makedirs(os.path.join(HERE, "pred8"), exist_ok=True)
    with Pool(7) as pool:
        perm = list(np.random.RandomState(0).permutation(ids))
        resB = {}
        for k in range(5):
            te = perm[k::5]
            tr = [c for c in ids if c not in te]
            resB.update(run_fold(tr, te, data, pool, ["T0", "T1", "T2"]))
            print("B fold", k, flush=True)
        for c in resB:
            np.savez_compressed(os.path.join(HERE, "pred8", c + ".npz"), gt=data[c]["y"].astype(np.int8), ph=data[c]["ph"].astype(np.int8),
                                **{m: resB[c][m]["pred"] for m in resB[c]})
        result["B_회차5겹"] = summarize(resB, data, ["T0", "T1", "T2"], "B")
        json.dump(result, open(os.path.join(HERE, "larco_tcn2_result.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        resA = {}
        for mch in sorted({L.machine(c) for c in ids}):
            te = [c for c in ids if L.machine(c) == mch]
            tr = [c for c in ids if L.machine(c) != mch]
            r = run_fold(tr, te, data, pool, ["T0", "T2"])
            resA.update(r)
            result[f"A_{mch}"] = summarize(r, data, ["T0", "T2"], f"A[{mch}]")
        result["A_전체"] = summarize(resA, data, ["T0", "T2"], "A[전체]")
    json.dump(result, open(os.path.join(HERE, "larco_tcn2_result.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("ALLDONE")
