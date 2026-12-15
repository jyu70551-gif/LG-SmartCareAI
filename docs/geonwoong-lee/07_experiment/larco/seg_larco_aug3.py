"""
[프로토콜 12 — 결과 보기 전 고정] 급수→탈수 혼동 원인 비틀기 찾기 + 고친 모델 합치기
1단계 (평가 A): U1에서 남은 비틀기 하나씩 뺀 2종. V_noContrast = 대역별 대비 배율 뺌 / V_noMask = 대역 가리기 뺌.
   비교: T1·U1 은 pred9A 재사용.
   후보 조건: A 전체 급수→탈수(초 합산) ≤ T1 + 0.03 그리고 동작 정확도 ≥ T1 + 0.05. 후보 중 동작 정확도 최고를 U1' 로 선택. 없으면 종료.
2단계: U1' 를 평가 A·B 에서 학습(B는 같은 5겹), E' = 0.5*(T1 + U1') 로그확률 평균(T1 로그확률은 logits11 재사용) → v3.
   E(프로토콜 11)와 비교. E' 채택 조건(모두):
   A: (E'-E) 급수→탈수 CI 상한 < 0, (E'-E) 동작 정확도 CI 하한 > -0.01
   B: (E'-E) 동작 정확도 CI 하한 > -0.01, (E'-E) 급수→탈수 CI 상한 < 0.01
"""
import glob
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import torch
from scipy.ndimage import uniform_filter1d

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seg_larco as L  # noqa: E402
import seg_larco_adapt as A  # noqa: E402
import seg_larco_aug2 as G  # noqa: E402
import seg_larco_tcn2 as P  # noqa: E402
from seg_larco_tcn import macro_labels  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
_orig = A.augment


def make_aug(contrast=True, mask=True):
    def aug(x, rng):
        x = x.copy()
        k = rng.randint(-3, 4)
        if k:
            for a, b in ((0, 64), (64, 128)):
                x[:, a:b] = np.roll(x[:, a:b], k, axis=1)
                if k > 0:
                    x[:, a:a + k] = x[:, a + k:a + k + 1]
                else:
                    x[:, b + k:b] = x[:, b + k - 1:b + k]
        g = np.exp(uniform_filter1d(rng.normal(0, 0.3, 64), 8, mode="nearest")).astype(np.float32)
        if contrast:
            x[:, :64] *= g
            x[:, 64:128] *= g
        w = rng.randint(1, 9)
        s = rng.randint(0, 64 - w)
        if mask:
            x[:, s:s + w] = 0
            x[:, 64 + s:64 + s + w] = 0
        x[:, 128] *= np.float32(np.exp(rng.normal(0, 0.3)))
        return x
    return aug


VAR = {"V_noContrast": make_aug(False, True), "V_noMask": make_aug(True, False)}


def train_lp(tr, te, data, aug):
    A.augment = aug
    try:
        net, vf, ep, *_ = A.train_source(tr, data, True)
    finally:
        A.augment = _orig
    with torch.no_grad():
        lps = [torch.log_softmax(net(torch.tensor(A.norm(data[c]["X"]))[None])[0][0], 1).numpy() for c in te]
    return lps, vf, ep


def grammar(tr, data):
    mn, mean, trans, st, _, _ = L.stats([data[c]["y"] for c in tr])
    return L.grammar_v3(mn, mean, trans, st)


def decode_all(pool, lps, te, g3, data):
    rs = pool.map(P.decode, [(l, g3, data[c]["y"]) for l, c in zip(lps, te)])
    return {c: r["pred"].astype(int) for c, r in zip(te, rs)}


if __name__ == "__main__":
    data = {}
    for f in sorted(glob.glob(os.path.join(HERE, "feats", "*.npz"))):
        z = np.load(f)
        ph = z["ph"].astype(int)
        data[os.path.basename(f)[:-4]] = dict(X=z["X"], ph=ph, y=macro_labels(ph))
    ids = sorted(data)
    machines = sorted({L.machine(c) for c in ids})
    splitsA = [([c for c in ids if L.machine(c) != m], [c for c in ids if L.machine(c) == m]) for m in machines]
    perm = list(np.random.RandomState(0).permutation(ids))
    splitsB = [([c for c in ids if c not in perm[k::5]], perm[k::5]) for k in range(5)]
    res = {}
    with Pool(7) as pool:
        predA = {"T1": {}, "U1": {}, **{v: {} for v in VAR}}
        for f in glob.glob(os.path.join(HERE, "pred9A", "*.npz")):
            z = np.load(f)
            c = os.path.basename(f)[:-4]
            predA["T1"][c], predA["U1"][c] = z["T1"].astype(int), z["U1"].astype(int)
        lpA = {v: {} for v in VAR}
        for k, (tr, te) in enumerate(splitsA):
            g3 = grammar(tr, data)
            for v, aug in VAR.items():
                t0 = time.time()
                lps, vf, ep = train_lp(tr, te, data, aug)
                lpA[v].update(dict(zip(te, lps)))
                predA[v].update(decode_all(pool, lps, te, g3, data))
                print(f"  [A{k}] {v} 검증F1 {vf:.3f} ep{ep} {time.time() - t0:.0f}s", flush=True)
        S1 = G.summarize(predA, data, ["T1", "U1", *VAR])
        res["1단계_평가A"] = S1
        print("A", json.dumps(S1, ensure_ascii=False), flush=True)
        t1 = S1["T1"]
        cand = [v for v in VAR if S1[v]["w2s_pooled"] <= t1["w2s_pooled"] + 0.03 and S1[v]["act_acc"] >= t1["act_acc"] + 0.05]
        pick = max(cand, key=lambda v: S1[v]["act_acc"]) if cand else None
        res["선택"] = pick
        print("선택", pick, flush=True)
        json.dump(res, open(os.path.join(HERE, "aug3_result.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        if pick:
            for ev, splits in (("A", splitsA), ("B", splitsB)):
                pr = {"T1": {}, "E": {}, "E'": {}}
                for k, (tr, te) in enumerate(splits):
                    g3 = grammar(tr, data)
                    lt = [np.load(os.path.join(HERE, "logits11", f"{ev}{k}_{c}.npz")) for c in te]
                    T1 = [z["T1"].astype(np.float32) for z in lt]
                    U1 = [z["U1"].astype(np.float32) for z in lt]
                    if ev == "A":
                        U1p = [lpA[pick][c] for c in te]
                    else:
                        t0 = time.time()
                        U1p, vf, ep = train_lp(tr, te, data, VAR[pick])
                        print(f"  [B{k}] {pick} 검증F1 {vf:.3f} ep{ep} {time.time() - t0:.0f}s", flush=True)
                    pr["T1"].update(decode_all(pool, T1, te, g3, data))
                    pr["E"].update(decode_all(pool, [0.5 * (a + b) for a, b in zip(T1, U1)], te, g3, data))
                    pr["E'"].update(decode_all(pool, [0.5 * (a + b) for a, b in zip(T1, U1p)], te, g3, data))
                S = G.summarize(pr, data, ["T1", "E", "E'"])
                met = {m: {c: G.act_metrics(pr[m][c], data[c]["y"]) for c in pr[m]} for m in ("E", "E'")}
                S["E'-E act_acc"] = A.boot([met["E'"][c]["act_acc"] - met["E"][c]["act_acc"] for c in met["E"]])
                S["E'-E 급수→탈수"] = A.boot([met["E'"][c]["w2s"] - met["E"][c]["w2s"] for c in met["E"] if not np.isnan(met["E"][c]["w2s"])])
                res[f"2단계_평가{ev}"] = S
                print(ev, json.dumps(S, ensure_ascii=False), flush=True)
            a, b = res["2단계_평가A"], res["2단계_평가B"]
            res["채택"] = bool(a["E'-E 급수→탈수"][1][1] < 0 and a["E'-E act_acc"][1][0] > -0.01
                             and b["E'-E act_acc"][1][0] > -0.01 and b["E'-E 급수→탈수"][1][1] < 0.01)
            print("채택", res["채택"], flush=True)
    json.dump(res, open(os.path.join(HERE, "aug3_result.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("ALLDONE")
