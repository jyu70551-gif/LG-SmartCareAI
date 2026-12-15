"""
[프로토콜 10 — 결과 보기 전 고정] 특징 비틀기(U1) 원인 분리 + 확인
1단계 (평가 A, 기종 빼기): U1에서 비틀기 하나씩 뺀 2종을 학습. 나머지 설정은 프로토콜 9 U1과 동일.
   V_noShift = 멜 대역 이동 뺌 / V_noGain = 소리크기 특징 배율 뺌
   비교 대상 T1·U1 은 프로토콜 9의 평가 A 예측(pred9A)을 그대로 사용.
   선택 규칙: {U1, V_noShift, V_noGain} 중 평가 A 전체 '급수→탈수'(초 합산) ≤ T1 값 + 0.03 인 것 가운데 동작 정확도(회차 평균) 최고.
             해당 없으면 동작 정확도 ≥ T1 + 0.05 인 것 가운데 급수→탈수 최저. 그것도 없으면 채택 없음(T1 유지).
2단계 (평가 B, 회차 5겹, 프로토콜 8과 같은 분할): 선택된 모델 학습, T1 은 프로토콜 8 평가 B 예측(pred8의 T1) 재사용.
   채택 조건: (선택-T1) 동작 정확도 CI 하한 > -0.01 그리고 (선택-T1) 급수→탈수(회차 평균) CI 상한 < 0.03.
"""
import glob
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seg_larco as L  # noqa: E402
import seg_larco_adapt as A  # noqa: E402
from seg_larco_tcn import macro_labels  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ACT = ["급수", "가열", "회전", "배수", "탈수", "정지"]
_orig_aug = A.augment


def make_aug(shift=True, gain=True):
    def aug(x, rng):
        x = x.copy()
        k = rng.randint(-3, 4)  # 난수 소비 순서는 U1과 같게 유지
        if shift and k:
            for a, b in ((0, 64), (64, 128)):
                x[:, a:b] = np.roll(x[:, a:b], k, axis=1)
                if k > 0:
                    x[:, a:a + k] = x[:, a + k:a + k + 1]
                else:
                    x[:, b + k:b] = x[:, b + k - 1:b + k]
        from scipy.ndimage import uniform_filter1d
        g = np.exp(uniform_filter1d(rng.normal(0, 0.3, 64), 8, mode="nearest")).astype(np.float32)
        x[:, :64] *= g
        x[:, 64:128] *= g
        w = rng.randint(1, 9)
        s = rng.randint(0, 64 - w)
        x[:, s:s + w] = 0
        x[:, 64 + s:64 + s + w] = 0
        r = np.float32(np.exp(rng.normal(0, 0.3)))
        if gain:
            x[:, 128] *= r
        return x
    return aug


VARIANTS = {"U1": make_aug(True, True), "V_noShift": make_aug(False, True), "V_noGain": make_aug(True, False)}


def act_metrics(pred7, gt7):
    pa, ga = L.P7_TO_ACT[pred7], L.P7_TO_ACT[gt7]
    w = ga == 0
    return dict(act_acc=float((pa == ga).mean()), act_f1=A.macro_f1(pa, ga, 6),
                w2s=float((pa[w] == 4).mean()) if w.any() else np.nan, w2s_n=(int((pa[w] == 4).sum()), int(w.sum())),
                period_acc=float((A.period(pred7) == A.period(gt7)).mean()))


def train_variant(tr, data, name):
    A.augment = VARIANTS[name]
    try:
        return A.train_source(tr, data, True)
    finally:
        A.augment = _orig_aug


def fold_preds(tr, te, data, pool, name):
    mn, mean, trans, st, _, _ = L.stats([data[c]["y"] for c in tr])
    g3 = L.grammar_v3(mn, mean, trans, st)
    t0 = time.time()
    net, vf, ep, *_ = train_variant(tr, data, name)
    _, rs = A.infer(net, [data[c]["X"] for c in te], g3, pool, [data[c]["y"] for c in te])
    print(f"  {name} 검증F1 {vf:.3f} ep{ep} {time.time() - t0:.0f}s", flush=True)
    return {c: r["pred"] for c, r in zip(te, rs)}


def summarize(preds, data, names):
    met = {m: {c: act_metrics(preds[m][c], data[c]["y"]) for c in preds[m]} for m in names}
    S = {}
    for m in names:
        cs = list(met[m])
        n = np.array([met[m][c]["w2s_n"] for c in cs])
        S[m] = dict(act_acc=round(float(np.mean([met[m][c]["act_acc"] for c in cs])), 4),
                    act_f1=round(float(np.mean([met[m][c]["act_f1"] for c in cs])), 4),
                    period_acc=round(float(np.mean([met[m][c]["period_acc"] for c in cs])), 4),
                    w2s_pooled=round(float(n[:, 0].sum() / n[:, 1].sum()), 4))
    for m in names[1:]:
        cs = [c for c in met[m] if c in met["T1"]]
        S[f"{m}-T1 act_acc"] = A.boot([met[m][c]["act_acc"] - met["T1"][c]["act_acc"] for c in cs])
        d = [met[m][c]["w2s"] - met["T1"][c]["w2s"] for c in cs if not np.isnan(met[m][c]["w2s"])]
        S[f"{m}-T1 급수→탈수"] = A.boot(d)
    return S


if __name__ == "__main__":
    data = {}
    for f in sorted(glob.glob(os.path.join(HERE, "feats", "*.npz"))):
        z = np.load(f)
        ph = z["ph"].astype(int)
        data[os.path.basename(f)[:-4]] = dict(X=z["X"], ph=ph, y=macro_labels(ph))
    ids = sorted(data)
    res = {}
    with Pool(7) as pool:
        # 1단계
        predA = {"T1": {}, "U1": {}, "V_noShift": {}, "V_noGain": {}}
        for f in glob.glob(os.path.join(HERE, "pred9A", "*.npz")):
            z = np.load(f)
            c = os.path.basename(f)[:-4]
            predA["T1"][c] = z["T1"].astype(int)
            predA["U1"][c] = z["U1"].astype(int)
        for mch in sorted({L.machine(c) for c in ids}):
            te = [c for c in ids if L.machine(c) == mch]
            tr = [c for c in ids if L.machine(c) != mch]
            for name in ["V_noShift", "V_noGain"]:
                predA[name].update(fold_preds(tr, te, data, pool, name))
            print("A", mch, flush=True)
        SA = summarize(predA, data, ["T1", "U1", "V_noShift", "V_noGain"])
        res["1단계_평가A"] = SA
        print("A", json.dumps(SA, ensure_ascii=False), flush=True)
        t1 = SA["T1"]
        cand = [m for m in ["U1", "V_noShift", "V_noGain"] if SA[m]["w2s_pooled"] <= t1["w2s_pooled"] + 0.03]
        if cand:
            pick = max(cand, key=lambda m: SA[m]["act_acc"])
        else:
            cand = [m for m in ["U1", "V_noShift", "V_noGain"] if SA[m]["act_acc"] >= t1["act_acc"] + 0.05]
            pick = min(cand, key=lambda m: SA[m]["w2s_pooled"]) if cand else None
        res["선택"] = pick
        print("선택", pick, flush=True)
        json.dump(res, open(os.path.join(HERE, "aug2_result.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        if pick:
            # 2단계
            predB = {"T1": {}, pick: {}}
            for f in glob.glob(os.path.join(HERE, "pred8", "*.npz")):
                predB["T1"][os.path.basename(f)[:-4]] = np.load(f)["T1"].astype(int)
            perm = list(np.random.RandomState(0).permutation(ids))
            for k in range(5):
                te = perm[k::5]
                tr = [c for c in ids if c not in te]
                predB[pick].update(fold_preds(tr, te, data, pool, pick))
                print("B fold", k, flush=True)
            SB = summarize(predB, data, ["T1", pick])
            ok = SB[f"{pick}-T1 act_acc"][1][0] > -0.01 and SB[f"{pick}-T1 급수→탈수"][1][1] < 0.03
            res["2단계_평가B"] = SB
            res["채택"] = bool(ok)
            print("B", json.dumps(SB, ensure_ascii=False), "채택", ok, flush=True)
            os.makedirs(os.path.join(HERE, "pred10"), exist_ok=True)
            for c in predB[pick]:
                np.savez_compressed(os.path.join(HERE, "pred10", c + ".npz"), pred=predB[pick][c].astype(np.int8), gt=data[c]["y"].astype(np.int8))
    json.dump(res, open(os.path.join(HERE, "aug2_result.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("ALLDONE")
