"""
[프로토콜 11 — 결과 보기 전 고정] T1 + U1 합치기
- 배경: 프로토콜 10에서 U1은 새 기종 동작 정확도 +14%p, 같은 기종 -1.4%p(채택 조건 미달).
- E = T1과 U1 출력 로그확률의 단순 평균(가중치 0.5/0.5 고정) → v3 디코더.
- T1, U1 학습 설정은 프로토콜 9와 동일(시드 0). 평가 A(기종 빼기)와 B(회차 5겹, 같은 분할) 모두 새로 학습.
- 채택 조건(모두 만족): A 전체 (E-T1) 동작 정확도 CI 하한 > 0 / B (E-T1) 동작 정확도 CI 하한 > -0.01 /
  B (E-T1) 급수→탈수 CI 상한 < 0.03. U1 도 같은 표로 보고.
- 출력 로그확률은 다음 실험용으로 저장(logits11/).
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
import seg_larco_aug2 as G  # noqa: E402
import seg_larco_tcn2 as P  # noqa: E402
from seg_larco_tcn import macro_labels  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "logits11")


def fold(tr, te, data, pool, tag):
    mn, mean, trans, st, _, _ = L.stats([data[c]["y"] for c in tr])
    g3 = L.grammar_v3(mn, mean, trans, st)
    lp = {}
    for name, aug in (("T1", False), ("U1", True)):
        t0 = time.time()
        net, vf, ep, *_ = A.train_source(tr, data, aug)
        with torch.no_grad():
            lp[name] = [torch.log_softmax(net(torch.tensor(A.norm(data[c]["X"]))[None])[0][0], 1).numpy() for c in te]
        print(f"  [{tag}] {name} 검증F1 {vf:.3f} ep{ep} {time.time() - t0:.0f}s", flush=True)
    lp["E"] = [0.5 * (a + b) for a, b in zip(lp["T1"], lp["U1"])]
    preds = {}
    for name in ("T1", "U1", "E"):
        rs = pool.map(P.decode, [(l, g3, data[c]["y"]) for l, c in zip(lp[name], te)])
        preds[name] = {c: r["pred"].astype(int) for c, r in zip(te, rs)}
    for i, c in enumerate(te):
        np.savez_compressed(os.path.join(OUT, f"{tag}_{c}.npz"), T1=lp["T1"][i].astype(np.float16), U1=lp["U1"][i].astype(np.float16))
    return preds


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    data = {}
    for f in sorted(glob.glob(os.path.join(HERE, "feats", "*.npz"))):
        z = np.load(f)
        ph = z["ph"].astype(int)
        data[os.path.basename(f)[:-4]] = dict(X=z["X"], ph=ph, y=macro_labels(ph))
    ids = sorted(data)
    res = {}
    names = ["T1", "U1", "E"]
    with Pool(7) as pool:
        for ev in ("A", "B"):
            pr = {m: {} for m in names}
            if ev == "A":
                splits = [([c for c in ids if L.machine(c) != m], [c for c in ids if L.machine(c) == m]) for m in sorted({L.machine(c) for c in ids})]
            else:
                perm = list(np.random.RandomState(0).permutation(ids))
                splits = [([c for c in ids if c not in perm[k::5]], perm[k::5]) for k in range(5)]
            for k, (tr, te) in enumerate(splits):
                p = fold(tr, te, data, pool, f"{ev}{k}")
                for m in names:
                    pr[m].update(p[m])
            res[ev] = G.summarize(pr, data, names)
            print(ev, json.dumps(res[ev], ensure_ascii=False), flush=True)
            json.dump(res, open(os.path.join(HERE, "ens_result.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    res["채택"] = bool(res["A"]["E-T1 act_acc"][1][0] > 0 and res["B"]["E-T1 act_acc"][1][0] > -0.01 and res["B"]["E-T1 급수→탈수"][1][1] < 0.03)
    json.dump(res, open(os.path.join(HERE, "ens_result.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("채택", res["채택"], "\nALLDONE")
