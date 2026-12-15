"""[프로토콜 8 추가 — 결과 보기 전 고정] T1(문맥 확장만)도 평가 A(기종 빼기)로 측정. 설정은 프로토콜 8과 동일.
판단: T1-T0 macro-F1 CI 하한 > 0 이고 T1이 T2(0.435)보다 낮지 않으면 단순한 T1 채택."""
import glob, json, os, sys
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seg_larco as L
from seg_larco_tcn import macro_labels
import seg_larco_tcn2 as P
if __name__ == "__main__":
    data = {}
    for f in sorted(glob.glob(os.path.join(P.HERE, "feats", "*.npz"))):
        z = np.load(f); ph = z["ph"].astype(int)
        data[os.path.basename(f)[:-4]] = dict(X=z["X"], ph=ph, y=macro_labels(ph), water=z["water"].astype(int), spin=z["spin"].astype(int))
    ids = sorted(data); result = {}; resA = {}
    with Pool(7) as pool:
        for m in sorted({L.machine(c) for c in ids}):
            te = [c for c in ids if L.machine(c) == m]; tr = [c for c in ids if L.machine(c) != m]
            r = P.run_fold(tr, te, data, pool, ["T0", "T1"]); resA.update(r)
            result[f"A_{m}"] = P.summarize(r, data, ["T0", "T1"], f"A[{m}]")
        result["A_전체"] = P.summarize(resA, data, ["T0", "T1"], "A[전체]")
    os.makedirs(os.path.join(P.HERE, "pred8A"), exist_ok=True)
    for c in resA:
        np.savez_compressed(os.path.join(P.HERE, "pred8A", c + ".npz"), gt=data[c]["y"].astype(np.int8), ph=data[c]["ph"].astype(np.int8),
                            **{m: resA[c][m]["pred"] for m in resA[c]})
    json.dump(result, open(os.path.join(P.HERE, "larco_tcn2_A_T1_result.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("ALLDONE")
