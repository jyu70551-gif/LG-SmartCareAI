"""녹음 설정 보정 방법 비교 (실내 16℃ becken).

보정마다 로지스틱 회귀(세탁 회차 단위 5-fold x 5회) 회차 AUC:
  [대조] 고장A vs 고장B : 기기 상태 같음, 녹음 설정만 다름 -> 0.5에 가까울수록 보정이 잘 된 것
                         (단, 고장A는 0kg이 많아 세탁무게 차이가 남아 있음)
  [핵심] 정상 vs 고장A  : 녹음 설정 같음 -> 높게 유지되어야 함
  [참고] 정상 vs 고장B  : 보정된 고장B 녹음으로도 구분되는가
배경 일치도: 보정 후 고장A와 고장B의 배경 소음(가장 조용한 5%) 스펙트럼 중앙값 차이(dB, 절대값 평균).
"""
import numpy as np
import pandas as pd

from common import FEAT_DIR, RESULT_DIR
from confound_check import cv_cycle_auc
from dataset import NORMS, build, load_index, normalize


def bg_gap(norm):
    idx = load_index("주평가")
    bgs = {"A": [], "B": []}
    for _, r in idx[idx.label == 1].iterrows():
        z = np.load(FEAT_DIR / f"{r.cycle_id}.npz")
        mel = normalize(r.cycle_id, z["mel"].astype(np.float32), z["phase"], z["rms"], norm)
        q = z["rms"] <= np.percentile(z["rms"], 5)
        bgs[r["녹음설정"]].append(np.median(mel[q], 0))
    return float(np.abs(np.median(bgs["B"], 0) - np.median(bgs["A"], 0)).mean())


def main():
    pairs = {"대조: 고장A vs 고장B": ("flt_A", "flt_B"),
             "핵심: 정상 vs 고장A": ("normal", "flt_A"),
             "참고: 정상 vs 고장B": ("normal", "flt_B")}
    rows = []
    for norm in NORMS:
        idx, X, seg = build("주평가", norm)
        grp = np.where(idx.label == 0, "normal", np.where(idx["녹음설정"] == "A", "flt_A", "flt_B"))
        seg["grp"] = seg.cycle_id.map(dict(zip(idx.cycle_id, grp)))
        row = {"보정": norm}
        for name, (a, b) in pairs.items():
            m = seg.grp.isin([a, b]).values
            y = (seg.grp[m] == b).astype(int).values
            r = cv_cycle_auc(X[m], y, seg.cycle_id[m].values, seg.phase[m].values, seeds=5)
            row[name] = round(float(r["전체"]), 3)
            row[name + " (탈수)"] = round(float(r["탈수"]), 3)
        row["배경 차이 A-B (dB)"] = round(bg_gap(norm), 2)
        rows.append(row)
        print(row, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(RESULT_DIR / "compare_norms.csv", index=False, encoding="utf-8-sig")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
