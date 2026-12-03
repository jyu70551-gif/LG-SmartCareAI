"""860Hz 톤 회차 분석.

톤 초(second) 판정: 1초 스펙트럼에서 TONE_LO~TONE_HI Hz 안의 최대 파워가
600~1200Hz 중앙 파워(주변 바닥)보다 PROM_DB 이상 높으면 '톤 있음'.
출력: outputs/results/tone_cycles.csv, outputs/figures/tone/*.png
"""
import numpy as np
import pandas as pd

from common import PHASES, RESULT_DIR
from dataset import load_index
from make_figures import C, FIG, NAME, plt
from tone_extract import BAND, F, TONE_DIR

TONE_LO, TONE_HI = 820, 900
PROM_DB = 25
BF = F[BAND]
SEL = (BF >= TONE_LO) & (BF <= TONE_HI)
TD = FIG / "tone"
GREY = "#8c8c8c"


def per_second(cid):
    z = np.load(TONE_DIR / f"{cid}.npz")
    spec = z["spec"].astype(np.float32)
    s = spec[:, SEL]
    i = s.argmax(1)
    peak_f = BF[SEL][i]
    prom = s.max(1) - z["ref"]
    return dict(spec=spec, peak_f=peak_f, prom=prom, phase=z["phase"], water=z["water"],
                power=z["power"], tone=prom >= PROM_DB)


def main():
    TD.mkdir(parents=True, exist_ok=True)
    idx = load_index("주평가")
    idx["grp"] = np.where(idx.label == 0, "정상", np.where(idx["녹음설정"] == "A", "고장A", "고장B"))
    rows, cache = [], {}
    allprom = {0: [], 1: []}
    for _, r in idx.iterrows():
        d = per_second(r.cycle_id)
        cache[r.cycle_id] = d
        allprom[r.label].append(d["prom"])
        t = d["tone"]
        row = {"cycle_id": r.cycle_id, "상태": r["상태"], "grp": r.grp, "조건": r["조건"],
               "세탁무게": r["세탁무게"], "날짜": r.timestamp[:10], "총초": len(t),
               "톤초": int(t.sum()), "톤비율%": round(100 * t.mean(), 2),
               "톤주파수_중앙": float(np.median(d["peak_f"][t])) if t.any() else np.nan,
               "톤주파수_범위": f"{d['peak_f'][t].min():.0f}-{d['peak_f'][t].max():.0f}" if t.any() else "",
               "톤세기_중앙dB": round(float(np.median(d["prom"][t])), 1) if t.any() else np.nan,
               "톤중_급수유량>0 %": round(100 * float((d["water"][t] > 0).mean()), 1) if t.any() else np.nan}
        for p_i, p in enumerate(PHASES):
            row[f"톤초_{p}"] = int((t & (d["phase"] == p_i)).sum())
        rows.append(row)
    tc = pd.DataFrame(rows).sort_values(["grp", "날짜"])
    tc.to_csv(RESULT_DIR / "tone_cycles.csv", index=False, encoding="utf-8-sig")

    # 판정 기준 확인: 정상/고장 초별 prominence 분포
    for lab in (0, 1):
        p = np.concatenate(allprom[lab])
        print(NAME[lab], "prominence 분위수(50/90/99/99.9):",
              np.round(np.percentile(p, [50, 90, 99, 99.9]), 1), " >=25dB 초:", int((p >= PROM_DB).sum()))
    pd.set_option("display.width", 250)
    cols = ["grp", "조건", "세탁무게", "날짜", "톤초", "톤비율%", "톤주파수_중앙", "톤주파수_범위",
            "톤세기_중앙dB", "톤중_급수유량>0 %"] + [f"톤초_{p}" for p in PHASES]
    print(tc[cols].to_string(index=False))
    print(tc.groupby("grp").agg(회차=("톤초", "size"), 톤있는회차=("톤초", lambda s: int((s >= 10).sum())),
                                톤초_중앙=("톤초", "median")))
    return idx, tc, cache


if __name__ == "__main__":
    main()
