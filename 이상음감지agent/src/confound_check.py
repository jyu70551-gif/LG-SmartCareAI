"""녹음 설정 변경(2023-10-09~) 교란 점검.

실내 16℃ 데이터에서
  normal   : 정상기 (전부 녹음설정 A, ~2023-07)
  flt_A    : 고장기, 녹음설정 A (2023-09-20 ~ 10-06, 배경소음 ≈ -65 dB)
  flt_B    : 고장기, 녹음설정 B (2023-10-09 ~, 배경소음 ≈ -73.5 dB)

비교 (세탁 회차 단위 교차검증, 세그먼트 확률의 회차 평균으로 AUC):
  [대조] flt_A vs flt_B   : 기기 상태 동일, 녹음설정만 다름 -> 이상적으론 0.5
  [핵심] normal vs flt_A  : 녹음설정 동일, 기기 상태만 다름
  [참고] normal vs flt_B  : 둘 다 다름
특징 정규화:
  raw    : 로그-멜 그대로
  shape  : 세그먼트마다 128밴드 평균 dB를 빼서 스펙트럼 '모양'만 남김
  drain  : 같은 회차 배수(펌프) 구간 중앙 스펙트럼을 빼서 녹음 게인/마이크 특성 상쇄
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import RESULT_DIR
from dataset import MODEL_PHASES, build

SETUP_CHANGE = "2023-10-09"


def cv_cycle_auc(X, y, g, phase, seeds=5):
    """세탁 회차 단위 StratifiedGroupKFold. 반환: 전체/단계별 회차 AUC (seed 평균)."""
    n_splits = min(5, pd.Series(y).groupby(g).first().value_counts().min())
    res = []
    for s in range(seeds):
        oof = np.full(len(y), np.nan)
        cv = StratifiedGroupKFold(n_splits, shuffle=True, random_state=s)
        for tr, te in cv.split(X, y, g):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000))
            oof[te] = m.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        d = pd.DataFrame({"g": g, "y": y, "p": oof, "ph": phase})
        r = {"전체": roc_auc_score(*d.groupby("g")[["y", "p"]].mean().values.T)}
        for p in MODEL_PHASES:
            q = d[d.ph == p].groupby("g")[["y", "p"]].mean()
            r[p] = roc_auc_score(q.y, q.p) if q.y.nunique() == 2 else np.nan
        res.append(r)
    return pd.DataFrame(res).mean()


def main():
    idx, X, seg = build("주평가")
    _, Xd, segd = build("주평가", "drain")
    grp = np.where(idx.label == 0, "normal",
                   np.where(idx.timestamp < SETUP_CHANGE, "flt_A", "flt_B"))
    gmap = dict(zip(idx.cycle_id, grp))
    seg["grp"] = seg.cycle_id.map(gmap)
    segd["grp"] = segd.cycle_id.map(gmap)
    print(pd.Series(grp).value_counts().to_dict())

    feats = {"raw": (X, seg), "shape": (X - X.mean(1, keepdims=True), seg),
             "drain": (Xd, segd)}
    pairs = {"[대조] 고장A vs 고장B (녹음설정만 다름)": ("flt_A", "flt_B"),
             "[핵심] 정상 vs 고장A (녹음설정 동일)": ("normal", "flt_A"),
             "[참고] 정상 vs 고장B (둘 다 다름)": ("normal", "flt_B")}
    rows = []
    for fname, (F, sg) in feats.items():
        for pname, (a, b) in pairs.items():
            m = sg.grp.isin([a, b]).values
            y = (sg.grp[m] == b).astype(int).values
            r = cv_cycle_auc(F[m], y, sg.cycle_id[m].values, sg.phase[m].values)
            r = r.copy()
            r["특징"], r["비교"] = fname, pname
            rows.append(r)
            print(fname, pname, r[["전체"] + MODEL_PHASES].round(3).to_dict(), flush=True)
    out = pd.DataFrame(rows)[["특징", "비교", "전체"] + MODEL_PHASES]
    out.to_csv(RESULT_DIR / "confound_check.csv", index=False, encoding="utf-8-sig")

    # 녹음설정 A/B 의 밴드별 평균 차이 (고장기끼리, 단계별)
    edges = [0, 8, 24, 56, 96, 128]
    rows = []
    for p in MODEL_PHASES + []:
        mA = ((seg.grp == "flt_A") & (seg.phase == p)).values
        mB = ((seg.grp == "flt_B") & (seg.phase == p)).values
        mN = ((seg.grp == "normal") & (seg.phase == p)).values
        d1 = np.median(X[mB], 0) - np.median(X[mA], 0)
        d2 = np.median(X[mA], 0) - np.median(X[mN], 0)
        rows.append([p, "고장B-고장A"] + [d1[a:b].mean().round(1) for a, b in zip(edges, edges[1:])])
        rows.append([p, "고장A-정상"] + [d2[a:b].mean().round(1) for a, b in zip(edges, edges[1:])])
    bd = pd.DataFrame(rows, columns=["단계", "차이", "멜0-8", "멜8-24", "멜24-56", "멜56-96", "멜96-128"])
    bd.to_csv(RESULT_DIR / "band_diff.csv", index=False, encoding="utf-8-sig")
    print(bd.to_string(index=False))


if __name__ == "__main__":
    main()
