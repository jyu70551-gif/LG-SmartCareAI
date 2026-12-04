"""(1) 정상만으로 학습한 이상 탐지  (2) 정상/고장 분류.

학습/평가 분할은 항상 '세탁 한 회' 단위다. 한 회의 세그먼트가 학습과 평가에
동시에 들어가지 않는다.

사용법: python train_models.py [주평가|동일설정|전체] [raw|drain]
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedGroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import RESULT_DIR
from dataset import MODEL_PHASES, build

N_REPEAT, N_FOLD = 5, 5


def auc(y, s):
    y = np.asarray(y)
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else np.nan


# ---------------------------------------------------------------- 이상 탐지
def fit_phase_detector(Xtr):
    sc = StandardScaler().fit(Xtr)
    pca = PCA(n_components=0.95, svd_solver="full").fit(sc.transform(Xtr))
    Z = pca.transform(sc.transform(Xtr))
    lw = LedoitWolf().fit(Z)
    nn = NearestNeighbors(n_neighbors=6).fit(Z)
    d_tr = {"maha": np.log(lw.mahalanobis(Z) + 1e-9),
            "knn": np.log(nn.kneighbors(Z)[0][:, 1:].mean(1) + 1e-9)}  # 자기 자신 제외
    norm = {k: (v.mean(), v.std() + 1e-9) for k, v in d_tr.items()}
    return sc, pca, lw, nn, norm


def score_phase(det, X):
    sc, pca, lw, nn, norm = det
    Z = pca.transform(sc.transform(X))
    raw = {"maha": np.log(lw.mahalanobis(Z) + 1e-9),
           "knn": np.log(nn.kneighbors(Z, n_neighbors=5)[0].mean(1) + 1e-9)}
    return {k: (v - norm[k][0]) / norm[k][1] for k, v in raw.items()}


def run_anomaly(idx, X, seg):
    normal = idx[idx.label == 0].cycle_id.values
    faulty = idx[idx.label == 1].cycle_id.values
    rows, fold_metrics = [], []
    for r in range(N_REPEAT):
        kf = KFold(N_FOLD, shuffle=True, random_state=r)
        for f, (tr, te) in enumerate(kf.split(normal)):
            tr_c, te_c = set(normal[tr]), set(normal[te]) | set(faulty)
            m_tr = seg.cycle_id.isin(tr_c).values
            m_te = seg.cycle_id.isin(te_c).values
            seg_te = seg[m_te].copy()
            for k in ["maha", "knn"]:
                seg_te[k] = np.nan
            for p in MODEL_PHASES:
                mp_tr = m_tr & (seg.phase == p).values
                mp_te = (seg_te.phase == p).values
                if mp_tr.sum() < 30 or mp_te.sum() == 0:
                    continue
                det = fit_phase_detector(X[mp_tr])
                s = score_phase(det, X[m_te][mp_te])
                for k in s:
                    seg_te.loc[mp_te, k] = s[k]
            # 세그먼트 -> 회차: 단계별 중앙값, 그 다음 단계 평균
            cp = seg_te.groupby(["cycle_id", "phase"])[["maha", "knn"]].median().reset_index()
            cyc = cp.groupby("cycle_id")[["maha", "knn"]].mean()
            cyc["label"] = idx.set_index("cycle_id").label.reindex(cyc.index)
            fm = {"repeat": r, "fold": f}
            for k in ["maha", "knn"]:
                fm[f"cycle_auc_{k}"] = auc(cyc.label, cyc[k])
                fm[f"seg_auc_{k}"] = auc(seg_te.label, seg_te[k].fillna(seg_te[k].mean()))
                for p in MODEL_PHASES:
                    q = cp[cp.phase == p].set_index("cycle_id")
                    fm[f"phase_auc_{k}_{p}"] = auc(cyc.label.reindex(q.index), q[k])
            fold_metrics.append(fm)
            c = cyc.reset_index()
            c["repeat"], c["fold"] = r, f
            rows.append(c)
    return pd.DataFrame(fold_metrics), pd.concat(rows)


# ---------------------------------------------------------------- 분류
def run_classifier(idx, X, seg):
    ph = pd.get_dummies(seg.phase).reindex(columns=MODEL_PHASES, fill_value=0).values
    Xf = np.hstack([X, ph.astype(np.float32)])
    y = seg.label.values
    groups = seg.cycle_id.values
    models = {
        "logreg": lambda: make_pipeline(StandardScaler(),
                                        LogisticRegression(C=0.01, max_iter=3000)),
        "hgb": lambda: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1,
                                                      random_state=0),
    }
    fold_metrics, cyc_rows = [], []
    for r in range(N_REPEAT):
        sgk = StratifiedGroupKFold(N_FOLD, shuffle=True, random_state=r)
        oof = {k: np.full(len(y), np.nan) for k in models}
        for f, (tr, te) in enumerate(sgk.split(Xf, y, groups)):
            assert not set(groups[tr]) & set(groups[te])  # 회차 누수 없음
            for k, mk in models.items():
                m = mk().fit(Xf[tr], y[tr])
                oof[k][te] = m.predict_proba(Xf[te])[:, 1]
        s = seg[["cycle_id", "phase", "label"]].copy()
        for k in models:
            s[k] = oof[k]
        cyc = s.groupby("cycle_id").agg(label=("label", "first"),
                                        **{k: (k, "mean") for k in models}).reset_index()
        fm = {"repeat": r}
        for k in models:
            fm[f"seg_auc_{k}"] = auc(s.label, s[k])
            fm[f"cycle_auc_{k}"] = auc(cyc.label, cyc[k])
            fm[f"cycle_acc_{k}"] = float(accuracy_score(cyc.label, cyc[k] > 0.5))
            for p in MODEL_PHASES:
                q = s[s.phase == p].groupby("cycle_id").agg(label=("label", "first"),
                                                             v=(k, "mean"))
                fm[f"phase_auc_{k}_{p}"] = auc(q.label, q.v)
        fold_metrics.append(fm)
        cyc["repeat"] = r
        cyc_rows.append(cyc)
    return pd.DataFrame(fold_metrics), pd.concat(cyc_rows)


def summarize(df, prefix_models, title):
    lines = [f"\n## {title}"]
    for k in prefix_models:
        cols = [c for c in df.columns if c.endswith(f"_{k}") or f"_{k}_" in c]
        for c in cols:
            v = df[c].dropna()
            if len(v):
                lines.append(f"  {c:32s} {v.mean():.3f} ± {v.std():.3f}")
    return "\n".join(lines)


def main():
    subset = sys.argv[1] if len(sys.argv) > 1 else "주평가"
    norm = sys.argv[2] if len(sys.argv) > 2 else "raw"
    idx, X, seg = build(subset, norm)
    out = RESULT_DIR / f"{subset}_{norm}"
    out.mkdir(parents=True, exist_ok=True)
    info = {"subset": subset, "norm": norm, "cycles": idx.groupby("상태").size().to_dict(),
            "segments": int(len(seg)),
            "segments_per_phase": seg.phase.value_counts().to_dict()}
    print(json.dumps(info, ensure_ascii=False))

    ad_m, ad_c = run_anomaly(idx, X, seg)
    ad_m.to_csv(out / "anomaly_fold_metrics.csv", index=False, encoding="utf-8-sig")
    ad_c.to_csv(out / "anomaly_cycle_scores.csv", index=False, encoding="utf-8-sig")
    clf_m, clf_c = run_classifier(idx, X, seg)
    clf_m.to_csv(out / "classifier_metrics.csv", index=False, encoding="utf-8-sig")
    clf_c.to_csv(out / "classifier_cycle_probs.csv", index=False, encoding="utf-8-sig")

    txt = json.dumps(info, ensure_ascii=False, indent=1)
    txt += summarize(ad_m, ["maha", "knn"], f"이상 탐지 (정상만 학습, {N_REPEAT}x{N_FOLD}-fold)")
    txt += summarize(clf_m, ["logreg", "hgb"], f"분류 (정상+고장, {N_REPEAT}x{N_FOLD}-fold)")
    (out / "summary.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
