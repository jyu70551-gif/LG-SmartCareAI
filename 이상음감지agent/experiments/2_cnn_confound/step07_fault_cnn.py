"""STEP 7. 구간별 정상/비정상 CNN (BWM5381IX 정상기 vs 고장기).

공정한 평가를 위해:
  - 두 기기 모두에 있는 조건(program|heat|load)만 사용
  - 같은 조건의 사이클은 같은 fold에 (조건 단위 GroupKFold 5겹) → 사이클 누수 없음
  - 사이클 점수 = 창별 고장확률 평균, 사이클 단위 AUC
대조 실험 (측정 시기 교란 확인):
  - 시기 대조: 같은 기기 안에서 앞 절반 vs 뒤 절반 사이클을 같은 방법으로 구분
    → 이것도 AUC가 높으면 CNN이 '고장'이 아니라 '녹음 시기 차이'를 배울 수 있다는 뜻
출력: outputs/step07_report.txt, outputs/step07_cycle_scores.csv
"""
import _paths  # noqa: F401  experiments 하위 폴더를 import 경로에 추가
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from common import OUT, AUDIO_META
from cnn import train, predict_proba
from step05_mfcc_windows import STAGES3

EPOCHS = 10


def cv_auc(X, meta, label_col, group_col, stage, log):
    """조건 그룹 단위 5겹 CV → 사이클 점수, AUC."""
    sel = (meta.stage == stage).values if stage != "전체" else np.ones(len(meta), bool)
    Xs, ms = X[sel], meta[sel].reset_index(drop=True)
    y = ms[label_col].values.astype(int)
    scores = np.zeros(len(ms))
    for k, (tr, te) in enumerate(GroupKFold(5).split(Xs, y, ms[group_col])):
        model, norm = train(Xs[tr], y[tr], 2, epochs=EPOCHS, seed=k)
        scores[te] = predict_proba(model, norm, Xs[te])[:, 1]
    cyc = ms.assign(score=scores).groupby("cycle").agg(score=("score", "mean"), label=(label_col, "first"))
    auc = roc_auc_score(cyc.label, cyc.score)
    log(f"  {stage:4s}  사이클 {len(cyc):3d} (양성 {int(cyc.label.sum())})  AUC = {auc:.3f}")
    return auc, cyc


if __name__ == "__main__":
    X = np.load(OUT / "mfcc_windows.npz")["X"]
    meta = pd.read_csv(OUT / "mfcc_windows_meta.csv")
    am = pd.read_csv(AUDIO_META)
    am["cycle"] = am.file_name.str.replace(".wav", "", regex=False)
    meta = meta.join(am.set_index("cycle")[["timestamp", "ac_set"]], on="cycle")
    meta["key"] = meta.program + "|" + meta.heat.astype(str) + "|" + meta.load.astype(str)

    bw = meta.machine.str.contains("BWM5381").values
    meta_b = meta[bw].copy()
    both = meta_b.groupby("key").state.nunique()
    keep = meta_b.key.isin(both[both == 2].index).values
    Xb, mb = X[bw][keep], meta_b[keep].reset_index(drop=True)
    mb["faulty"] = (mb.state == "faulty").astype(int)

    lines = []
    log = lambda s: (print(s, flush=True), lines.append(s))
    rows = []

    log("[A] 정상기 vs 고장기 (공통 조건만, 조건 단위 CV)")
    for st in STAGES3 + ["전체"]:
        auc, cyc = cv_auc(Xb, mb, "faulty", "key", st, log)
        rows.append(cyc.assign(stage=st, task="fault"))

    log("\n[B] 시기 대조 — 같은 기기 안에서 앞 절반 vs 뒤 절반 (높으면 시기 차이도 쉽게 학습됨)")
    for state, name in [("new", "정상기"), ("faulty", "고장기")]:
        m = meta_b[meta_b.state == state].copy()
        Xm = X[bw][(meta_b.state == state).values]
        m = m.reset_index(drop=True)
        t = m.groupby("cycle").timestamp.first().sort_values()
        late = set(t.index[len(t) // 2:])
        m["late"] = m.cycle.isin(late).astype(int)
        log(f" {name} ({len(t)} 사이클)")
        for st in STAGES3:
            auc, cyc = cv_auc(Xm, m, "late", "key", st, log)
            rows.append(cyc.assign(stage=st, task=f"time_{state}"))

    pd.concat(rows).to_csv(OUT / "step07_cycle_scores.csv", encoding="utf-8-sig")
    (OUT / "step07_report.txt").write_text("\n".join(lines), encoding="utf-8")
