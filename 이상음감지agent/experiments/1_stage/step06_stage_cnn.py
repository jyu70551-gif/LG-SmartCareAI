"""STEP 6. 구간 분류 CNN (급수/세탁/배수) — 소리만으로 구간 자르기용.

평가: 기종 단위 교차검증 (한 기종을 통째로 빼고 학습 → 그 기종에서 평가).
최종 모델: 전체 데이터로 학습 → outputs/stage_cnn.pt
"""
import _paths  # noqa: F401  experiments 하위 폴더를 import 경로에 추가
import numpy as np, pandas as pd, torch
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from common import OUT
from cnn import train, predict_proba
from step05_mfcc_windows import STAGES3

if __name__ == "__main__":
    X = np.load(OUT / "mfcc_windows.npz")["X"]
    meta = pd.read_csv(OUT / "mfcc_windows_meta.csv")
    y = meta.stage.map({s: i for i, s in enumerate(STAGES3)}).values
    lines = []
    log = lambda s: (print(s, flush=True), lines.append(s))
    cm_all = 0
    for m in sorted(meta.machine.unique()):
        tr, te = (meta.machine != m).values, (meta.machine == m).values
        log(f"[fold] 평가 기종 = {m}  (학습 {tr.sum()} / 평가 {te.sum()})")
        model, norm = train(X[tr], y[tr], 3, log=log)
        p = predict_proba(model, norm, X[te]).argmax(1)
        cm = confusion_matrix(y[te], p, labels=[0, 1, 2]); cm_all = cm_all + cm
        log(f"  balanced acc = {balanced_accuracy_score(y[te], p):.3f}")
        log(pd.DataFrame(cm / cm.sum(1, keepdims=True), index=STAGES3, columns=STAGES3).round(3).to_string())
    log("\n[전체 합산 혼동행렬 (행=정답)]")
    log(pd.DataFrame(cm_all / cm_all.sum(1, keepdims=True), index=STAGES3, columns=STAGES3).round(3).to_string())

    log("\n[최종 모델: 전체 데이터 학습]")
    model, norm = train(X, y, 3, log=log)
    torch.save({"state": model.state_dict(), "mu": norm.mu, "sd": norm.sd, "stages": STAGES3}, OUT / "stage_cnn.pt")
    (OUT / "step06_report.txt").write_text("\n".join(lines), encoding="utf-8")
