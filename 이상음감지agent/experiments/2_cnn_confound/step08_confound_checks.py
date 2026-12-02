"""STEP 8. 정상/비정상 AUC≈1의 원인 점검 (시기 교란 vs 기기 차이).

[1] 경계 일반화: 경계에서 먼 사이클로 학습(정상 < 8/1, 고장 > 9/10)
    → 경계 부근(8/1~9/10) 사이클로 평가.
    '계절·시기'를 배웠다면 8월 정상기 사이클은 고장 쪽으로 기울어 틀리고,
    '기기 자체'를 배웠다면 맞힌다.  (원본 MFCC / CMVN 둘 다)
[2] CMVN: 사이클별 MFCC 평균을 빼서 녹음 채널(마이크 부착·레벨) 차이 제거 후
    step07의 [A] 정상 vs 고장, [B] 시기 대조를 다시 수행.
출력: outputs/step08_report.txt
"""
import _paths  # noqa: F401  experiments 하위 폴더를 import 경로에 추가
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from common import OUT, AUDIO_META
from cnn import train, predict_proba
from step05_mfcc_windows import STAGES3
import step07_fault_cnn as s7

EPOCHS = 10


def cmvn(X, meta):
    """사이클별 계수 평균(모든 창·시간)을 뺌."""
    Xc = X.astype(np.float32).copy()
    for c, idx in meta.groupby("cycle").indices.items():
        Xc[idx] -= Xc[idx].mean((0, 2), keepdims=True)
    return Xc.astype(np.float16)


def load():
    X = np.load(OUT / "mfcc_windows.npz")["X"]
    meta = pd.read_csv(OUT / "mfcc_windows_meta.csv")
    am = pd.read_csv(AUDIO_META)
    am["cycle"] = am.file_name.str.replace(".wav", "", regex=False)
    meta = meta.join(am.set_index("cycle")[["timestamp"]], on="cycle")
    meta["t"] = pd.to_datetime(meta.timestamp)
    meta["key"] = meta.program + "|" + meta.heat.astype(str) + "|" + meta.load.astype(str)
    bw = meta.machine.str.contains("BWM5381").values
    mb = meta[bw].reset_index(drop=True)
    mb["faulty"] = (mb.state == "faulty").astype(int)
    return X[bw], mb


def boundary_test(X, m, log):
    t = m.t.dt.tz_localize(None)
    tr = ((m.state == "new") & (t < "2023-08-01")) | ((m.state == "faulty") & (t > "2023-09-10"))
    te = (t >= "2023-08-01") & (t <= "2023-09-10")
    nc = lambda s: m[s].groupby("state").cycle.nunique().to_dict()
    log(f"  학습 사이클 {nc(tr)}  /  평가(경계) 사이클 {nc(te)}")
    for st in STAGES3:
        a = (tr & (m.stage == st)).values; b = (te & (m.stage == st)).values
        model, norm = train(X[a], m.faulty.values[a], 2, epochs=EPOCHS)
        p = predict_proba(model, norm, X[b])[:, 1]
        cyc = m[b].assign(p=p).groupby("cycle").agg(p=("p", "mean"), y=("faulty", "first"), state=("state", "first"))
        acc = ((cyc.p > 0.5) == cyc.y).mean()
        log(f"  {st}: 경계 AUC {roc_auc_score(cyc.y, cyc.p):.3f}  정확도 {acc:.3f}  "
            f"평균 고장확률 정상기 {cyc[cyc.y == 0].p.mean():.2f} / 고장기 {cyc[cyc.y == 1].p.mean():.2f}")


if __name__ == "__main__":
    s7.EPOCHS = EPOCHS
    X, m = load()
    Xc = cmvn(X, m)
    lines = []
    log = lambda s: (print(s, flush=True), lines.append(s))

    log("[1] 경계 일반화 (먼 사이클로 학습 → 8/1~9/10 사이클 평가)")
    log(" 원본 MFCC"); boundary_test(X, m, log)
    log(" CMVN");      boundary_test(Xc, m, log)

    log("\n[2-A] CMVN 후 정상 vs 고장 (공통 조건, 조건 단위 CV)")
    both = m.groupby("key").state.nunique()
    keep = m.key.isin(both[both == 2].index).values
    mk = m[keep].reset_index(drop=True)
    for st in STAGES3:
        s7.cv_auc(Xc[keep], mk, "faulty", "key", st, log)

    log("\n[2-B] CMVN 후 시기 대조 (같은 기기 앞 절반 vs 뒤 절반)")
    for state, name in [("new", "정상기"), ("faulty", "고장기")]:
        sel = (m.state == state).values
        ms = m[sel].reset_index(drop=True)
        tt = ms.groupby("cycle").t.first().sort_values()
        ms["late"] = ms.cycle.isin(set(tt.index[len(tt) // 2:])).astype(int)
        log(f" {name} ({len(tt)} 사이클)")
        for st in STAGES3:
            s7.cv_auc(Xc[sel], ms, "late", "key", st, log)

    (OUT / "step08_report.txt").write_text("\n".join(lines), encoding="utf-8")
