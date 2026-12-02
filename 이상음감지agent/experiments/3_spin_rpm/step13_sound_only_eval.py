"""STEP 13. 소리 전용 흐름(step12) 평가.

[1] 구간 자르기 정확도: CNN(다듬은) 구간 vs 센서 구간, 3초 창 단위 (센서는 여기서만)
    + 센서 탈수 시간 중 CNN '배수' 구간이 덮는 비율
[2] 판정: 2단계 규칙(선명도 ≥15 / 없으면 ≥10 낮은 신뢰 / 없으면 보류), 조건 단위 5겹 교차검증. 학습 묶음의 정상기로 공칭 단계, 학습 묶음으로 기준선을 정하고
    테스트 묶음 사이클을 판정 (정상기/고장기 정보를 테스트에 쓰지 않음)
[3] 시기 대조: 같은 기기 앞/뒤 절반을 느림 지수로 구분되는지
출력: outputs/step13_report.txt
옵션: --src context → 시간축 CNN 흐름(step15) 평가, 출력 outputs/step13_context_report.txt
"""
import _paths  # noqa: F401  experiments 하위 폴더를 import 경로에 추가
import sys
import numpy as np, pandas as pd
from scipy.stats import mode
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, confusion_matrix
from common import OUT, AUDIO_META, cycle_files
from step05_mfcc_windows import STAGES3, WIN
from step11_rpm_analysis import centers_from, MIN_SHARP, MIN_DUR
from step12_sound_only_pipeline import SMOOTH, DST

SENSOR3 = {1: 0, 2: 1, 3: 2, 4: 2}  # 정지0 제외, 급수→0, 세탁→1, 배수·탈수→2


def smooth(lab):
    pad = np.pad(lab, SMOOTH // 2, mode="edge")
    return np.array([mode(pad[i:i + SMOOTH], keepdims=False).mode for i in range(len(lab))])


def window_preds(c, src):
    """3초 창별 예측 구간 (0 급수, 1 세탁, 2 배수)."""
    if src == "context":
        sec = np.load(OUT / "sound_only_ctx" / f"{c}_sec.npy").astype(int)
        n = len(sec) // WIN
        return np.array([np.bincount(sec[i * WIN:(i + 1) * WIN], minlength=3).argmax() for i in range(n)])
    return smooth(np.load(DST / f"{c}_stage.npy").astype(np.float32).argmax(1))


def cycle_scores(p, C):
    near = np.abs(p.rpm.values[:, None] / C[None] - 1)
    q = p.assign(ratio=p.rpm / C[near.argmin(1)])[near.min(1) < 0.03]
    return q.groupby("cycle").ratio.median()


if __name__ == "__main__":
    SRC = "context" if "--src" in sys.argv and sys.argv[sys.argv.index("--src") + 1] == "context" else "cnn3s"
    PLAT = OUT / ("step15_plateaus.csv" if SRC == "context" else "step12_plateaus.csv")
    TAG = "step13_context" if SRC == "context" else "step13"
    lines = []
    log = lambda s: (print(s, flush=True), lines.append(s))
    am = pd.read_csv(AUDIO_META); am["cycle"] = am.file_name.str.replace(".wav", "", regex=False)
    am = am.set_index("cycle")
    al = pd.read_csv(OUT / "alignment.csv").set_index("cycle")
    cyc = [c for c in cycle_files() if "BWM5381" in c]

    # [1] 구간 자르기 정확도
    yt, yp, cover = [], [], []
    for c in cyc:
        if not al.loc[c].ok:
            continue
        pred = window_preds(c, SRC)
        code = np.load(OUT / "frame_labels" / f"{c}.npz")["code"]
        n = min(len(pred), len(code) // WIN)
        w = code[: n * WIN].reshape(n, WIN)
        maj = np.array([np.bincount(r, minlength=5).argmax() for r in w])
        ok = maj > 0
        yt += [SENSOR3[v] for v in maj[ok]]; yp += list(pred[:n][ok])
        spin_sec = np.repeat(pred[:n] == 2, WIN)
        sens_spin = code[: n * WIN] == 4
        if sens_spin.sum():
            cover.append(spin_sec[sens_spin].mean())
    yt, yp = np.array(yt), np.array(yp)
    log(f"구간 분류: {'시간축 CNN (step14/15)' if SRC == 'context' else '3초 창 CNN (step12)'}")
    log("[1] 소리만으로 자른 구간 vs 센서 구간 (3초 창, BWM5381IX, 이 기기를 학습에 안 씀)")
    log(f"  balanced accuracy {balanced_accuracy_score(yt, yp):.3f}")
    cm = confusion_matrix(yt, yp, labels=[0, 1, 2])
    log(pd.DataFrame(cm / cm.sum(1, keepdims=True), index=STAGES3, columns=STAGES3).round(3).to_string())
    log(f"  센서 탈수 시간 중 CNN '배수' 구간이 덮는 비율: 평균 {np.mean(cover):.3f}")

    # [2] 판정 교차검증 — 2단계 규칙
    #   1단계: 선명도 ≥15 정속 구간 / 2단계(낮은 신뢰): 1단계가 없는 사이클만 선명도 ≥10 / 둘 다 없으면 판정 보류
    pa = pd.read_csv(PLAT)
    pa = pa[(pa.end - pa.start >= MIN_DUR) & (np.abs(pa.rpm / 1500 - 1) > 0.01)]
    t1 = pa[pa.sharp >= MIN_SHARP]
    t2 = pa[(pa.sharp >= 10) & (pa.sharp < MIN_SHARP) & ~pa.cycle.isin(t1.cycle)]
    p = pd.concat([t1, t2])
    tier = pd.Series(1, index=t1.cycle.unique()); tier = pd.concat([tier, pd.Series(2, index=t2.cycle.unique())])
    meta = am.loc[cyc, ["state", "program_name", "program_heat", "target_load", "timestamp"]].copy()
    meta["key"] = meta.program_name + "|" + meta.program_heat.astype(str) + "|" + meta.target_load.astype(str)
    meta["faulty"] = (meta.state == "faulty").astype(int)
    meta["tier"] = tier.reindex(meta.index)
    log(f"\n[2] 판정 (조건 단위 5겹 교차검증)  1단계 {int((meta.tier == 1).sum())}, 2단계 {int((meta.tier == 2).sum())}, "
        f"보류 {int(meta.tier.isna().sum())} / {len(meta)}")
    m = meta[meta.tier.notna()]
    score = pd.Series(np.nan, index=m.index); pred = pd.Series(np.nan, index=m.index)
    for tr, te in GroupKFold(5).split(m, m.faulty, m.key):
        trc, tec = m.index[tr], m.index[te]
        # 공칭 단계·기준선은 학습 묶음의 1단계 구간으로만
        C = centers_from(t1[t1.cycle.isin(trc[m.faulty.iloc[tr] == 0])].rpm.values, min_n=5)
        s_tr = cycle_scores(t1[t1.cycle.isin(trc)], C)
        s_te = cycle_scores(p[p.cycle.isin(tec)], C)
        f_tr = m.loc[s_tr.index].faulty
        thr = (s_tr[f_tr == 0].median() + s_tr[f_tr == 1].median()) / 2
        score.loc[s_te.index] = s_te.values
        pred.loc[s_te.index] = (s_te < thr).astype(int).values
    ok = score.notna()
    log(f"  전체: AUC {roc_auc_score(m.faulty[ok], -score[ok]):.3f}   정확도 {(pred[ok] == m.faulty[ok]).mean():.3f}  (판정 {ok.sum()})")
    for t in [1, 2]:
        k = ok & (m.tier == t)
        if k.sum():
            cm = confusion_matrix(m.faulty[k], pred[k].astype(int), labels=[0, 1])
            log(f"  {t}단계: 정확도 {(pred[k] == m.faulty[k]).mean():.3f} (n={k.sum()})  "
                f"정상기 정상/고장 판정 {cm[0, 0]}/{cm[0, 1]}  고장기 정상/고장 판정 {cm[1, 0]}/{cm[1, 1]}")
    log(f"  느림 지수 중앙값: 정상 {score[ok & (m.faulty == 0)].median():.4f} / 고장 {score[ok & (m.faulty == 1)].median():.4f}")
    hold = meta[meta.tier.isna() | ~meta.index.isin(score[ok].index)]
    log("  판정 보류: " + ", ".join(f"{r.state}:{r.program_name}|{r.program_heat}|{r.target_load}" for r in hold.itertuples()))

    # [3] 시기 대조
    log("\n[3] 시기 대조 (같은 기기 앞/뒤 절반, 느림 지수)")
    for st, name in [("new", "정상기"), ("faulty", "고장기")]:
        c = m[ok & (m.state == st)].sort_values("timestamp")
        late = np.r_[np.zeros(len(c) // 2), np.ones(len(c) - len(c) // 2)]
        a = roc_auc_score(late, score[c.index])
        log(f"  {name}: AUC {max(a, 1 - a):.3f}")
    pd.DataFrame({"score": score, "pred": pred}).join(m[["state", "key", "tier"]]).to_csv(OUT / f"{TAG}_cycle_decisions.csv")
    (OUT / f"{TAG}_report.txt").write_text("\n".join(lines), encoding="utf-8")
