"""실시간 판정기 점검 (세탁 회차 단위 교차검증, 증명 1 데이터: 정상 30 vs 고장 A 10).

  [A] 단계 묶음: 6단계 vs 3단계(급수/세탁/탈수) 성능
  [B] 861Hz '삐' 보조 신호: 10초 창 기준값(정상 99.5%)과 고장 회차에서 얼마나 나오나
  [C] 아두이노 10비트 모의: (1) LARCO 16비트 판정기로 10비트 소리 판정 (2) 10비트 정상 소리로 다시 학습(fit-own 방식)

평가 규칙: 99.5% 기준, 2창 연속 경보. 정상 회차 5등분 x 3번 반복.
결과: outputs/results/realtime_check/summary.txt
사용법: python realtime_check.py   (C 는 오디오를 다시 읽어 6개 프로세스로 약 5분)
"""
from multiprocessing import Pool

import numpy as np
import pandas as pd
import soundfile as sf
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

from common import FEAT_DIR, PHASES, RESULT_DIR, SR, abs_path
from dataset import SEG_SEC, load_index
from detector import PhaseKNN, apply_rule
from realtime import PCT, larco_windows, seconds_mel, segments

OUT = RESULT_DIR / "realtime_check"
GAIN_PCT = 99.99      # 10비트 모의 증폭: 첫 정상 회차의 99.99% 진폭이 입력 범위의 90%


def cv_eval(idx, X, win, n_repeat=3):
    """win: cycle_id, phase, start, label. 반환: 회차별 표, 창별 점수표."""
    normal = idx[idx.label == 0].cycle_id.values
    faulty = idx[idx.label == 1].cycle_id.values
    cyc, scores = [], []
    for rep in range(n_repeat):
        for tr, te in KFold(5, shuffle=True, random_state=rep).split(normal):
            mtr = win.cycle_id.isin(normal[tr]).values
            det = PhaseKNN().fit(X[mtr], win.phase.values[mtr], win.cycle_id.values[mtr])
            mte = win.cycle_id.isin(set(normal[te]) | set(faulty)).values & win.phase.isin(list(det.thr)).values
            w = win[mte].copy()
            w["ratio"] = det.distance(X[mte], w.phase.values) / w.phase.map(lambda p: det.thr[p][PCT]).values
            scores.append(w)
            for cid, g in w.sort_values("start").groupby("cycle_id"):
                alarm = apply_rule((g.ratio > 1).values, 2, 2)
                cyc.append({"cycle_id": cid, "label": int(g.label.iloc[0]), "windows": len(g),
                            "events": int((np.diff(np.r_[0, alarm.astype(int)]) == 1).sum()),
                            "first_min": g.start.values[np.argmax(alarm)] / 60 if alarm.any() else np.nan})
    return pd.DataFrame(cyc), pd.concat(scores)


def summary(name, cyc, scores):
    n, f = cyc[cyc.label == 0], cyc[cyc.label == 1]
    hours = n.windows.sum() * SEG_SEC / 3600
    auc = {p: round(roc_auc_score(s.label, s.ratio), 3) for p, s in scores.groupby("phase") if s.label.nunique() == 2}
    return (f"{name}\n"
            f"  고장 회차 중 경보 난 회차 {100 * (f.events > 0).mean():.0f}%, 첫 경보까지 중앙값 {f.first_min.median():.1f}분\n"
            f"  정상: 시간당 오경보 {n.events.sum() / hours:.2f}회, 오경보 1번 이상 난 회차 {100 * (n.events > 0).mean():.1f}%\n"
            f"  10초 창 하나 AUC 전체 {roc_auc_score(scores.label, scores.ratio):.3f}, 단계별 {auc}\n")


# ------------------------------------------------------------ [B] 861Hz
def tone_windows(idx):
    """outputs/tone (1Hz 스펙트럼) -> 10초 창 봉우리 세기 중앙값 (6단계 자르기, 정지 포함)."""
    from tone_figures import hump_of, load
    rows = []
    for _, r in idx.iterrows():
        P, ph, _ = load(r.cycle_id)
        h = hump_of(P)
        for s in range(0, len(h) - SEG_SEC + 1, SEG_SEC):
            rows.append({"cycle_id": r.cycle_id, "label": r.label, "phase": PHASES[ph[s]],
                         "tone": float(np.median(h[s:s + SEG_SEC]))})
    return pd.DataFrame(rows)


def tone_eval(tw):
    normal = tw[tw.label == 0].cycle_id.unique()
    out = []
    for rep in range(3):
        for tr, te in KFold(5, shuffle=True, random_state=rep).split(normal):
            thr = np.percentile(tw[tw.cycle_id.isin(normal[tr])].tone, PCT)
            test = tw[tw.cycle_id.isin(normal[te]) | (tw.label == 1)]
            for cid, g in test.groupby("cycle_id"):
                out.append({"cycle_id": cid, "label": g.label.iloc[0], "thr": thr,
                            "frac": (g.tone > thr).mean()})
    return pd.DataFrame(out)


# ------------------------------------------------------------ [C] 10비트
def _bit10_features(args):
    cid, path, gain = args
    y, _ = sf.read(path, dtype="float32")
    y = (np.clip(np.round((y * gain + 1) * 511.5), 0, 1023) - 511.5) / 511.5 / gain
    mel = seconds_mel(y)
    ph = np.array(PHASES, dtype=object)[np.load(FEAT_DIR / f"{cid}.npz")["phase"]]
    n = min(len(mel), len(ph))
    f, p, s = segments(mel[:n], ph[:n])
    return cid, f, p, s


def bit10_windows(idx):
    first = idx[idx.label == 0].iloc[0]
    y, _ = sf.read(abs_path(first.audio_path), dtype="float32")
    gain = 0.9 / np.percentile(np.abs(y), GAIN_PCT)
    jobs = [(r.cycle_id, abs_path(r.audio_path), gain) for _, r in idx.iterrows()]
    X, rows = [], []
    with Pool(6) as pool:
        for cid, f, p, s in pool.imap(_bit10_features, jobs):
            X.append(f)
            rows.append(pd.DataFrame({"cycle_id": cid, "phase": p, "start": s,
                                      "label": int(idx.set_index("cycle_id").label[cid])}))
            print(f"  10비트 특징 {cid}", flush=True)
    return gain, np.vstack(X), pd.concat(rows, ignore_index=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lines = []
    idx = load_index("동일설정")

    print("[A] 단계 묶음", flush=True)
    data = {}
    for g in ("6", "3"):
        _, X, win = larco_windows(g)
        data[g] = (X, win)
        cyc, sc = cv_eval(idx, X, win)
        lines.append(summary(f"[A] LARCO 16비트, {g}단계", cyc, sc))
        print(lines[-1], flush=True)
    X16, win16 = data["6"]       # 6단계 16비트 (C-1 에서 학습용)

    print("[B] 861Hz", flush=True)
    tw = tone_windows(idx)
    te = tone_eval(tw)
    n, f = te[te.label == 0], te[te.label == 1]
    lines.append(
        "[B] 861Hz 보조 신호 (10초 창 봉우리 세기 중앙값 > 정상 99.5% 지점)\n"
        f"  기준값 {te.thr.mean():.2f} dB (전체 정상으로 정하면 {np.percentile(tw[tw.label == 0].tone, PCT):.2f} dB)\n"
        f"  정상 회차: 기준 넘은 창 비율 평균 {100 * n.frac.mean():.2f}%, 최대 {100 * n.frac.max():.1f}%\n"
        f"  고장 회차: 기준 넘은 창 비율 평균 {100 * f.frac.mean():.1f}%, 최소 {100 * f.frac.min():.1f}%\n"
        f"  10초 창 하나 AUC {roc_auc_score(tw.label, tw.tone):.3f}\n")
    tw.groupby(["label", "phase"]).tone.describe().round(2).to_csv(OUT / "tone_windows_by_phase.csv", encoding="utf-8-sig")
    print(lines[-1], flush=True)

    print("[C] 10비트 모의", flush=True)
    gain, X10, win10 = bit10_windows(idx)
    # C-1: 16비트 정상으로 학습한 판정기에 10비트 소리를 넣음 (LARCO 판정기를 우리 장치에 그대로 쓰는 경우)
    normal = idx[idx.label == 0].cycle_id.values
    cyc_rows, sc_rows = [], []
    for rep in range(3):
        for tr, te_ in KFold(5, shuffle=True, random_state=rep).split(normal):
            mtr = win16.cycle_id.isin(normal[tr]).values
            det = PhaseKNN().fit(X16[mtr], win16.phase.values[mtr], win16.cycle_id.values[mtr])
            mte = win10.cycle_id.isin(set(normal[te_]) | set(idx[idx.label == 1].cycle_id)).values
            w = win10[mte].copy()
            w["ratio"] = det.distance(X10[mte], w.phase.values) / w.phase.map(lambda p: det.thr[p][PCT]).values
            sc_rows.append(w)
            for cid, g in w.sort_values("start").groupby("cycle_id"):
                alarm = apply_rule((g.ratio > 1).values, 2, 2)
                cyc_rows.append({"cycle_id": cid, "label": int(g.label.iloc[0]), "windows": len(g),
                                 "events": int((np.diff(np.r_[0, alarm.astype(int)]) == 1).sum()),
                                 "first_min": g.start.values[np.argmax(alarm)] / 60 if alarm.any() else np.nan})
    X10_6, win10_6 = X10, win10
    lines.append(f"[C] 10비트 모의 (증폭 x{gain:.1f})\n" +
                 summary("  C-1 16비트로 학습한 판정기 + 10비트 소리 (6단계)",
                         pd.DataFrame(cyc_rows), pd.concat(sc_rows)))
    # C-2: 10비트 정상 소리로 다시 학습 (fit-own 방식)
    cyc, sc = cv_eval(idx, X10_6, win10_6)
    lines.append(summary("  C-2 10비트 정상 소리로 다시 학습 (fit-own 방식, 6단계)", cyc, sc))
    from realtime import PHASE_GROUPS
    w3 = win10_6.assign(phase=win10_6.phase.map(PHASE_GROUPS["3"]))
    cyc, sc = cv_eval(idx, X10_6, w3)
    lines.append(summary("  C-3 10비트 정상 소리로 다시 학습 (fit-own 방식, 3단계)", cyc, sc))
    print("".join(lines[-3:]), flush=True)

    (OUT / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"저장: {OUT / 'summary.txt'}")


if __name__ == "__main__":
    main()
