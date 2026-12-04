"""단계별 정상 특징 + k-NN 거리 기반 고장 소리 판정기 (10초 단위 판정).

  정상 운전 녹음
    -> 세탁 단계별 구간 분리 (센서 라벨)
    -> 10초 창마다 특징 추출: 로그-멜 128밴드(10초 중앙값) + 주파수 대역 에너지 6개
    -> 단계별 정상 특징 저장 (bank)
    -> 새 10초 창과 같은 단계 정상 특징 사이의 k-NN 평균 거리
    -> 단계별 기준(정상 거리 분포의 백분위수) 초과 여부 + 지속 여부(최근 N창 중 M창 초과)

기준값(백분위수)과 지속 규칙은 정하지 않고 후보별 성능표를 만든다 (함께 정하기 위함).
평가는 세탁 회차 단위 교차검증: 정상 회차를 5등분해 4/5로 bank·기준 학습, 나머지 정상 1/5 + 고장 전체로 평가.

사용법: python detector.py [동일설정|주평가] [raw|drain]
"""
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from common import RESULT_DIR, SR, N_MELS
from dataset import MODEL_PHASES, SEG_SEC, cycle_segments, load_index

import librosa

K = 5
PCTS = [95, 99, 99.5, 99.9]
RULES = [(1, 1), (2, 2), (2, 3), (3, 5)]       # (M, N): 최근 N개 창 중 M개 이상 기준 초과 -> 경보
BANDS = [(20, 100), (100, 200), (200, 500), (500, 1000), (1000, 2000), (2000, 5500)]
MEL_F = librosa.mel_frequencies(N_MELS + 2, fmin=0, fmax=SR / 2)[1:-1]
N_REPEAT, N_FOLD = 3, 5


def band_energy(mel_db):
    P = 10 ** (mel_db / 10)
    return np.stack([10 * np.log10(P[:, (MEL_F >= lo) & (MEL_F < hi)].sum(1) + 1e-10)
                     for lo, hi in BANDS], axis=1)


def build_windows(subset, norm):
    idx = load_index(subset)
    rows, X = [], []
    for _, r in idx.iterrows():
        f, p, s = cycle_segments(r.cycle_id, norm, return_starts=True)
        X.append(np.hstack([f, band_energy(f)]))
        rows.append(pd.DataFrame({"cycle_id": r.cycle_id, "phase": p, "start": s, "label": r.label,
                                  "setup": r["녹음설정"]}))
    win = pd.concat(rows, ignore_index=True)
    return idx, np.vstack(X).astype(np.float32), win


class PhaseKNN:
    """단계별 정상 bank. 거리 = 표준화 공간에서 가장 가까운 정상 창 K개까지 평균 거리."""

    def fit(self, X, phase, cycle):
        self.m = {}
        for p in np.unique(phase):
            mp = phase == p
            if mp.sum() < 30:
                continue
            sc = StandardScaler().fit(X[mp])
            Z = sc.transform(X[mp])
            self.m[p] = (sc, NearestNeighbors(n_neighbors=K).fit(Z))
        # 기준값 보정용 거리: 학습 정상 회차를 5묶음으로 나눠, 각 창을 '자기 묶음이 빠진 bank'로 거리 계산
        self.calib = {p: [] for p in self.m}
        ucyc = np.unique(cycle)
        for tr, te in KFold(5, shuffle=True, random_state=0).split(ucyc):
            mtr, mte = np.isin(cycle, ucyc[tr]), np.isin(cycle, ucyc[te])
            for p in self.m:
                a, b = mtr & (phase == p), mte & (phase == p)
                if a.sum() < K or b.sum() == 0:
                    continue
                sc = StandardScaler().fit(X[a])
                nn = NearestNeighbors(n_neighbors=K).fit(sc.transform(X[a]))
                self.calib[p].append(nn.kneighbors(sc.transform(X[b]))[0].mean(1))
        self.thr = {p: {q: float(np.percentile(np.concatenate(v), q)) for q in PCTS}
                    for p, v in self.calib.items() if v}
        return self

    def distance(self, X, phase):
        d = np.full(len(X), np.nan)
        for p, (sc, nn) in self.m.items():
            mp = phase == p
            if mp.any():
                d[mp] = nn.kneighbors(sc.transform(X[mp]))[0].mean(1)
        return d


def apply_rule(exceed, M, N):
    """시간 순서의 창별 초과 여부 -> 최근 N창 중 M창 이상 초과면 경보."""
    e = exceed.astype(int)
    c = np.convolve(e, np.ones(N, int), mode="full")[:len(e)]
    return c >= M


def evaluate(subset, norm):
    idx, X, win = build_windows(subset, norm)
    normal = idx[idx.label == 0].cycle_id.values
    faulty = idx[idx.label == 1].cycle_id.values
    rule_rows, score_rows = [], []
    for rep in range(N_REPEAT):
        for f, (tr, te) in enumerate(KFold(N_FOLD, shuffle=True, random_state=rep).split(normal)):
            mtr = win.cycle_id.isin(normal[tr]).values
            det = PhaseKNN().fit(X[mtr], win.phase.values[mtr], win.cycle_id.values[mtr])
            test_c = set(normal[te]) | set(faulty)
            mte = win.cycle_id.isin(test_c).values & win.phase.isin(list(det.thr)).values
            w = win[mte].copy()
            w["dist"] = det.distance(X[mte], w.phase.values)
            for q in PCTS:
                w[f"ratio_{q}"] = w.dist / w.phase.map(lambda p: det.thr[p][q])
            w["repeat"], w["fold"] = rep, f
            score_rows.append(w)
            for q in PCTS:
                for M, N in RULES:
                    for cid, g in w.sort_values("start").groupby("cycle_id"):
                        alarm = apply_rule((g[f"ratio_{q}"] > 1).values, M, N)
                        onsets = int((np.diff(np.r_[0, alarm.astype(int)]) == 1).sum())
                        first = g.start.values[np.argmax(alarm)] / 60 if alarm.any() else np.nan
                        rule_rows.append({"repeat": rep, "fold": f, "pct": q, "rule": f"{M}/{N}",
                                          "cycle_id": cid, "label": int(g.label.iloc[0]),
                                          "setup": g.setup.iloc[0], "windows": len(g),
                                          "alarm_windows": int(alarm.sum()), "alarm_events": onsets,
                                          "first_alarm_min": first})
    return idx, pd.concat(score_rows), pd.DataFrame(rule_rows)


def summarize(scores, rules):
    """기준값 x 지속 규칙별 성능표 (교차검증 반복 평균)."""
    hours = rules.windows * SEG_SEC / 3600
    rules = rules.assign(hours=hours)
    out = []
    for (q, rule), g in rules.groupby(["pct", "rule"]):
        n, fl = g[g.label == 0], g[g.label == 1]
        out.append({
            "기준(정상 거리 백분위)": q, "지속 규칙(M/N창)": rule,
            "정상: 10초 창 오경보율 %": round(100 * n.alarm_windows.sum() / n.windows.sum(), 2),
            "정상: 경보 1번 이상 난 회차 %": round(100 * (n.alarm_events > 0).mean(), 1),
            "정상: 시간당 오경보 횟수": round(n.alarm_events.sum() / n.hours.sum(), 2),
            "고장: 10초 창 검출률 %": round(100 * fl.alarm_windows.sum() / fl.windows.sum(), 1),
            "고장: 경보 난 회차 %": round(100 * (fl.alarm_events > 0).mean(), 1),
            "고장: 첫 경보까지 (분, 중앙값)": round(float(fl.first_alarm_min.median()), 1),
        })
    table = pd.DataFrame(out)
    # 10초 창 하나 판정 성능 (지속 규칙 없이): 거리/기준99 점수의 AUC, 단계별
    auc = {"전체": roc_auc_score(scores.label, scores["ratio_99"])}
    for p in MODEL_PHASES:
        s = scores[scores.phase == p]
        if s.label.nunique() == 2:
            auc[p] = roc_auc_score(s.label, s["ratio_99"])
    return table, auc


def main():
    subset = sys.argv[1] if len(sys.argv) > 1 else "동일설정"
    norm = sys.argv[2] if len(sys.argv) > 2 else "raw"
    out = RESULT_DIR / f"detector_{subset}_{norm}"
    out.mkdir(parents=True, exist_ok=True)
    idx, scores, rules = evaluate(subset, norm)
    table, auc = summarize(scores, rules)
    scores.to_csv(out / "window_scores.csv", index=False, encoding="utf-8-sig")
    rules.to_csv(out / "rule_cycles.csv", index=False, encoding="utf-8-sig")
    table.to_csv(out / "rule_table.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(f"[{subset} / {norm}] 회차:", idx.groupby('상태').size().to_dict())
    print("10초 창 하나 판정 AUC:", {k: round(v, 3) for k, v in auc.items()})
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
