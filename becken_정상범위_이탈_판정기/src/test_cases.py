"""시험 케이스: 정상 소리만 배운 이상음 판정기가 여러 상황에서 어떻게 반응하는지 확인.

판정기: 3단계(급수/세탁/탈수), 10초 조각, k-NN 거리와 GMM 확률 두 점수,
        정상 보정 점수로 만든 p값 < 0.005 (= 정상 99.5% 지점 밖) 가 2번 연속이면 경보.

A. 정상 (경보가 나면 안 됨)
   N-1 학습에 안 쓴 정상 (16℃ 30회, 5묶음 교차검증)
   N-2 다른 실내 온도의 정상 (25℃ 23회, 32℃ 4회) - 정상 30회 전체로 만든 판정기
   N-3 정상 + 생활 소음 (300~3400Hz, 5~30초씩 무작위로 켜짐, 전체의 약 30%)
   N-4 전체 크기만 바뀜 (센서 증폭 변화 ±3, ±6dB)
B. 실제 고장 (정상 30회 전체로 만든 판정기)
   F-1 고장 A (녹음 설정 같음, 16℃ 10회)
   F-2 고장 B (녹음 설정 바뀐 뒤, 16℃ 25회) - 녹음 설정 차이가 섞임
   F-3 다른 온도의 고장 (32℃ 녹음 설정 A 32회 등)
C. 고장 소리를 섞어 만든 케이스 (학습에 안 쓴 정상 세탁에 섞음, N-1과 같은 교차검증)
   S-1 베어링 마모: 드럼이 도는 단계에서 200~2000Hz 가 X dB 커짐
   S-2 모터·인버터 "삐~": 1500Hz 순음, 그 멜 칸이 X dB 커짐
   S-3 충격음 반복(지지대·균형추): 탈수에서 1000~5500Hz 가 X dB 커짐
   S-4 배수 펌프 마모: 배수에서 100~300Hz 가 X dB 커짐
   S-5 탈수 속도 저하: 탈수 소리 주파수를 s% 낮춤
   S-6 끊겼다 났다 하는 고장: S-1 을 20초 켜고 40초 끄기 반복
   S-8 짧은 충격음(동전 딸깍): 0.1초, 주변보다 20dB 큰 소리를 N초마다 (② 는 잡지 않아야 정상)
D. 단계 정보 오류
   D-1 단계 경계가 ±30초, ±60초 어긋나게 들어옴

2차 판단 (경보 후보를 한 번 더 거름)
   (가) 크기 변화 검사: 조각마다 전체 크기(멜 평균)를 뺀 '모양' 판정기를 하나 더 만든다.
        원래·모양 둘 다 기준 밖일 때만 고장 후보. 원래만 기준 밖이면 '크기만 변함'(센서 점검) 표시.
   (라) 반복 확인: 세탁 3번 중 2번 이상, 같은 단계에서 경보가 나면 '고장 의심'.
        같은 조건 세탁들에서 3번을 고르는 모든 조합으로 확률을 센다 (세탁끼리 독립이라고 가정).

섞는 방법: 특징 파일의 1초 멜 파워에 섞을 소리의 파워를 더한다.
          섞는 소리와 원래 소리는 서로 관련이 없으므로 1초 평균 파워는 더해진다.
          "X dB 커짐" = 그 단계 평소(중앙값) 세기 기준으로 그 대역이 X dB 커지도록 더함.
          참고: 실제 고장 A 는 정상보다 단계·대역에 따라 약 2~9dB 컸다 (band_diff.csv).

출력: outputs/results/test_cases/ (summary.txt, results.csv, cycles.csv)
      outputs/figures/test_cases/T1_sensitivity.png
사용법: python test_cases.py
"""
import time
import zlib
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from common import FEAT_DIR, N_FFT, N_MELS, PHASES, RESULT_DIR, SR
from dataset import load_index
from detector import MEL_F, apply_rule
from make_figures import C, FIG, plt
from realtime import MEL_FB, segments
from unsupervised_test import fit_phase, p_value

GROUPS = "3"
ALPHA = 0.005                     # p < 0.005 = 정상 99.5% 지점 밖
RULE = (2, 2)                     # 2번 연속
ROTATE = ("세탁", "헹굼", "탈수")  # 드럼이 도는 단계 (6단계 이름)
ALL6 = ("급수", "가열", "세탁", "헹굼", "배수", "탈수")
SCORES = ("knn", "gmm")
OUT = RESULT_DIR / "test_cases"
FIG_OUT = FIG / "test_cases"

# 합격 기준 (정상 계열)
FA_PER_H, FA_CYCLE = 0.2, 20.0


# ---------------------------------------------------------------- 데이터
def load(cid):
    z = np.load(FEAT_DIR / f"{cid}.npz")
    return z["mel"].astype(np.float32), np.array(PHASES, dtype=object)[z["phase"]]


def to_p(m):
    return 10 ** (m / 10)


def to_db(P):
    # to_p(mel) 에는 이미 특징 계산 때의 +1e-10 이 들어 있으므로 다시 더하지 않는다 (섞지 않은 칸은 그대로)
    return 10 * np.log10(np.maximum(P, 1e-20))


def band(lo, hi):
    return (MEL_F >= lo) & (MEL_F < hi)


def rng_for(cid, tag):
    return np.random.default_rng(zlib.crc32(f"{cid}|{tag}".encode()))


# ---------------------------------------------------------------- 섞기
def add_band(mel, ph, phases, lo, hi, db, on=None):
    """phases(6단계 이름) 구간에서 [lo, hi) 대역이 그 단계 평소 세기 기준 db 만큼 커지게 파워를 더함."""
    in_ph = np.isin(ph, list(phases))
    m = in_ph if on is None else in_ph & on
    if not m.any():
        return mel
    P, b = to_p(mel), band(lo, hi)
    ref = np.median(P[in_ph][:, b], axis=0)
    P[np.ix_(m, b)] += ref * (10 ** (db / 10) - 1)
    return to_db(P)


def add_band_each(mel, ph, lo, hi, db, on=None):
    """단계마다 따로 그 단계 평소 세기 기준으로 add_band."""
    for p in ALL6:
        mel = add_band(mel, ph, (p,), lo, hi, db, on)
    return mel


def add_tone(mel, ph, phases, f, db):
    """순음 f Hz: 가장 많이 받는 멜 칸이 그 단계 평소 세기 기준 db 만큼 커지게."""
    m = np.isin(ph, list(phases))
    if not m.any():
        return mel
    col = MEL_FB[:, int(round(f * N_FFT / SR))]
    k = int(col.argmax())
    P = to_p(mel)
    P[m] += (col / col[k]) * np.median(P[m, k]) * (10 ** (db / 10) - 1)
    return to_db(P)


def shift_freq(mel, ph, phases, s):
    """회전이 s 비율 느려짐 -> 소리 주파수가 (1-s) 배. 새 값(f) = 원래 값(f/(1-s))."""
    m = np.isin(ph, list(phases))
    pos = np.interp(MEL_F / (1 - s), MEL_F, np.arange(len(MEL_F)))
    lo = np.clip(np.floor(pos).astype(int), 0, len(MEL_F) - 2)
    fr = pos - lo
    out = mel.copy()
    out[m] = mel[m][:, lo] * (1 - fr) + mel[m][:, lo + 1] * fr
    return out


def clicks(mel, ph, every):
    """0.1초짜리, 주변보다 20dB 큰 1000~5500Hz 충격음을 every 초마다 -> 그 1초 평균 파워에 +ref*100*0.1."""
    on = (np.arange(len(mel)) % every) == every // 2
    P, b = to_p(mel), band(1000, 5500)
    run = ph != "정지"
    ref = np.median(P[run][:, b], axis=0)
    P[np.ix_(on & run, b)] += ref * 100 * 0.1
    return to_db(P)


def household(mel, ph, db, cid):
    """생활 소음: 300~3400Hz, 5~30초씩 무작위로 켜짐 (켜짐 사이 10~70초, 전체의 약 30%)."""
    r, T = rng_for(cid, "household"), len(mel)
    on, t = np.zeros(T, bool), 0
    while t < T:
        t += int(r.integers(10, 71))
        d = int(r.integers(5, 31))
        on[t:t + d] = True
        t += d
    return add_band_each(mel, ph, 300, 3400, db, on)


def shift_phase(ph, s):
    """단계 정보가 s초 늦게(+) / 빠르게(-) 바뀌어 들어옴."""
    if s > 0:
        return np.r_[np.repeat(ph[:1], s), ph[:-s]]
    return np.r_[ph[-s:], np.repeat(ph[-1:], -s)]


ON_20_40 = lambda T: (np.arange(T) % 60) < 20


def synthetic_cases():
    """(케이스, 설명, 기대, 수준 표시, 수준 값, 함수(mel, ph, cid) -> (mel, ph))"""
    cs = [("N-1", "학습에 안 쓴 정상", "경보 없음", "-", 0, lambda m, p, c: (m, p))]
    for g in (-6, -3, 3, 6):
        cs.append(("N-4", "전체 크기 변화 (센서 증폭)", "경보 없음", f"{g:+d}dB", g,
                   lambda m, p, c, g=g: (m + g, p)))
    for db in (3, 6, 10):
        cs.append(("N-3", "생활 소음 300~3400Hz (약 30% 시간)", "경보 없음", f"+{db}dB", db,
                   lambda m, p, c, db=db: (household(m, p, db, c), p)))
    for db in (1, 2, 3, 6, 10):
        cs.append(("S-1", "베어링 마모: 회전 단계 200~2000Hz", "경보", f"+{db}dB", db,
                   lambda m, p, c, db=db: (add_band(m, p, ROTATE, 200, 2000, db), p)))
        cs.append(("S-2", "모터·인버터 삐~: 1500Hz 순음", "경보", f"+{db}dB", db,
                   lambda m, p, c, db=db: (add_tone(m, p, ROTATE, 1500, db), p)))
        cs.append(("S-3", "충격음 반복: 탈수 1000~5500Hz", "경보", f"+{db}dB", db,
                   lambda m, p, c, db=db: (add_band(m, p, ("탈수",), 1000, 5500, db), p)))
        cs.append(("S-4", "배수 펌프 마모: 배수 100~300Hz", "경보", f"+{db}dB", db,
                   lambda m, p, c, db=db: (add_band(m, p, ("배수",), 100, 300, db), p)))
    for s in (1, 2, 3, 5):
        cs.append(("S-5", "탈수 속도 저하 (주파수 낮아짐)", "②는 약하게 (rpm 방법 몫)", f"-{s}%", s,
                   lambda m, p, c, s=s: (shift_freq(m, p, ("탈수",), s / 100), p)))
    for db in (3, 6, 10):
        cs.append(("S-6", "끊겼다 났다: S-1을 20초 켜고 40초 끄기", "경보", f"+{db}dB", db,
                   lambda m, p, c, db=db: (add_band(m, p, ROTATE, 200, 2000, db, ON_20_40(len(m))), p)))
    for ev in (60, 20, 5, 2):
        cs.append(("S-8", "짧은 충격음 0.1초 +20dB (동전 딸깍)", "② 경보 없음 (① 몫)", f"{ev}초마다", ev,
                   lambda m, p, c, ev=ev: (clicks(m, p, ev), p)))
    for s in (-60, -30, 30, 60):
        cs.append(("D-1", "단계 경계 어긋남", "경보 없음", f"{s:+d}초", s,
                   lambda m, p, c, s=s: (m, shift_phase(p, s))))
    return cs


# ---------------------------------------------------------------- 판정기
def shape(X):
    """(가) 크기 변화 검사용: 조각마다 전체 크기(멜 128칸 평균 dB)를 뺀 '모양'.
    대역 에너지도 같은 값을 빼므로, 모든 주파수가 같은 만큼 커지거나 작아지면 값이 그대로다."""
    return X - X[:, :N_MELS].mean(1, keepdims=True)


# 변형: "" = 지금 판정기, "_g" = (가) 원래·모양 둘 다 기준 밖일 때만 고장 후보,
#       "_lv" = 원래만 기준 밖이고 모양은 정상 = '크기만 변함' (센서 점검 표시)
VARIANTS = ("", "_g", "_lv")


class Detector:
    def __init__(self, cids):
        X, P, cyc = [], [], []
        for cid in cids:
            f, p, _ = segments(*load(cid), GROUPS)
            X.append(f), P.append(p), cyc.append(np.full(len(p), cid, dtype=object))
        X, P, cyc = np.vstack(X), np.concatenate(P), np.concatenate(cyc)
        self.m, self.ms = {}, {}
        for p in np.unique(P):
            mp = P == p
            self.m[p] = fit_phase(X[mp], cyc[mp])
            self.ms[p] = fit_phase(shape(X[mp]), cyc[mp])

    def judge(self, mel, ph):
        X, P, S = segments(mel, ph, GROUPS)
        Xs = shape(X)
        pv = {k + s: np.ones(len(P)) for k in SCORES for s in ("", "_s")}
        for p in self.m:
            mp = P == p
            if not mp.any():
                continue
            for suf, models, XX in (("", self.m, X), ("_s", self.ms, Xs)):
                model, cal = models[p]
                d, n = model.score(XX[mp])
                pv["knn" + suf][mp], pv["gmm" + suf][mp] = p_value(cal["knn"], d), p_value(cal["gmm"], n)
        res = {"windows": len(P)}
        for k in SCORES:
            o, s = pv[k] < ALPHA, pv[k + "_s"] < ALPHA
            for var, e in zip(VARIANTS, (o, o & s, o & ~s)):
                a = apply_rule(e, *RULE)
                res[f"{k}{var}_exceed"] = float(e.mean()) if len(e) else np.nan
                res[f"{k}{var}_alarm"] = bool(a.any())
                res[f"{k}{var}_onsets"] = int((np.diff(np.r_[0, a.astype(int)]) == 1).sum())
                res[f"{k}{var}_first_min"] = S[np.argmax(a)] / 60 if a.any() else np.nan
                res[f"{k}{var}_phases"] = "|".join(sorted(set(P[a])))
        return res


def repeat_rate(phase_sets):
    """(라) 반복 확인: 같은 조건의 세탁 3번을 고르는 모든 조합 중,
    3번 중 2번 이상 '같은 단계'에서 경보가 난 조합의 비율(%) = 세탁 3번 뒤 '고장 의심'이 될 확률."""
    sets = [set(x.split("|")) - {""} for x in phase_sets]
    if len(sets) < 3:
        return np.nan
    ph = sorted(set().union(*sets))
    if not ph:
        return 0.0
    A = np.array([[p in s for p in ph] for s in sets])
    comb = np.array(list(combinations(range(len(sets)), 3)))
    return float((A[comb].sum(1) >= 2).any(1).mean() * 100)


# ---------------------------------------------------------------- 실행
def summarize(df):
    rows = []
    keys = ["case", "desc", "expect", "level", "level_v"]
    for key, g in df.groupby(keys, sort=False):
        r = dict(zip(keys, key))
        r["세탁 수"] = len(g)
        hours = g.windows.sum() * 10 / 3600
        for k in SCORES:
            for var in VARIANTS:
                kv = k + var
                r[f"{kv} 경보 난 세탁%"] = round(g[f"{kv}_alarm"].mean() * 100, 1)
                r[f"{kv} 시간당 경보"] = round(g[f"{kv}_onsets"].sum() / hours, 2)
                r[f"{kv} 첫 경보(분)"] = round(g[f"{kv}_first_min"].median(), 1)
                r[f"{kv} 기준 밖 조각%"] = round(g[f"{kv}_exceed"].mean() * 100, 2)
            r[f"{k} 3번중2번%"] = round(repeat_rate(g[f"{k}_phases"].tolist()), 1)
            r[f"{k}_g 3번중2번%"] = round(repeat_rate(g[f"{k}_g_phases"].tolist()), 1)
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    idx = load_index("all")
    temp, setup = "실내온도", "녹음설정"
    base = idx[(idx[temp] == 16) & (idx[setup] == "A")]
    normal = base[base.label == 0].cycle_id.values
    rows = []

    # A·C·D: 정상 30회 5묶음 교차검증, 시험 묶음에 케이스 적용
    cases = synthetic_cases()
    for fold, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=0).split(normal)):
        print(f"[교차검증 {fold + 1}/5] 학습 정상 {len(tr)}회, 시험 정상 {len(te)}회 x 케이스 {len(cases)}개"
              f"  ({time.time() - t0:.0f}초)", flush=True)
        det = Detector(normal[tr])
        for cid in normal[te]:
            mel, ph = load(cid)
            for case, desc, expect, lv, lvv, fn in cases:
                m2, p2 = fn(mel, ph, cid)
                rows.append({"case": case, "desc": desc, "expect": expect, "level": lv, "level_v": lvv,
                             "cycle_id": cid, "fold": fold, **det.judge(m2, p2)})

    # A·B: 정상 30회 전체로 만든 판정기에 바깥 데이터
    print(f"[전체 판정기] 정상 30회 전체로 학습  ({time.time() - t0:.0f}초)", flush=True)
    det = Detector(normal)
    ext = [
        ("F-1", "고장 A (16℃, 녹음 설정 같음)", "경보", (idx.label == 1) & (idx[temp] == 16) & (idx[setup] == "A")),
        ("F-2", "고장 B (16℃, 녹음 설정 바뀐 뒤)", "경보 (설정 차이 섞임)", (idx.label == 1) & (idx[temp] == 16) & (idx[setup] == "B")),
        ("N-2", "다른 온도의 정상 25℃", "경보 없음", (idx.label == 0) & (idx[temp] == 25)),
        ("N-2", "다른 온도의 정상 32℃", "경보 없음", (idx.label == 0) & (idx[temp] == 32)),
        ("F-3", "다른 온도의 고장 25℃ 설정 A", "경보", (idx.label == 1) & (idx[temp] == 25) & (idx[setup] == "A")),
        ("F-3", "다른 온도의 고장 32℃ 설정 A", "경보", (idx.label == 1) & (idx[temp] == 32) & (idx[setup] == "A")),
        ("F-3", "다른 온도의 고장 25℃ 설정 B", "경보 (설정 차이 섞임)", (idx.label == 1) & (idx[temp] == 25) & (idx[setup] == "B")),
        ("F-3", "다른 온도의 고장 32℃ 설정 B", "경보 (설정 차이 섞임)", (idx.label == 1) & (idx[temp] == 32) & (idx[setup] == "B")),
    ]
    for case, desc, expect, m in ext:
        for cid in idx[m].cycle_id:
            rows.append({"case": case, "desc": desc, "expect": expect, "level": "-", "level_v": 0,
                         "cycle_id": cid, "fold": -1, **det.judge(*load(cid))})

    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "cycles.csv", index=False, encoding="utf-8-sig")
    res = summarize(df)
    res.to_csv(OUT / "results.csv", index=False, encoding="utf-8-sig")
    write_summary(res)
    figure(res)
    figure2(res)
    print(f"끝 ({time.time() - t0:.0f}초) -> {OUT}")


def verdict(r, k, base):
    c = r["case"]
    alarm, per_h, first = r[f"{k} 경보 난 세탁%"], r[f"{k} 시간당 경보"], r[f"{k} 첫 경보(분)"]
    if c.startswith(("N-", "D-")) or c == "S-8":
        return "합격" if (per_h <= FA_PER_H and alarm <= FA_CYCLE) else "불합격"
    if c == "F-1":
        return "합격" if (alarm == 100 and first <= 5) else "불합격"
    return f"정상보다 +{alarm - base:.0f}%p"


REPEAT_OK = 5.0      # 정상 계열: 세탁 3번 뒤 '고장 의심'이 될 확률 5% 이하면 합격


def write_summary(res):
    base = {k: res[res.case == "N-1"][f"{k} 경보 난 세탁%"].iloc[0] for k in SCORES}
    lines = ["시험 케이스 결과 (3단계, p<0.005 2번 연속 경보, 정상 학습은 16℃ 녹음 설정 A)",
             f"정상 계열 합격 기준: 시간당 경보 {FA_PER_H}회 이하, 경보 난 세탁 {FA_CYCLE:.0f}% 이하",
             "열: 경보 난 세탁% / 시간당 경보 / 첫 경보(분, 중앙값) / 기준 밖 조각% / 판정", ""]
    for case, g in res.groupby("case", sort=False):
        lines.append(f"[{case}] {g.desc.iloc[0]}  (기대: {g.expect.iloc[0]})")
        for _, r in g.iterrows():
            lab = r.level if r.level != "-" else r.desc
            parts = [f"{k}: {r[f'{k} 경보 난 세탁%']:5.1f}% / {r[f'{k} 시간당 경보']:5.2f} / "
                     f"{r[f'{k} 첫 경보(분)']:6.1f} / {r[f'{k} 기준 밖 조각%']:5.2f}% / {verdict(r, k, base[k])}"
                     for k in SCORES]
            lines.append(f"  {lab:<28} n={r['세탁 수']:<3} " + " | ".join(parts))
        lines.append("")

    # 2차 판단 비교 (k-NN, 실시간 판정기와 같은 점수)
    k = "knn"
    lines += ["", "=" * 100,
              "2차 판단 비교 (k-NN)",
              "  지금      : 세탁 1회 안에서 2번 연속 기준 밖 -> 경보",
              "  (가)      : 원래 판정기와 '크기를 뺀 모양' 판정기가 둘 다 기준 밖일 때만 고장 후보",
              "              원래만 기준 밖 = '크기만 변함' -> 센서 점검 표시 (고장 경보 아님)",
              "  (가)+(라) : 세탁 3번 중 2번 이상, 같은 단계에서 (가) 경보 -> '고장 의심'",
              f"  정상 계열 합격: 세탁 1회 기준은 경보 난 세탁 {FA_CYCLE:.0f}% 이하, 3번 중 2번 기준은 {REPEAT_OK:.0f}% 이하",
              "",
              f"  {'케이스':<44}{'지금':>12}{'(가)':>12}{'크기만변함':>12}{'(라)만':>12}{'(가)+(라)':>12}",
              f"  {'':<44}{'경보난세탁%':>12}{'경보난세탁%':>12}{'표시난세탁%':>12}{'3번중2번%':>12}{'3번중2번%':>12}"]
    for _, r in res.iterrows():
        lab = f"{r.case} {r.desc[:22]} {r.level if r.level != '-' else ''}".strip()
        normal_like = r.case.startswith(("N-", "D-")) or r.case == "S-8"
        mark = ""
        if normal_like:
            mark = "  합격" if r[f"{k}_g 3번중2번%"] <= REPEAT_OK else "  불합격"
        lines.append(f"  {lab:<44}{r[f'{k} 경보 난 세탁%']:>12.1f}{r[f'{k}_g 경보 난 세탁%']:>12.1f}"
                     f"{r[f'{k}_lv 경보 난 세탁%']:>12.1f}{r[f'{k} 3번중2번%']:>12.1f}{r[f'{k}_g 3번중2번%']:>12.1f}{mark}")
    (OUT / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def figure(res):
    FIG_OUT.mkdir(parents=True, exist_ok=True)
    panels = [("S-1", "베어링 마모\n회전 단계 200~2000Hz", "커진 크기 (dB)"),
              ("S-2", "모터·인버터 삐~\n1500Hz 순음", "커진 크기 (dB)"),
              ("S-3", "충격음 반복\n탈수 1000~5500Hz", "커진 크기 (dB)"),
              ("S-4", "배수 펌프 마모\n배수 100~300Hz", "커진 크기 (dB)"),
              ("S-6", "끊겼다 났다\nS-1을 20초 켜고 40초 끔", "커진 크기 (dB)"),
              ("S-5", "탈수 속도 저하", "느려진 정도 (%)")]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.3 * len(panels), 3.6), sharey=True)
    for ax, (case, title, xl) in zip(axes, panels):
        g = res[res.case == case].sort_values("level_v")
        for k, ls, name in [("knn", "-", "k-NN 거리"), ("gmm", "--", "GMM 확률")]:
            ax.plot(g.level_v, g[f"{k} 경보 난 세탁%"], ls, marker="o", color=C[1], lw=1.6,
                    ms=4, alpha=1 if k == "knn" else 0.6, label=name)
            ax.axhline(res[res.case == "N-1"][f"{k} 경보 난 세탁%"].iloc[0], color=C[0], ls=ls, lw=1,
                       alpha=1 if k == "knn" else 0.6)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel(xl)
        ax.set_ylim(-3, 103)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("경보 난 세탁 (%)")
    h, l = axes[0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], color=C[0], lw=1))
    l.append("섞기 전 정상 (오경보)")
    fig.legend(h, l, loc="upper right", ncol=3, fontsize=9, frameon=False)
    fig.suptitle("섞어 만든 고장 크기별 경보 (학습에 안 쓴 정상 30회에 섞음)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(FIG_OUT / "T1_sensitivity.png", dpi=150)
    plt.close(fig)


def figure2(res):
    """2차 판단 비교: 정상 계열(낮을수록 좋음)과 고장 계열(높을수록 좋음)."""
    pick = [("N-1", "-", "정상"), ("N-4", "-6dB", "센서 크기 -6dB"), ("N-4", "+3dB", "센서 크기 +3dB"),
            ("N-4", "+6dB", "센서 크기 +6dB"), ("N-3", "+3dB", "생활 소음 +3dB"), ("N-3", "+10dB", "생활 소음 +10dB"),
            ("S-8", "5초마다", "딸깍 5초마다"), ("D-1", "+60초", "단계 60초 어긋남"), ("N-2", "다른 온도의 정상 25℃", "정상 25℃"),
            (None, None, None),
            ("S-1", "+1dB", "베어링 +1dB"), ("S-1", "+2dB", "베어링 +2dB"), ("S-3", "+6dB", "충격음 +6dB"),
            ("S-6", "+6dB", "끊김 +6dB"), ("S-4", "+6dB", "배수 펌프 +6dB"),
            ("F-1", "고장 A (16℃, 녹음 설정 같음)", "실제 고장 A 16℃"), ("F-3", "다른 온도의 고장 32℃ 설정 A", "실제 고장 32℃")]
    labels, vals = [], []
    for case, lv, name in pick:
        if case is None:
            labels.append(""), vals.append((np.nan,) * 3)
            continue
        r = res[(res.case == case) & ((res.level == lv) | (res.desc == lv))].iloc[0]
        labels.append(name)
        vals.append((r["knn 경보 난 세탁%"], r["knn_g 경보 난 세탁%"], r["knn_g 3번중2번%"]))
    vals = np.array(vals, float)
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(13, 4.6))
    names = ["지금 (세탁 1회 경보)", "(가) 크기 변화 검사 (세탁 1회 경보)", "(가)+(라) 3번 중 2번 반복 → 고장 의심"]
    colors = ["#c9c9c9", "#7fb1ea", "#257de0"]
    for i in range(3):
        ax.bar(x + (i - 1) * 0.27, vals[:, i], 0.27, color=colors[i], label=names[i])
    sep = labels.index("")
    ax.axvline(sep, color="#191919", lw=0.8)
    ax.text(sep - 0.3, 104, "← 정상인데 경보 (낮을수록 좋음)", ha="right", fontsize=9)
    ax.text(sep + 0.3, 104, "고장인데 경보 (높을수록 좋음) →", ha="left", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=9)
    ax.set_ylabel("%")
    ax.set_ylim(0, 112)
    ax.grid(axis="y", alpha=0.3)
    fig.legend(loc="upper right", ncol=3, fontsize=9, frameon=False)
    fig.suptitle("2차 판단 비교 (k-NN, 학습에 안 쓴 정상 30회에 섞음 / 실제 고장)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIG_OUT / "T2_second_check.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
