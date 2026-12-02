"""STEP 23b. ②-c 개선 두 가지 검증: (1) 코스별 기준, (2) 범위 밖이 이어질 때만 사건.

기준 방식 (기기별, 시간순)
  machine: 처음 K회 세탁(코스 무관) → 단계별 범위 1개 (step21과 같은 방식)
  course : 코스(program_name)마다 그 코스의 처음 KC회 세탁 → 코스·단계별 범위. KC회 모이기 전 세탁은 판정 안 함(기준 수집)
  두 방식은 같은 세탁 집합(두 방식 모두 판정하는 세탁)에서 비교한다.
  임계값: 기준 세탁 하나씩 빼기 점수 99.5 백분위 (step21 CalibModel)
사건 규칙: 같은 단계에서 범위 밖 창이 M개 이상 이어짐(사이에 범위 안 창 1개까지 허용) → 사건 1건
평가
  A. 세탁 단위 오탐: 정상 녹음에서 사건이 1건 이상 난 세탁 비율 (M = 1, 2, 3, 5, 10)
  B. 대리 시험 (고장음 아님): 판정 세탁에 LG 정상 작동음 13종 중 하나를 30초 동안 이어서 섞어,
     섞은 구간에 사건이 나는 비율. '평소에 없던 소리가 이어지면 사건이 되는가'만 본다.
     같은 구간을 섞지 않고 다시 계산한 대조와 비교한다.
입력: outputs/dense/*.npz (step23a)
출력: outputs/step23_report.txt
"""
import _paths  # noqa: F401  experiments 하위 폴더를 import 경로에 추가
import numpy as np, pandas as pd, soundfile as sf
from common import OUT, SR, cycle_files, AUDIO_META
from step19_normal_range import lg_clip, ANOM, NORM_LG, STAGES
from step21_self_baseline_range import CalibModel
from step23a_dense_features import window_feats, D

K, KC = 10, 3
MS = [1, 2, 3, 5, 10]
M_INJ = 3                     # 대리 시험에서 쓰는 사건 규칙
SNRS = [0, -6]
N_INJ = 30                    # 기기별 대리 시험 세탁 수
MACHINES = ["KUBO-1_KBWM8321", "KUNFT_KWM5316", "becken_BWM5381IX", "becken-flt_BWM5381IX"]
rng = np.random.default_rng(0)


def load(cid):
    z = np.load(D / f"{cid}.npz")
    return z["F"], z["start"], z["stage"]


def fit(cycles):
    F, S, C = [], [], []
    for c in cycles:
        f, _, st = load(c)
        F.append(f[::2]); S.append(st[::2]); C.append(np.full(len(f[::2]), c))   # 절반만 써서 속도
    F, S, C = np.concatenate(F).astype(np.float64), np.concatenate(S), np.concatenate(C)
    S = np.array(STAGES, dtype=object)[S]
    return CalibModel().fit_cv(F, S, C)


def score(model, F, st):
    return model.score(F.astype(np.float64), np.array(STAGES, dtype=object)[st])


def runs(out, start, st, gap=1):
    """범위 밖 연속 구간 [(i0, i1, 길이)] — 같은 단계, 3초 간격, 범위 안 창 gap개까지 허용."""
    res, cur = [], None
    for i in np.argsort(start):
        if out[i]:
            if cur and st[i] == cur["st"] and start[i] - cur["last"] <= 3 * (gap + 1):
                cur["last"] = start[i]; cur["n"] += 1
            else:
                if cur: res.append(cur)
                cur = dict(first=start[i], last=start[i], n=1, st=st[i])
    if cur: res.append(cur)
    return res


def has_event(out, start, st, m, lo=None, hi=None):
    for r in runs(out, start, st):
        if r["n"] >= m and (lo is None or (r["last"] + 3 > lo and r["first"] < hi)):
            return True
    return False


if __name__ == "__main__":
    lines = []
    log = lambda s="": (print(s, flush=True), lines.append(s))
    am = pd.read_csv(AUDIO_META); am["cycle"] = am.file_name.str.replace(".wav", "", regex=False)
    am["t"] = pd.to_datetime(am.timestamp)
    am = am[am.cycle.map(lambda c: (D / f"{c}.npz").exists())].set_index("cycle")
    files = cycle_files()
    clips = {p: lg_clip(p) for p in ANOM + NORM_LG}
    log(f"②-c 개선 검증: 기기 기준(처음 {K}회) vs 코스별 기준(코스마다 처음 {KC}회), 사건 = 범위 밖 M창 이상 연속(3초×M)")
    for mch in MACHINES:
        a = am[am.machine == mch].sort_values("t")
        mbase = list(a.index[:K])
        cbase = a.groupby("program_name").head(KC)
        judged = [c for c in a.index if c not in set(cbase.index) and c not in set(mbase)]
        nc = a.program_name.value_counts()
        log(f"\n[{mch}] 세탁 {len(a)}, 코스 {len(nc)}개 (기준 {KC}회를 못 채운 코스 {int((nc <= KC).sum())}개)"
            f" → 두 방식 공통 판정 세탁 {len(judged)} ({len(judged) / len(a) * 100:.0f}%)")
        models = {"machine": fit(mbase)}
        for prog, g in cbase.groupby("program_name"):
            if len(g) == KC and (a.program_name == prog).sum() > KC:
                models[prog] = fit(list(g.index))
        res = {"machine": [], "course": []}
        cache = {}
        for c in judged:
            F, S, st = load(c)
            for mode in res:
                mdl = models["machine"] if mode == "machine" else models[a.loc[c, "program_name"]]
                out = score(mdl, F, st) > 1
                res[mode].append(dict(cycle=c, win=out.mean(), **{f"M{m}": has_event(out, S, st, m) for m in MS}))
            cache[c] = (F, S, st)
        for mode, rows in res.items():
            r = pd.DataFrame(rows)
            log(f"  {'기기 기준' if mode == 'machine' else '코스별 기준'}: 창 오탐 {r.win.mean() * 100:.1f}% | 사건 난 세탁 비율 "
                + ", ".join(f"M={m}({m * 3}초) {r[f'M{m}'].mean() * 100:.0f}%" for m in MS))
        # B. 대리 시험
        pick = rng.choice(judged, min(N_INJ, len(judged)), replace=False)
        hit = {(mode, snr): [] for mode in res for snr in SNRS + ["clean"]}
        for c in pick:
            F, S, st = cache[c]
            o = np.argsort(S); Ss, sts = S[o], st[o]
            ok = [i for i in range(len(Ss) - 20) if Ss[i + 19] - Ss[i] == 57 and (sts[i:i + 20] == sts[i]).all()]
            if not ok:
                continue
            i = ok[rng.integers(len(ok))]; t0 = int(Ss[i])
            y, _ = sf.read(files[c][0], start=t0 * SR, stop=(t0 + 60) * SR, dtype="float32")
            clip = clips[list(clips)[rng.integers(len(clips))]]
            lp = np.tile(clip, int(np.ceil(30 * SR / len(clip))))[:30 * SR]
            seg_rms = np.sqrt(np.mean(y[15 * SR:45 * SR] ** 2)); c_rms = np.sqrt(np.mean(lp ** 2)) + 1e-12
            keep = ~((S >= t0) & (S < t0 + 60))
            for snr in ["clean"] + SNRS:
                yy = y.copy()
                if snr != "clean":
                    yy[15 * SR:45 * SR] += lp * seg_rms / c_rms * 10 ** (snr / 20)
                f, s = window_feats(yy, t0)
                Fm = np.concatenate([F[keep], np.array(f, np.float32)]); Sm = np.concatenate([S[keep], s])
                stm = np.concatenate([st[keep], np.full(len(s), sts[i])])
                for mode in res:
                    mdl = models["machine"] if mode == "machine" else models[a.loc[c, "program_name"]]
                    out = score(mdl, Fm, stm) > 1
                    hit[(mode, snr)].append(has_event(out, Sm, stm, M_INJ, t0 + 15, t0 + 45))
        for mode in res:
            log(f"  대리 시험({'기기' if mode == 'machine' else '코스별'}, M={M_INJ}, 30초 섞음, 세탁 {len(hit[(mode, 'clean')])}): "
                + ", ".join(f"{'섞지 않음(대조)' if s == 'clean' else f'SNR {s:+d} dB'} {np.mean(hit[(mode, s)]) * 100:.0f}%" for s in ["clean"] + SNRS))
    (OUT / "step23_report.txt").write_text("\n".join(lines), encoding="utf-8")
