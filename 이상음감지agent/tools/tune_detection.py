"""②-c 탐지율 개선: 임계값 배율 α, 점수 평활 k, 연속 조건 M 조정 — 고르는 데이터와 보고하는 데이터를 나눈다.

규칙: 같은 단계에서 이어진 창 점수를 최근 k개 평균(k=1이면 평활 없음) → α를 넘는 창이 M개 이상 연속(사이 1창 끊김 허용) → 사건.
데이터
  MIMII(펌프·밸브, 기계 4대씩): 정상 60개를 4등분해 돌아가며 기준 45 / 시험 15 → 정상 60개 모두로 오탐, 고장 15개로 탐지.
    60초 스트림(같은 상태 클립 6개 이어 붙임) 단위로 사건 여부. 상태별 스트림 40개.
  LARCO 정상기 3대: 최종 설정(누적 기준 + 재수집)의 각 판정 세탁 창 점수로 세탁 단위 오탐.
    (기준 갱신은 현재 규칙의 사건 판정을 따른 근사. 고른 설정은 tools/evaluate.py로 다시 확인한다.)
나누기: 고르기 = MIMII id_00·id_02 + becken / 보고 = MIMII id_04·id_06 + KUNFT·KUBO
고르는 조건: becken 세탁 오탐 ≤ 현재 설정 값, MIMII 정상 스트림 오탐 ≤ 2% → 그 안에서 MIMII 고장 탐지(펌프·밸브 평균) 최대
실행: python tools/tune_detection.py   출력: outputs/tune_detection.txt, outputs/tune_grid.csv
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd, soundfile as sf, librosa
from soundcare.config import CACHE, RESULTS, SR, DATA, AUDIO_META, DENSE_DIR, M_EVENT
from soundcare.features import window_feats, load_cached
from soundcare.normal_range import NormalRange
from soundcare.monitor import WasherMonitor
from soundcare.reference import cached_plateaus
from soundcare.events import runs

ALPHAS = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]
KS = [1, 3, 5]
MS = [3, 5]
N_STREAM, STREAM_CLIPS = 40, 6
TUNE_IDS, TEST_IDS = {"id_00", "id_02"}, {"id_04", "id_06"}
NORMALS = ["becken_BWM5381IX", "KUNFT_KWM5316", "KUBO-1_KBWM8321"]
rng = np.random.default_rng(3)


def smooth(score, start, stage, k):
    """같은 단계·3초 간격으로 이어진 구간 안에서 최근 k개 평균."""
    if k == 1:
        return score
    o = np.argsort(start); s, t, g = score[o], start[o], stage[o]
    out = np.empty_like(s); i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and t[j + 1] - t[j] == 3 and g[j + 1] == g[i]:
            j += 1
        seg = s[i:j + 1]
        out[i:j + 1] = pd.Series(seg).rolling(k, min_periods=1).mean().values
        i = j + 1
    res = np.empty_like(out); res[o] = out
    return res


def event(score, start, stage, a, k, m):
    sm = smooth(score, start, stage, k)
    return any(r["n"] >= m for r in runs(sm > a, start, stage))


def mimii_scores():
    """{(kind, id): {'normal': [창점수 배열...], 'abnormal': [...]}} — 정상은 4겹 회전, 고장은 각 겹 기준으로 채점."""
    out = {}
    for kind in ["pump", "valve"]:
        for d in sorted((DATA / "mimii" / kind).iterdir()):
            load = lambda p: window_feats(librosa.resample(sf.read(p, dtype="float32")[0], orig_sr=16000, target_sr=SR))[0]
            nor = [load(p) for p in sorted((d / "normal").glob("*.wav"))]
            ab = [load(p) for p in sorted((d / "abnormal").glob("*.wav"))]
            perm = rng.permutation(len(nor)); folds = np.array_split(perm, 4)
            res = {"normal": [], "abnormal": []}
            for te in folds:
                tr = [i for i in perm if i not in set(te)]
                F = np.concatenate([nor[i] for i in tr]); cyc = np.concatenate([np.full(len(nor[i]), i) for i in tr])
                nr = NormalRange(F, np.zeros(len(F), int), cyc)
                res["normal"] += [nr.score(nor[i], np.zeros(len(nor[i]), int)) for i in te]
                res["abnormal"] += [nr.score(f, np.zeros(len(f), int)) for f in ab]
            out[(kind, d.name)] = res
            print(f"  MIMII {kind} {d.name}: 정상 {len(res['normal'])}, 고장 채점 {len(res['abnormal'])}", flush=True)
    return out


def larco_scores():
    am = pd.read_csv(AUDIO_META); am["cycle"] = am.file_name.str.replace(".wav", "", regex=False)
    am["t"] = pd.to_datetime(am.timestamp).dt.tz_localize(None); am = am.set_index("cycle")
    pl = cached_plateaus(); out = {}
    for mch in NORMALS:
        order = sorted([c for c in am[am.machine == mch].index if (DENSE_DIR / f"{c}.npz").exists()], key=lambda c: am.loc[c, "t"])
        mon = WasherMonitor(safety=True); washes = []
        for c in order:
            F, S, st = load_cached(c); model = mon.sound.model
            r = mon.add_wash(c, am.loc[c, "t"], F, S, st, pl[pl.cycle == c].rpm.values)
            if r["sound_role"] == "judge":
                washes.append((model.score(F, st), S, st))
        out[mch] = washes
        print(f"  LARCO {mch}: 판정 세탁 {len(washes)}", flush=True)
    return out


if __name__ == "__main__":
    lines = []
    log = lambda s="": (print(s, flush=True), lines.append(s))
    log("②-c 탐지 개선 조정: α × 평활 k × 연속 M")
    mm, lw = mimii_scores(), larco_scores()
    streams = {}
    for key, res in mm.items():
        for cond in ["normal", "abnormal"]:
            pool = res[cond]
            streams[(key, cond)] = [np.concatenate([pool[i] for i in rng.integers(len(pool), size=STREAM_CLIPS)]) for _ in range(N_STREAM)]
    rows = []
    for a in ALPHAS:
        for k in KS:
            for m in MS:
                r = dict(alpha=a, k=k, M=m)
                for (kind, mid), _ in mm.items():
                    for cond in ["normal", "abnormal"]:
                        ss = streams[((kind, mid), cond)]
                        r[f"{kind}|{mid}|{cond}"] = np.mean([event(s, np.arange(len(s)) * 3, np.zeros(len(s), int), a, k, m) for s in ss])
                for mch, ws in lw.items():
                    r[f"larco|{mch}"] = np.mean([event(sc, S, st, a, k, m) for sc, S, st in ws])
                rows.append(r)
    G = pd.DataFrame(rows); G.to_csv(RESULTS / "tune_grid.csv", index=False)

    def summ(ids, machines):
        s = pd.DataFrame({"alpha": G.alpha, "k": G.k, "M": G.M})
        for kind in ["pump", "valve"]:
            s[f"{kind}_탐지"] = G[[f"{kind}|{i}|abnormal" for i in ids]].mean(1) * 100
            s[f"{kind}_오탐"] = G[[f"{kind}|{i}|normal" for i in ids]].mean(1) * 100
        s["세탁_오탐"] = G[[f"larco|{m}" for m in machines]].mean(1) * 100
        return s
    T, R = summ(sorted(TUNE_IDS), ["becken_BWM5381IX"]), summ(sorted(TEST_IDS), ["KUNFT_KWM5316", "KUBO-1_KBWM8321"])
    cur = (T.alpha == 1.0) & (T.k == 1) & (T.M == M_EVENT)
    ok = (T.세탁_오탐 <= float(T[cur].세탁_오탐.iloc[0]) + 1e-9) & (T.pump_오탐 <= 2) & (T.valve_오탐 <= 2)
    best = T[ok].assign(score=(T.pump_탐지 + T.valve_탐지) / 2).sort_values(["score", "alpha"], ascending=[False, False]).iloc[0]
    sel = (T.alpha == best.alpha) & (T.k == best.k) & (T.M == best.M)
    log("\n[고르기 데이터: MIMII id_00·02 + becken] 조건을 만족하는 상위 8개 (%)")
    log(T[ok].assign(평균탐지=(T.pump_탐지 + T.valve_탐지) / 2).sort_values("평균탐지", ascending=False).head(8).round(0).to_string(index=False))
    log(f"\n선택: α={best.alpha}, 평활 k={int(best.k)}창({int(best.k) * 3}초), M={int(best.M)}창({int(best.M) * 3}초)")
    log("\n[보고 데이터: MIMII id_04·06 + KUNFT·KUBO] 현재 설정 vs 선택 설정 (%)")
    log(pd.concat([R[cur].assign(설정="현재"), R[sel].assign(설정="선택")]).round(0).to_string(index=False))
    (RESULTS / "tune_detection.txt").write_text("\n".join(lines), encoding="utf-8")
