"""STEP 30. 기준 잠김(문제 7) 대책 비교 — 같은 데이터·같은 사건 규칙(α=1, M=5)으로.

정책
  현재  : 누적 기준(처음 K회 + 사건 없이 끝난 최근 K회, 5회마다 갱신)
  ①코스수: 처음 K회 그리고 서로 다른 코스 4개 이상 모일 때까지 기준 수집(최대 20회), 이후 누적
  ③코스인식: 누적 + 기준에 없던 코스의 세탁은 판정하지 않고(보류) 기준에 추가(사건 여부 무관)
  ③+②  : ③ + 최근 10회 판정 중 사건 비율 > 50% 이면 그 뒤 판정을 '기준 재수집'으로 바꾸고 다음 K회를 새 기준으로
측정 (기기 4대)
  오탐: 판정한 정상 세탁 중 사건 난 비율 / 판정 비율: 기준 수집·보류·재수집을 뺀 세탁 비율 / 재수집 횟수
  탐지: 판정 세탁 15회에 S3 배수펌프·S1 베어링을 60초 섞어(SNR 0, -6 dB) 사건 난 비율. 각 세탁은 그 시점 기준으로.
출력: outputs/step30_report.txt
"""
import _paths  # noqa: F401  experiments 하위 폴더를 import 경로에 추가
import numpy as np, pandas as pd, soundfile as sf
from common import OUT, SR, cycle_files, AUDIO_META
from step23a_dense_features import window_feats
from step23b_course_baseline_events import load, runs, fit, K
from step24_synthetic_fault_eval import contiguous_span
from fault_scenarios import make, mix
from sound_judge import Judge, STAGES

M, REFIT, N_DET = 5, 5, 15
MACHINES = ["becken_BWM5381IX", "KUNFT_KWM5316", "KUBO-1_KBWM8321", "becken-flt_BWM5381IX"]
POLICIES = ["현재", "①코스수", "③코스인식", "③+②"]


def has_ev(sc, S, st, lo=None, hi=None):
    return any(r["n"] >= M and (lo is None or (r["last"] + 3 > lo and r["first"] < hi)) for r in runs(sc > 1, S, st))


def simulate(order, prog, policy):
    """시간순 세탁 → {세탁: ('base'|'hold'|'recollect'|'judge', 모델, 사건)}"""
    out = {}
    if policy == "①코스수":
        base = []
        for c in order:
            base.append(c)
            if (len(base) >= K and len({prog[x] for x in base}) >= 4) or len(base) >= 20:
                break
    else:
        base = list(order[:K])
    for c in base:
        out[c] = ("base", None, False)
    anchor = list(base); clean = []; extra = []
    mdl = fit(anchor); since = 0; recent = []; recollect = []
    seen = {prog[c] for c in anchor}
    for c in order:
        if c in out:
            continue
        if recollect:
            recollect.append(c); out[c] = ("recollect", None, False)
            if len(recollect) >= K:
                anchor = recollect[:]; clean = []; extra = []; mdl = fit(anchor); since = 0; recent = []
                seen = {prog[x] for x in anchor}; recollect = []
            continue
        if policy.startswith("③") and prog[c] not in seen:
            out[c] = ("hold", None, False); extra.append(c); seen.add(prog[c])
            mdl = fit(anchor + extra[-K:] + clean[-K:]); since = 0
            continue
        F, S, st = load(c)
        ev = has_ev(mdl.score(F.astype(np.float64), np.array(STAGES, dtype=object)[st]), S, st)
        out[c] = ("judge", mdl, ev); recent.append(ev)
        if not ev:
            clean.append(c)
        since += 1
        if since >= REFIT:
            mdl = fit(anchor + extra[-K:] + clean[-K:]); since = 0
        if policy == "③+②" and len(recent) >= 10 and np.mean(recent[-10:]) > 0.5:
            recollect = [c]; out[c] = ("judge", out[c][1], out[c][2])
    return out


if __name__ == "__main__":
    lines = []
    log = lambda s="": (print(s, flush=True), lines.append(s))
    am = pd.read_csv(AUDIO_META); am["cycle"] = am.file_name.str.replace(".wav", "", regex=False)
    am["t"] = pd.to_datetime(am.timestamp); am = am.set_index("cycle")
    seg = pd.read_csv(OUT / "segments.csv")
    pl = pd.concat([pd.read_csv(OUT / "step15_plateaus.csv"), pd.read_csv(OUT / "step18_plateaus.csv")])
    pl = pl[(pl.sharp >= 15) & (pl.end - pl.start >= 34) & pl.rpm.between(350, 1480)]
    files = cycle_files()
    log(f"기준 잠김 대책 비교 (α=1, M={M} = 15초 지속)")
    rows = []
    for mch in MACHINES:
        J = Judge(mch)
        # 그 기기의 모든 세탁 (J.judged_cycles는 코스별 처음 3회를 빼므로 쓰지 않는다 — step27/29의 오탐이 낮게 나온 원인)
        order = sorted([c for c in am[am.machine == mch].index if (OUT / "dense" / f"{c}.npz").exists()], key=lambda c: am.loc[c, "t"])
        prog = am.program_name.to_dict()
        log(f"\n[{mch}] 세탁 {len(order)}")
        for pol in POLICIES:
            rng = np.random.default_rng(5)
            res = simulate(order, prog, pol)
            roles = pd.Series([v[0] for v in res.values()])
            jud = [c for c, v in res.items() if v[0] == "judge"]
            fp = np.mean([res[c][2] for c in jud]) if jud else np.nan
            det = {("S3_pump", 0): [], ("S3_pump", -6): [], ("S1_bearing", 0): [], ("S1_bearing", -6): []}
            for name in ["S3_pump", "S1_bearing"]:
                n = 0
                for c in rng.permutation(jud):
                    if n >= N_DET: break
                    F, S, st = load(c)
                    if name == "S1_bearing":
                        p = pl[pl.cycle == c]
                        if not len(p): continue
                        q = p.iloc[rng.integers(len(p))]
                        span = contiguous_span(S, st, 2, int(q.start), int(q.end), max_w=20, min_w=10); f_rot = q.rpm / 60
                    else:
                        sg = seg[(seg.cycle == c) & (seg.stage == "배수")]
                        if not len(sg): continue
                        r = sg.iloc[rng.integers(len(sg))]
                        span = contiguous_span(S, st, 2, int(r.start), int(r.end), max_w=20, min_w=10); f_rot = 1.0
                    if span is None: continue
                    t0, nw = span; Ls = nw * 3
                    y, _ = sf.read(files[c][0], start=t0 * SR, stop=(t0 + Ls) * SR, dtype="float32")
                    if len(y) < Ls * SR: continue
                    comp = make(name, len(y), SR, f_rot, rng); keep = ~((S >= t0) & (S < t0 + Ls))
                    stid = st[np.argmin(np.abs(S - t0))]
                    for snr in [0, -6]:
                        f, s = window_feats(mix(y, comp, snr), t0)
                        Fm = np.concatenate([F[keep], np.array(f, np.float32)]); Sm = np.concatenate([S[keep], s])
                        stm = np.concatenate([st[keep], np.full(len(s), stid)])
                        sc = res[c][1].score(Fm.astype(np.float64), np.array(STAGES, dtype=object)[stm])
                        det[(name, snr)].append(has_ev(sc, Sm, stm, t0, t0 + Ls))
                    n += 1
            d = {k: np.mean(v) * 100 if v else np.nan for k, v in det.items()}
            rows.append(dict(machine=mch, policy=pol, judged=len(jud) / len(order) * 100, fp=fp * 100,
                             recollect=int((roles == "recollect").sum()), **{f"{k[0]}@{k[1]}": v for k, v in d.items()}))
            log(f"  {pol:<6}: 판정 {len(jud) / len(order) * 100:3.0f}% (기준 {int((roles == 'base').sum())}, 보류 {int((roles == 'hold').sum())}, 재수집 {int((roles == 'recollect').sum())}) | "
                f"오탐 {fp * 100:3.0f}% | 배수펌프 0dB {d[('S3_pump', 0)]:3.0f}% -6dB {d[('S3_pump', -6)]:3.0f}% | 베어링 0dB {d[('S1_bearing', 0)]:3.0f}% -6dB {d[('S1_bearing', -6)]:3.0f}%")
    R = pd.DataFrame(rows); R.to_csv(OUT / "step30_policy.csv", index=False, encoding="utf-8-sig")
    log("\n[정상기 3대 평균]")
    log(R[R.machine != "becken-flt_BWM5381IX"].groupby("policy").mean(numeric_only=True).round(0).to_string())
    log("\n[고장기(기준 잠김 사례)]")
    log(R[R.machine == "becken-flt_BWM5381IX"].set_index("policy").drop(columns="machine").round(0).to_string())
    (OUT / "step30_report.txt").write_text("\n".join(lines), encoding="utf-8")
