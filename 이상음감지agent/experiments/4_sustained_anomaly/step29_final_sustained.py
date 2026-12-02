"""STEP 29. 최종 설정 평가 — 팀 결정: '고장 = 길게 지속되는 이상음'.

설정: 누적 기준(처음 K회 + 사건 없이 끝난 최근 K회, 5회마다 갱신; step27), 임계값 α=1.0(99.5%),
      지속 기준 M=5(15초) / M=10(30초) 연속 범위 밖(사이 1창 끊김 허용).
측정 (정상기 3대 + 고장기 참고)
  A. 정상 세탁 오탐: 기준 이후 모든 세탁에서 사건이 1건 이상 난 비율
  B. 지속 고장 탐지: 합성 지속형 4종(S1 베어링, S3 배수펌프, S5 벨트 끼익 반복, S6 급수밸브)을 60초 동안 섞고
     그 구간에 사건이 나는 비율. 각 세탁은 그 시점의 누적 기준으로 판정.
     짧은 충격형(S2 이물질, S4 댐퍼)과 raw 기반(R/C)은 팀 결정·step24 결과에 따라 제외.
출력: outputs/step29_report.txt, outputs/step29_hits.csv
"""
import _paths  # noqa: F401  experiments 하위 폴더를 import 경로에 추가
import numpy as np, pandas as pd, soundfile as sf
from common import OUT, SR, cycle_files, AUDIO_META
from step23a_dense_features import window_feats
from step23b_course_baseline_events import load, runs, fit, K
from step24_synthetic_fault_eval import contiguous_span
from fault_scenarios import make, mix
from sound_judge import Judge, STAGES

MS = [5, 10]
REFIT = 5
SNRS = [6, 0, -6, -12]
N_PER = 25
SCN = {"S1_bearing": ("베어링 마모", "spin"), "S3_pump": ("배수펌프 막힘", "drain"),
       "S5_belt": ("벨트 끼익(반복)", "spin"), "S6_valve": ("급수밸브 떨림", "fill")}
MACHINES = ["becken_BWM5381IX", "KUNFT_KWM5316", "KUBO-1_KBWM8321", "becken-flt_BWM5381IX"]
rng = np.random.default_rng(3)


def has_ev(sc, S, st, m, lo=None, hi=None):
    return any(r["n"] >= m and (lo is None or (r["last"] + 3 > lo and r["first"] < hi)) for r in runs(sc > 1, S, st))


if __name__ == "__main__":
    lines = []
    log = lambda s="": (print(s, flush=True), lines.append(s))
    am = pd.read_csv(AUDIO_META); am["cycle"] = am.file_name.str.replace(".wav", "", regex=False)
    am["t"] = pd.to_datetime(am.timestamp); am = am.set_index("cycle")
    seg = pd.read_csv(OUT / "segments.csv")
    pl = pd.concat([pd.read_csv(OUT / "step15_plateaus.csv"), pd.read_csv(OUT / "step18_plateaus.csv")])
    pl = pl[(pl.sharp >= 15) & (pl.end - pl.start >= 34) & pl.rpm.between(350, 1480)]
    files = cycle_files()
    log("최종 설정: 누적 기준 + α=1.0, 지속 기준 M=5(15초)/M=10(30초). 지속형 합성 고장 4종을 60초 섞음")
    hits = []
    for mch in MACHINES:
        J = Judge(mch)
        order = sorted(set(J.base_cycles) | set(J.judged_cycles), key=lambda c: am.loc[c, "t"])
        clean = list(J.base_cycles); acc = J.models["*"]; since = 0
        model_at, fp = {}, {m: [] for m in MS}
        for c in order:
            if c in J.base_cycles:
                continue
            model_at[c] = acc
            F, S, st = load(c)
            sc = acc.score(F.astype(np.float64), np.array(STAGES, dtype=object)[st])
            ev = {m: has_ev(sc, S, st, m) for m in MS}
            for m in MS:
                fp[m].append(ev[m])
            if not ev[5]:
                clean.append(c)
            since += 1
            if since >= REFIT:
                acc = fit(list(J.base_cycles) + clean[K:][-K:]); since = 0
        judged = list(model_at)
        log(f"\n[{mch}] 판정 세탁 {len(judged)} | A. 정상 세탁 중 사건: M=5 {np.mean(fp[5]) * 100:.0f}%, M=10 {np.mean(fp[10]) * 100:.0f}%")
        for name, (kor, kind) in SCN.items():
            done = 0
            for c in rng.permutation(judged):
                if done >= N_PER: break
                F, S, st = load(c)
                if kind == "spin":
                    p = pl[pl.cycle == c]
                    if not len(p): continue
                    q = p.iloc[rng.integers(len(p))]
                    span = contiguous_span(S, st, 2, int(q.start), int(q.end), max_w=20, min_w=10); f_rot = q.rpm / 60
                elif kind == "drain":
                    sg = seg[(seg.cycle == c) & (seg.stage == "배수")]
                    if not len(sg): continue
                    r = sg.iloc[rng.integers(len(sg))]
                    span = contiguous_span(S, st, 2, int(r.start), int(r.end), max_w=20, min_w=10); f_rot = 1.0
                else:
                    span = contiguous_span(S, st, 0, max_w=20, min_w=10); f_rot = 0.8
                if span is None: continue
                t0, nw = span; Ls = nw * 3
                y, _ = sf.read(files[c][0], start=t0 * SR, stop=(t0 + Ls) * SR, dtype="float32")
                if len(y) < Ls * SR: continue
                comp = make(name, len(y), SR, f_rot, rng)
                keep = ~((S >= t0) & (S < t0 + Ls)); stid = st[np.argmin(np.abs(S - t0))]
                for snr in ["clean"] + SNRS:
                    f, s = window_feats(y if snr == "clean" else mix(y, comp, snr), t0)
                    Fm = np.concatenate([F[keep], np.array(f, np.float32)]); Sm = np.concatenate([S[keep], s])
                    stm = np.concatenate([st[keep], np.full(len(s), stid)])
                    sc = model_at[c].score(Fm.astype(np.float64), np.array(STAGES, dtype=object)[stm])
                    for m in MS:
                        hits.append(dict(machine=mch, scenario=kor, snr=str(snr), M=m, span_s=Ls,
                                         event=has_ev(sc, Sm, stm, m, t0, t0 + Ls)))
                done += 1
            h = pd.DataFrame([x for x in hits if x["machine"] == mch and x["scenario"] == kor])
            for m in MS:
                g = h[h.M == m].groupby("snr").event.mean() * 100
                log(f"  B. {kor:<12} M={m:<2}: 섞지 않음 {g.get('clean', np.nan):3.0f}% | "
                    + ", ".join(f"SNR {s:+d} {g.get(str(s), np.nan):3.0f}%" for s in SNRS) + f"  (세탁 {done})")
    H = pd.DataFrame(hits); H.to_csv(OUT / "step29_hits.csv", index=False, encoding="utf-8-sig")
    for m in MS:
        log(f"\n[정상기 3대 평균, M={m}] 지속 고장 탐지(%)")
        t = H[(H.M == m) & (H.machine != "becken-flt_BWM5381IX")].pivot_table(index="scenario", columns="snr", values="event", aggfunc="mean") * 100
        log(t[["clean"] + [str(s) for s in SNRS]].round(0).to_string())
    (OUT / "step29_report.txt").write_text("\n".join(lines), encoding="utf-8")
