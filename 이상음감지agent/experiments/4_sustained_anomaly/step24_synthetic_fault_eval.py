"""STEP 24. 더미 고장음(S: 합성 6종 fault_scenarios.py, R: lg_audio 변형 6종, C: raw 원본 대조 6종)으로 ②-c 탐지율 측정 — 실제 고장음 아님.

판정 세탁(step23b와 같은 정의)마다 시나리오의 단계에서 이어진 구간(15~60초)을 골라 성분을 구간 전체에 섞고,
그 구간에 사건(범위 밖 M창 이상 연속)이 나는지 본다. 같은 구간을 섞지 않고 다시 계산한 대조와 비교.
  S1·S4·S5: 측정된 탈수 정속 구간(step15/step18 rpm) 안, 그 rpm으로 회전 연동 성분 생성
  S3: 배수(탈수 전) 구간, S2: 세탁 구간(드럼 0.8 Hz 가정), S6: 급수 구간
기준: 기기(처음 K회) / 코스별(코스마다 처음 KC회)
출력: outputs/step24_report.txt, outputs/step24_hits.csv
"""
import _paths  # noqa: F401  experiments 하위 폴더를 import 경로에 추가
import numpy as np, pandas as pd, soundfile as sf
from common import OUT, SR, cycle_files, AUDIO_META
from step23a_dense_features import window_feats, D
from step23b_course_baseline_events import load, fit, score, has_event, K, KC, MACHINES
from fault_scenarios import SCENARIOS, make, mix
from raw_fault_scenarios import RAW, make as make_raw

# 시나리오 등록: 이름 → (한글, 구간 종류, 생성 함수(n, f_rot))
KIND = {"S1_bearing": "spin", "S2_object": "wash", "S3_pump": "drain", "S4_damper": "spin", "S5_belt": "spin", "S6_valve": "fill"}
RKIND = {"탈수": "spin", "세탁": "wash", "배수": "drain", "급수": "fill"}
REG = {k: (v[0], KIND[k], (lambda k: lambda n, f, r: make(k, n, SR, f, r))(k)) for k, v in SCENARIOS.items()}
for k, v in RAW.items():
    REG[k] = (v[0] + "(raw 변형)", RKIND[v[1]], (lambda k: lambda n, f, r: make_raw(k, n, SR, f, r))(k))
    REG["C" + k[1:]] = (v[0] + " 대조(raw 원본)", RKIND[v[1]], (lambda k: lambda n, f, r: make_raw(k, n, SR, f, r, control=True))(k))

M = 3
SNRS = [6, 0, -6, -12]
N_PER = 25                         # 기기·시나리오별 시험 세탁 수
rng = np.random.default_rng(0)


def contiguous_span(S, st, stage_id, lo=None, hi=None, max_w=20, min_w=5):
    """정렬된 창에서 같은 단계·3초 간격으로 이어진 구간 중 [lo,hi) 안에 드는 것 하나 (시작초, 창 수)."""
    o = np.argsort(S); S, st = S[o], st[o]
    best = []
    i = 0
    while i < len(S):
        j = i
        while j + 1 < len(S) and S[j + 1] - S[j] == 3 and st[j + 1] == st[i]:
            j += 1
        if st[i] == stage_id:
            a, b = S[i], S[j] + 3
            if lo is not None:
                a, b = max(a, lo), min(b, hi)
                a = S[i] + int(np.ceil((a - S[i]) / 3)) * 3
            nw = (b - a) // 3
            if nw >= min_w:
                best.append((a, min(nw, max_w)))
        i = j + 1
    if not best:
        return None
    a, nw = best[rng.integers(len(best))]
    return int(a), int(nw)


if __name__ == "__main__":
    lines = []
    log = lambda s="": (print(s, flush=True), lines.append(s))
    am = pd.read_csv(AUDIO_META); am["cycle"] = am.file_name.str.replace(".wav", "", regex=False)
    am["t"] = pd.to_datetime(am.timestamp)
    am = am[am.cycle.map(lambda c: (D / f"{c}.npz").exists())].set_index("cycle")
    seg = pd.read_csv(OUT / "segments.csv")
    pl = pd.concat([pd.read_csv(OUT / "step15_plateaus.csv"), pd.read_csv(OUT / "step18_plateaus.csv")])
    pl = pl[(pl.sharp >= 15) & (pl.end - pl.start >= 20) & (pl.rpm.between(350, 1480))]
    files = cycle_files()
    log(f"②-c 더미 고장음 탐지 (실제 고장음 아님). 사건 = 범위 밖 {M}창({M * 3}초) 이상 연속, 성분은 구간 전체(15~60초)에 섞음")
    hits = []
    for mch in MACHINES:
        a = am[am.machine == mch].sort_values("t")
        mbase = list(a.index[:K]); cbase = a.groupby("program_name").head(KC)
        judged = [c for c in a.index if c not in set(cbase.index) and c not in set(mbase)]
        models = {"machine": fit(mbase)}
        for prog, g in cbase.groupby("program_name"):
            if len(g) == KC and (a.program_name == prog).sum() > KC:
                models[prog] = fit(list(g.index))
        log(f"\n[{mch}] 판정 세탁 {len(judged)}")
        for name, (kor, kind, maker) in REG.items():
            done = 0
            for c in rng.permutation(judged):
                if done >= N_PER:
                    break
                F, S, st = load(c)
                if kind == "spin":
                    p = pl[pl.cycle == c]
                    if not len(p):
                        continue
                    q = p.iloc[rng.integers(len(p))]
                    span = contiguous_span(S, st, 2, int(q.start), int(q.end)); f_rot = q.rpm / 60
                elif kind == "drain":
                    sg = seg[(seg.cycle == c) & (seg.stage == "배수")]
                    if not len(sg):
                        continue
                    r = sg.iloc[rng.integers(len(sg))]
                    span = contiguous_span(S, st, 2, int(r.start), int(r.end)); f_rot = 1.0
                else:
                    span = contiguous_span(S, st, {"wash": 1, "fill": 0}[kind]); f_rot = 0.8
                if span is None:
                    continue
                t0, nw = span; L = nw * 3
                y, _ = sf.read(files[c][0], start=t0 * SR, stop=(t0 + L) * SR, dtype="float32")
                if len(y) < L * SR:
                    continue
                comp = maker(len(y), f_rot, rng)
                keep = ~((S >= t0) & (S < t0 + L))
                stid = st[np.argmin(np.abs(S - t0))]
                for snr in ["clean"] + SNRS:
                    yy = y if snr == "clean" else mix(y, comp, snr)
                    f, s = window_feats(yy, t0)
                    Fm = np.concatenate([F[keep], np.array(f, np.float32)]); Sm = np.concatenate([S[keep], s])
                    stm = np.concatenate([st[keep], np.full(len(s), stid)])
                    for mode in ["machine", "course"]:
                        mdl = models["machine"] if mode == "machine" else models[a.loc[c, "program_name"]]
                        out = score(mdl, Fm, stm) > 1
                        hits.append(dict(machine=mch, scenario=name, snr=str(snr), mode=mode, cycle=c, span_s=L,
                                         event=has_event(out, Sm, stm, M, t0, t0 + L)))
                done += 1
            h = pd.DataFrame([x for x in hits if x["machine"] == mch and x["scenario"] == name])
            if len(h) == 0:
                log(f"  {kor}: 시험 구간 없음"); continue
            for mode in ["machine", "course"]:
                g = h[h["mode"] == mode].groupby("snr").event.mean() * 100
                log(f"  {kor:<16} {'기기' if mode == 'machine' else '코스'}: 대조 {g.get('clean', np.nan):.0f}% | "
                    + ", ".join(f"SNR {s:+d} {g.get(str(s), np.nan):.0f}%" for s in SNRS) + f"  (세탁 {done})")
    H = pd.DataFrame(hits); H.to_csv(OUT / "step24_hits.csv", index=False, encoding="utf-8-sig")
    log("\n[전체 기기 평균, 코스별 기준]")
    t = H[H["mode"] == "course"].pivot_table(index="scenario", columns="snr", values="event", aggfunc="mean") * 100
    log(t[["clean"] + [str(s) for s in SNRS]].round(0).to_string())
    (OUT / "step24_report.txt").write_text("\n".join(lines), encoding="utf-8")
