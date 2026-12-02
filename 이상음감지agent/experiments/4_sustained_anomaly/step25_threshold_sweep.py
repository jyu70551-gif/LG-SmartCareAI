"""STEP 25. ②-c 임계값(α)·연속 규칙(M) 조정 — 퀴즈와 겹치지 않는 개발용 데이터로.

α: 범위 밖 판정 = 점수 > α (1.0 = 기준 세탁 하나씩 빼기 점수의 99.5 백분위, 작을수록 민감)
M: 범위 밖 창이 M개(3초×M) 이상 이어지면 사건
측정 (정상기 3대: becken, KUNFT, KUBO, 퀴즈에 쓴 세탁 제외)
  1. 클립 단위: 30초 클립 정상 40 + 더미 고장 40(시나리오·SNR 0/-6 무작위) / 기기. ① 단계는 CNN 추정(퀴즈와 같음)
  2. 세탁 단위 오탐: 판정 세탁 전체(연속 창, 센서 단계)에서 사건이 1건 이상 난 세탁 비율
출력: outputs/step25_report.txt, outputs/step25_grid.csv
"""
import _paths  # noqa: F401  experiments 하위 폴더를 import 경로에 추가
import numpy as np, pandas as pd, soundfile as sf, torch
from common import OUT, SR, cycle_files, DATA
from fault_scenarios import make as make_s, mix
from raw_fault_scenarios import make as make_r
from step23b_course_baseline_events import load, runs
from step24_synthetic_fault_eval import contiguous_span
from sound_judge import Judge, stage_model, windows, STAGES
from make_blind_quiz import FAULTS

ALPHAS = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]
MS = [1, 2, 3, 5]
N_CLIP = 40
L = 30
MACHINES = ["becken_BWM5381IX", "KUNFT_KWM5316", "KUBO-1_KBWM8321"]
rng = np.random.default_rng(11)


def event(sc, S, st, a, m):
    return any(r["n"] >= m for r in runs(sc > a, S, st))


def clip(c, stage, seg, pl):
    F, S, st = load(c)
    if stage == "탈수":
        p = pl[pl.cycle == c]
        if not len(p): return None
        r = p.iloc[rng.integers(len(p))]; return int(r.start) + 2, r.rpm / 60
    if stage == "배수":
        sg = seg[(seg.cycle == c) & (seg.stage == "배수") & (seg.dur >= L + 2)]
        if not len(sg): return None
        r = sg.iloc[rng.integers(len(sg))]; return int(r.start) + 1, 1.0
    sp = contiguous_span(S, st, {"급수": 0, "세탁": 1}[stage], max_w=L // 3, min_w=L // 3)
    return (sp[0], 0.8) if sp else None


if __name__ == "__main__":
    lines = []
    log = lambda s="": (print(s, flush=True), lines.append(s))
    quiz = set(pd.read_csv(DATA / "blind_quiz" / "_정답_채점전에_열지_마세요.csv", encoding="utf-8-sig")["세탁"])
    seg = pd.read_csv(OUT / "segments.csv")
    pl = pd.concat([pd.read_csv(OUT / "step15_plateaus.csv"), pd.read_csv(OUT / "step18_plateaus.csv")])
    pl = pl[(pl.sharp >= 15) & (pl.end - pl.start >= L + 4) & pl.rpm.between(350, 1480)]
    sm = stage_model()
    grid = []
    for mch in MACHINES:
        J = Judge(mch)
        cyc = [c for c in J.judged_cycles if c not in quiz]
        mdl = lambda c: J.models.get(J.courses[c], J.models["*"])
        # 2. 세탁 단위
        wash = []
        for c in cyc:
            F, S, st = load(c)
            sc = mdl(c).score(F.astype(np.float64), np.array(STAGES, dtype=object)[st])
            wash.append((sc, S, st))
        # 1. 클립 단위
        clips = []
        while len(clips) < 2 * N_CLIP:
            is_fault = len(clips) % 2 == 1
            stage = ["급수", "세탁", "배수", "탈수"][rng.integers(4)]
            c = cyc[rng.integers(len(cyc))]
            t = clip(c, stage, seg, pl)
            if t is None: continue
            t0, f_rot = t
            y, _ = sf.read(cycle_files()[c][0], start=t0 * SR, stop=(t0 + L) * SR, dtype="float32")
            if len(y) < L * SR: continue
            if is_fault:
                scn = FAULTS[stage][rng.integers(len(FAULTS[stage]))]
                y = mix(y, (make_s if scn[0] == "S" else make_r)(scn, len(y), SR, f_rot, rng), int(rng.choice([0, -6])))
            W = windows(y)
            with torch.no_grad():
                P = torch.softmax(sm[0](torch.from_numpy(sm[1](np.stack([w[0] for w in W])))), 1).numpy()
            stw = P.argmax(1); Fw = np.stack([w[1] for w in W]); Sw = np.array([w[2] for w in W])
            clips.append((is_fault, mdl(c).score(Fw.astype(np.float64), np.array(STAGES, dtype=object)[stw]), Sw, stw))
        for a in ALPHAS:
            for m in MS:
                det = np.mean([event(sc, S, st, a, m) for f, sc, S, st in clips if f])
                fpc = np.mean([event(sc, S, st, a, m) for f, sc, S, st in clips if not f])
                fpw = np.mean([event(sc, S, st, a, m) for sc, S, st in wash])
                grid.append(dict(machine=mch, alpha=a, M=m, detect=det, fp_clip=fpc, fp_wash=fpw))
        log(f"[{mch}] 판정 세탁 {len(wash)}, 클립 정상 {N_CLIP} / 더미 고장 {N_CLIP}")
    G = pd.DataFrame(grid); G.to_csv(OUT / "step25_grid.csv", index=False)
    T = G.groupby(["alpha", "M"])[["detect", "fp_clip", "fp_wash"]].mean().mul(100).round(0)
    T.columns = ["더미 고장 탐지(30초 클립)", "정상 클립 오탐", "정상 세탁 중 사건 난 비율"]
    log("\n[정상기 3대 평균, %]  α=1.0·M=3 이 현재 설정")
    log(T.to_string())
    (OUT / "step25_report.txt").write_text("\n".join(lines), encoding="utf-8")
