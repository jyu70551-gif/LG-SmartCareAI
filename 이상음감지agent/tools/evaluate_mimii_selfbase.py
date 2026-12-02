"""우리 방식(자기 기준선 → 거리 → 임계값 → 지속 규칙)을 실제 고장 데이터에서 검증: MIMII 기계 1대 = 세탁기 1대.

세탁기 소리는 쓰지 않는다. MIMII 펌프·밸브 각 기계(id)의 정상 녹음으로 '평소 소리' 기준을 만들고,
기준에 안 쓴 정상 녹음(오탐)과 고장 녹음(탐지)이 '평소와 다름'으로 잡히는지 본다.

- 특징·모델·임계값: soundcare 그대로 (3초 창 MFCC 80차원, 마할라노비스, 기준 클립 하나씩 빼기 99.5%)
- 4겹 회전: 정상을 4등분 → 3/4로 기준, 1/4 시험. 고장도 4등분해 각 겹에서 1/4씩 채점 → 모든 클립이 한 번씩 시험된다.
- 판정 A 클립(10초): 3초 창 3개 중 2개 이상 연속 범위 밖
- 판정 B 지속 스트림(60초): 같은 겹·같은 상태 시험 클립 6개를 이어 붙여 15초(5창) 이상 지속 = 최종 설정. 상태별 겹당 15개
- AUC: 클립 점수(창 점수 평균), 고장 vs 정상. 95% 신뢰구간: 비율은 Wilson, AUC는 부트스트랩 2000회
실행: python tools/evaluate_mimii_selfbase.py   출력: outputs/mimii_selfbase.txt, outputs/mimii_selfbase.csv
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd, soundfile as sf, librosa
from sklearn.metrics import roc_auc_score
from soundcare.config import CACHE, RESULTS, SR, DATA
from soundcare.features import window_feats
from soundcare.normal_range import NormalRange
from soundcare.events import sustained_events, runs

MIMII = DATA / "mimii"
FOLDS, STREAMS_PER_FOLD, STREAM_CLIPS = 4, 15, 6
KOR = {"pump": "펌프", "valve": "밸브"}
rng = np.random.default_rng(5)


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def fmt(k, n):
    lo, hi = wilson(k, n)
    return f"{k / n * 100:.0f}% [{lo * 100:.0f}~{hi * 100:.0f}] ({k}/{n})"


def auc_ci(y, s, B=2000):
    y, s = np.array(y), np.array(s); a = roc_auc_score(y, s); bs = []
    for _ in range(B):
        i = rng.integers(len(y), size=len(y))
        if len(set(y[i])) == 2:
            bs.append(roc_auc_score(y[i], s[i]))
    return a, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def feats_of(p):
    y, sr = sf.read(p, dtype="float32")
    return window_feats(librosa.resample(y, orig_sr=sr, target_sr=SR))[0]


def clip_flag(s):
    return any(r["n"] >= 2 for r in runs(s > 1, np.arange(len(s)) * 3, np.zeros(len(s), int)))


def stream_flag(pool):
    s = np.concatenate([pool[i] for i in rng.integers(len(pool), size=STREAM_CLIPS)])
    return bool(sustained_events(s, np.arange(len(s)) * 3, np.zeros(len(s), int)))


if __name__ == "__main__":
    lines = []
    log = lambda s="": (print(s, flush=True), lines.append(s))
    log("MIMII 자기 기준선 시험 (4겹 회전, 모든 정상·고장 클립을 한 번씩 시험). 괄호 = 95% 신뢰구간")
    rows, agg = [], {}
    for kind in ["pump", "valve"]:
        for d in sorted((MIMII / kind).iterdir()):
            nor = [feats_of(p) for p in sorted((d / "normal").glob("*.wav"))]
            ab = [feats_of(p) for p in sorted((d / "abnormal").glob("*.wav"))]
            nf, af = np.array_split(rng.permutation(len(nor)), FOLDS), np.array_split(rng.permutation(len(ab)), FOLDS)
            TN, TA, SN, SA = [], [], [], []
            for k in range(FOLDS):
                tr = [i for j in range(FOLDS) if j != k for i in nf[j]]
                F = np.concatenate([nor[i] for i in tr]); cyc = np.concatenate([np.full(len(nor[i]), i) for i in tr])
                nr = NormalRange(F, np.zeros(len(F), int), cyc)
                sc = lambda f: nr.score(f, np.zeros(len(f), int))
                tn, ta = [sc(nor[i]) for i in nf[k]], [sc(ab[i]) for i in af[k]]
                TN += tn; TA += ta
                SN += [stream_flag(tn) for _ in range(STREAMS_PER_FOLD)]; SA += [stream_flag(ta) for _ in range(STREAMS_PER_FOLD)]
            a, lo, hi = auc_ci([0] * len(TN) + [1] * len(TA), [s.mean() for s in TN] + [s.mean() for s in TA])
            r = dict(kind=KOR[kind], id=d.name, n_normal=len(TN), n_abnormal=len(TA), AUC=a, AUC_lo=lo, AUC_hi=hi,
                     clip_fp=sum(map(clip_flag, TN)), clip_det=sum(map(clip_flag, TA)), stream_fp=sum(SN), stream_det=sum(SA), n_stream=len(SN))
            rows.append(r)
            g = agg.setdefault(KOR[kind], dict(y=[], s=[], cfp=0, cdet=0, nn=0, na=0, sfp=0, sdet=0, ns=0))
            g["y"] += [0] * len(TN) + [1] * len(TA); g["s"] += [s.mean() for s in TN] + [s.mean() for s in TA]
            for k1, k2 in [("cfp", "clip_fp"), ("cdet", "clip_det"), ("sfp", "stream_fp"), ("sdet", "stream_det")]:
                g[k1] += r[k2]
            g["nn"] += len(TN); g["na"] += len(TA); g["ns"] += len(SN)
            log(f"  {KOR[kind]} {d.name}: AUC {a:.2f} [{lo:.2f}~{hi:.2f}] | 클립 오탐 {fmt(r['clip_fp'], len(TN))}, 탐지 {fmt(r['clip_det'], len(TA))} | "
                f"15초 지속 오탐 {fmt(r['stream_fp'], len(SN))}, 탐지 {fmt(r['stream_det'], len(SA))}")
    pd.DataFrame(rows).to_csv(RESULTS / "mimii_selfbase.csv", index=False, encoding="utf-8-sig")
    log("\n[기계 종류별 합계]")
    for k, g in agg.items():
        a, lo, hi = auc_ci(g["y"], g["s"])
        log(f"  {k}: AUC {a:.2f} [{lo:.2f}~{hi:.2f}] | 클립 오탐 {fmt(g['cfp'], g['nn'])}, 탐지 {fmt(g['cdet'], g['na'])} | "
            f"15초 지속 오탐 {fmt(g['sfp'], g['ns'])}, 탐지 {fmt(g['sdet'], g['ns'])}")
    (RESULTS / "mimii_selfbase.txt").write_text("\n".join(lines), encoding="utf-8")
