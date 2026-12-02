"""LG 공식 정상 작동음을 고장처럼 변형한 세탁기 고장 더미(R1~R6)를 최종 설정으로 평가 — 변형 없는 원본(C)과 짝 비교.

세탁기 정상 녹음(LARCO 정상기 3대)의 판정 세탁마다 해당 단계 구간(30~60초)을 골라, 같은 구간에
  R = LG 소리를 고장처럼 변형한 것, C = 같은 LG 소리를 변형 없이 이어 붙인 것
을 같은 크기(SNR 0 / -6 dB)로 섞어 15초 지속 사건이 나는지 본다.
  R 탐지 = 이 고장 시나리오를 잡는 비율, C 탐지 = '휴대폰으로 녹음한 다른 소리'에 반응하는 비율,
  R - C = 변형(고장다움) 때문에 더 잡힌 몫. 같은 세탁·구간 짝이라 차이의 신뢰구간은 세탁 단위 부트스트랩.
설정: soundcare 최종 설정(누적 기준 7회 + 재수집, 15초 지속), 각 세탁은 그 세탁을 판정한 기준으로.
실행: python tools/evaluate_lg_dummies.py [기기당 세탁 수=40]   출력: outputs/lg_dummies.txt, outputs/lg_dummies.csv
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd, soundfile as sf
from soundcare.config import CACHE, RESULTS, SR, AUDIO_META, DENSE_DIR
from soundcare.features import load_cached, window_feats
from soundcare.events import sustained_events
from soundcare.monitor import WasherMonitor
from soundcare.reference import cached_plateaus
from soundcare.dummy_faults import mix
from soundcare.dummy_faults_lg import RAW, make
from evaluate import span_in, flac_of

N = int(sys.argv[1]) if len(sys.argv) > 1 else 40
MACHINES = ["becken_BWM5381IX", "KUNFT_KWM5316", "KUBO-1_KBWM8321"]
KIND = {"탈수": "spin", "세탁": "wash", "배수": "drain", "급수": "fill"}
SNRS = [0, -6]


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


if __name__ == "__main__":
    lines = []
    log = lambda s="": (print(s, flush=True), lines.append(s))
    am = pd.read_csv(AUDIO_META); am["cycle"] = am.file_name.str.replace(".wav", "", regex=False)
    am["t"] = pd.to_datetime(am.timestamp).dt.tz_localize(None); am = am.set_index("cycle")
    pl = cached_plateaus(); seg = pd.read_csv(CACHE / "segments.csv")
    log(f"LG 소리 기반 세탁기 고장 더미 평가 (최종 설정, 기기당 {N}회, R=고장처럼 변형 / C=변형 없는 원본, 같은 구간 짝)")
    rows = []
    for mch in MACHINES:
        rng = np.random.default_rng(11)
        order = sorted([c for c in am[am.machine == mch].index if (DENSE_DIR / f"{c}.npz").exists()], key=lambda c: am.loc[c, "t"])
        mon = WasherMonitor(safety=True); used, judged = {}, []
        for c in order:
            F, S, st = load_cached(c); used[c] = mon.sound.model
            if mon.add_wash(c, am.loc[c, "t"], F, S, st, pl[pl.cycle == c].rpm.values)["sound_role"] == "judge":
                judged.append(c)
        for code, (kor, stage, _, _) in RAW.items():
            kind = KIND[stage]; n = 0
            for c in rng.permutation(judged):
                if n >= N: break
                F, S, st = load_cached(c)
                if kind == "spin":
                    p = pl[(pl.cycle == c) & (pl.end - pl.start >= 34)]
                    if not len(p): continue
                    q = p.iloc[rng.integers(len(p))]; sp = span_in(S, st, 2, int(q.start), int(q.end), rng); f = q.rpm / 60
                elif kind == "drain":
                    g = seg[(seg.cycle == c) & (seg.stage == "배수")]
                    if not len(g): continue
                    q = g.iloc[rng.integers(len(g))]; sp = span_in(S, st, 2, int(q.start), int(q.end), rng); f = 1.0
                else:
                    sp = span_in(S, st, {"wash": 1, "fill": 0}[kind], rng=rng); f = 0.8
                if sp is None: continue
                t0, nw = sp; L = nw * 3
                y, _ = sf.read(flac_of(c), start=t0 * SR, stop=(t0 + L) * SR, dtype="float32")
                if len(y) < L * SR: continue
                keep = ~((S >= t0) & (S < t0 + L)); sid = st[np.argmin(np.abs(S - t0))]
                comps = {"R": make(code, len(y), SR, f, rng), "C": make(code, len(y), SR, f, rng, control=True)}
                rec = dict(machine=mch, scenario=kor, code=code, cycle=c)
                for v, comp in comps.items():
                    for snr in SNRS:
                        Fw, Sw = window_feats(mix(y, comp, snr), t0)
                        Fm, Sm = np.concatenate([F[keep], Fw]), np.concatenate([S[keep], Sw]); stm = np.concatenate([st[keep], np.full(len(Sw), sid)])
                        ev = sustained_events(used[c].score(Fm, stm), Sm, stm)
                        rec[f"{v}@{snr}"] = any(a < t0 + L and b > t0 for a, b, _ in ev)
                rows.append(rec); n += 1
        log(f"[{mch}] 완료")
    D = pd.DataFrame(rows); D.to_csv(RESULTS / "lg_dummies.csv", index=False, encoding="utf-8-sig")
    rng = np.random.default_rng(0)
    log("\n[정상기 3대 합계] 탐지율 [95% 구간], 차이 R-C [부트스트랩 95% 구간]")
    for code, (kor, stage, src, desc) in RAW.items():
        d = D[D.code == code]
        if not len(d): continue
        parts = []
        for snr in SNRS:
            r, cc = d[f"R@{snr}"].values.astype(float), d[f"C@{snr}"].values.astype(float)
            diff = r - cc; bs = [diff[rng.integers(len(diff), size=len(diff))].mean() for _ in range(2000)]
            lo, hi = wilson(int(r.sum()), len(r)); lo2, hi2 = wilson(int(cc.sum()), len(cc))
            parts.append(f"{snr:+d}dB R {r.mean() * 100:.0f}% [{lo * 100:.0f}~{hi * 100:.0f}] / C {cc.mean() * 100:.0f}% [{lo2 * 100:.0f}~{hi2 * 100:.0f}] / "
                         f"R-C {diff.mean() * 100:+.0f}%p [{np.percentile(bs, 2.5) * 100:+.0f}~{np.percentile(bs, 97.5) * 100:+.0f}]")
        log(f"  {kor}({stage}, n={len(d)}): " + " | ".join(parts))
    (RESULTS / "lg_dummies.txt").write_text("\n".join(lines), encoding="utf-8")
