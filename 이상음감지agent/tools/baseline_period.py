"""기준 수집 기간 단축 시험: 처음 기준·재수집 세탁 수 K = 10(현재) / 7 / 5.

기기 4대 모든 세탁을 시간순으로 WasherMonitor(K)에 넣는다 (②-c 누적 기준 + 재수집, ②-b 탈수, ⑤ 반복).
측정: 판정 비율, 정상 세탁 중 ②-c 사건 비율(95% 신뢰구간), 고장 의심·재수집 알림 수,
      지속 고장 탐지(합성 S3 배수펌프·S1 베어링 60초, SNR 0/-6 dB, 판정 세탁 20회씩, 그 세탁을 판정한 기준으로).
실행: python tools/baseline_period.py   출력: outputs/baseline_period.txt
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd, soundfile as sf
from soundcare.config import CACHE, RESULTS, SR, AUDIO_META, DENSE_DIR
from soundcare.features import load_cached, window_feats
from soundcare.events import sustained_events
from soundcare.monitor import WasherMonitor
from soundcare.reference import cached_plateaus, rpm_reference
from soundcare.dummy_faults import make, mix
from evaluate import span_in, flac_of

KS = [10, 7, 5]
MACHINES = ["becken_BWM5381IX", "KUNFT_KWM5316", "KUBO-1_KBWM8321", "becken-flt_BWM5381IX"]
N_DET = 20


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def ci(k, n):
    lo, hi = wilson(k, n) if n else (np.nan, np.nan)
    return f"{k / n * 100:.0f}% [{lo * 100:.0f}~{hi * 100:.0f}]" if n else "-"


if __name__ == "__main__":
    lines = []
    log = lambda s="": (print(s, flush=True), lines.append(s))
    am = pd.read_csv(AUDIO_META); am["cycle"] = am.file_name.str.replace(".wav", "", regex=False)
    am["t"] = pd.to_datetime(am.timestamp).dt.tz_localize(None); am = am.set_index("cycle")
    pl = cached_plateaus(); seg = pd.read_csv(CACHE / "segments.csv"); model_rpm = rpm_reference("becken_BWM5381IX")
    log("기준 수집 기간 단축 시험 (K = 처음 기준·재수집 세탁 수)")
    rows = []
    for K in KS:
        log(f"\n===== K = {K} =====")
        for mch in MACHINES:
            rng = np.random.default_rng(7)
            order = sorted([c for c in am[am.machine == mch].index if (DENSE_DIR / f"{c}.npz").exists()], key=lambda c: am.loc[c, "t"])
            mon = WasherMonitor(rpm_model_centers=model_rpm if "flt" in mch else None, safety=True, base_washes=K)
            recs, used = [], {}
            for c in order:
                F, S, st = load_cached(c); used[c] = mon.sound.model
                recs.append(mon.add_wash(c, am.loc[c, "t"], F, S, st, pl[pl.cycle == c].rpm.values))
            R = pd.DataFrame(recs); J = R[R.sound_role == "judge"]
            n_ev = int(J.sound_events.map(bool).sum())
            al = [a for x in R.alerts for a in x]
            n_fault = sum("고장 의심" in a for a in al); n_rec = sum("재수집" in a for a in al)
            det = {}
            for name, kind in [("S3_pump", "drain"), ("S1_bearing", "spin")]:
                n = 0
                for c in rng.permutation(list(J.wash)):
                    if n >= N_DET: break
                    F, S, st = load_cached(c)
                    if kind == "spin":
                        p = pl[(pl.cycle == c) & (pl.end - pl.start >= 34)]
                        if not len(p): continue
                        q = p.iloc[rng.integers(len(p))]; sp = span_in(S, st, 2, int(q.start), int(q.end), rng); f = q.rpm / 60
                    else:
                        g = seg[(seg.cycle == c) & (seg.stage == "배수")]
                        if not len(g): continue
                        q = g.iloc[rng.integers(len(g))]; sp = span_in(S, st, 2, int(q.start), int(q.end), rng); f = 1.0
                    if sp is None: continue
                    t0, nw = sp; L = nw * 3
                    y, _ = sf.read(flac_of(c), start=t0 * SR, stop=(t0 + L) * SR, dtype="float32")
                    if len(y) < L * SR: continue
                    comp = make(name, len(y), SR, f, rng); keep = ~((S >= t0) & (S < t0 + L)); sid = st[np.argmin(np.abs(S - t0))]
                    for snr in [0, -6]:
                        Fw, Sw = window_feats(mix(y, comp, snr), t0)
                        Fm, Sm = np.concatenate([F[keep], Fw]), np.concatenate([S[keep], Sw]); stm = np.concatenate([st[keep], np.full(len(Sw), sid)])
                        ev = sustained_events(used[c].score(Fm, stm), Sm, stm)
                        det.setdefault((name, snr), []).append(any(a < t0 + L and b > t0 for a, b, _ in ev))
                    n += 1
            row = dict(K=K, machine=mch, washes=len(R), judged=len(J), events=n_ev, fault_alerts=n_fault, recollect=n_rec,
                       **{f"{nm}@{s}": (int(sum(v)), len(v)) for (nm, s), v in det.items()})
            rows.append(row)
            log(f"[{mch}] 판정 {len(J)}/{len(R)} ({len(J) / len(R) * 100:.0f}%) | 정상 세탁 사건 {ci(n_ev, len(J))} | "
                f"고장 의심 알림 {n_fault}, 재수집 {n_rec} | 탐지 펌프 0dB {ci(*row['S3_pump@0'])}, -6dB {ci(*row['S3_pump@-6'])} | "
                f"베어링 0dB {ci(*row['S1_bearing@0'])}, -6dB {ci(*row['S1_bearing@-6'])}")
    D = pd.DataFrame(rows); D.to_pickle(RESULTS / "baseline_period.pkl")
    log("\n[정상기 3대 합계]")
    for K in KS:
        d = D[(D.K == K) & ~D.machine.str.contains("flt")]
        tot = lambda col: (sum(x[0] for x in d[col]), sum(x[1] for x in d[col]))
        log(f"K={K:<2}: 판정 {d.judged.sum()}/{d.washes.sum()} ({d.judged.sum() / d.washes.sum() * 100:.0f}%) | 사건 {ci(d.events.sum(), d.judged.sum())} | "
            f"고장 의심 알림 {d.fault_alerts.sum()}, 재수집 {d.recollect.sum()} | 펌프 0dB {ci(*tot('S3_pump@0'))}, -6dB {ci(*tot('S3_pump@-6'))} | "
            f"베어링 0dB {ci(*tot('S1_bearing@0'))}, -6dB {ci(*tot('S1_bearing@-6'))}")
    (RESULTS / "baseline_period.txt").write_text("\n".join(lines), encoding="utf-8")
