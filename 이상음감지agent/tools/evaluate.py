"""최종 설정 평가 (soundcare 패키지 그대로 사용, 코스 정보 없음).

기기 4대의 모든 세탁을 시간순으로 WasherMonitor에 넣는다.
  ②-c 특징: outputs/dense 캐시(센서 구간표 단계), ②-b rpm: 캐시된 정속 구간(step15 BWM, step18 KUBO·KUNFT)
  고장기 rpm은 같은 모델 정상기의 처음 10회로 만든 '모델 기준 rpm'을 쓴다(처음부터 느린 기기라 자기 기준선으로는 못 잡음).
측정
  A. 정상 세탁 오탐: 판정 세탁 중 ②-c 사건 비율, 판정 비율, 기준 재수집 횟수
  B. 고장 의심 알림: 몇 번째 세탁·며칠째
  C. 지속 고장 탐지(합성 S1 베어링, S3 배수펌프, S5 벨트 끼익, S6 급수밸브, 60초, SNR 0/-6 dB):
     판정 세탁 15회씩, 각 세탁을 '그 세탁을 판정한 기준'으로
정책: 누적 기준만(safety=False) / 누적 기준 + 기준 재수집(safety=True, 추천)
실행: python tools/evaluate.py [시험 세탁 수=15]   출력: outputs/final_evaluation.txt
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd, soundfile as sf
from soundcare.config import CACHE, RESULTS, SR, AUDIO_META, DENSE_DIR, AUDIO_DIR
from soundcare.features import load_cached, window_feats
from soundcare.events import sustained_events
from soundcare.monitor import WasherMonitor
from soundcare.reference import cached_plateaus, rpm_reference
from soundcare.level import load_level
from soundcare.dummy_faults import make, mix

MACHINES = ["becken_BWM5381IX", "KUNFT_KWM5316", "KUBO-1_KBWM8321", "becken-flt_BWM5381IX"]
SCN = {"S1_bearing": ("베어링", "spin"), "S3_pump": ("배수펌프", "drain"), "S5_belt": ("벨트 끼익", "spin"), "S6_valve": ("급수밸브", "fill")}
N_DET = int(sys.argv[1]) if len(sys.argv) > 1 else 15     # 시나리오·기기당 시험 세탁 수


def flac_of(c):
    return next(AUDIO_DIR.rglob(f"{c}.flac"))


def span_in(S, st, sid, lo=None, hi=None, rng=None, min_w=10, max_w=20):
    o = np.argsort(S); S, st = S[o], st[o]; out, i = [], 0
    while i < len(S):
        j = i
        while j + 1 < len(S) and S[j + 1] - S[j] == 3 and st[j + 1] == st[i]:
            j += 1
        if st[i] == sid:
            a, b = S[i], S[j] + 3
            if lo is not None:
                a, b = max(a, lo), min(b, hi); a = S[i] + int(np.ceil((a - S[i]) / 3)) * 3
            if (b - a) // 3 >= min_w:
                out.append((int(a), int(min((b - a) // 3, max_w))))
        i = j + 1
    return out[rng.integers(len(out))] if out else None


if __name__ == "__main__":
    lines = []
    log = lambda s="": (print(s, flush=True), lines.append(s))
    am = pd.read_csv(AUDIO_META); am["cycle"] = am.file_name.str.replace(".wav", "", regex=False)
    am["t"] = pd.to_datetime(am.timestamp).dt.tz_localize(None); am = am.set_index("cycle")
    pl = cached_plateaus()
    seg = pd.read_csv(CACHE / "segments.csv")
    order_of = lambda m: sorted([c for c in am[am.machine == m].index if (DENSE_DIR / f"{c}.npz").exists()], key=lambda c: am.loc[c, "t"])
    model_rpm = rpm_reference("becken_BWM5381IX")      # 고장기용 모델 기준 rpm (같은 모델 정상기)
    log("최종 설정 평가 (코스 정보 없음): ②-c 누적 기준, 15초 지속 사건 / ②-b 탈수 rpm / ⑤ 최근 5회 중 3회")
    summary = []
    for safety in [False, True]:
        pol = "누적+재수집(추천)" if safety else "누적만"
        log(f"\n===== 정책: {pol} =====")
        for mch in MACHINES:
            rng = np.random.default_rng(7)
            mon = WasherMonitor(rpm_model_centers=model_rpm if "flt" in mch else None, safety=safety)
            order = order_of(mch); recs, used_model = [], {}
            for c in order:
                F, S, st = load_cached(c)
                used_model[c] = mon.sound.model
                recs.append(mon.add_wash(c, am.loc[c, "t"], F, S, st, pl[pl.cycle == c].rpm.values, load_level(c), am.loc[c, "program_name"]))
            R = pd.DataFrame(recs); J = R[R.sound_role == "judge"]
            fp = J.sound_events.map(bool).mean() * 100; lfp = J.level_events.map(bool).mean() * 100
            alerts = [(i + 1, (R.when[i] - R.when[0]).days, a) for i, al in enumerate(R.alerts) for a in al
                      if a.startswith(("고장 의심", "주의", "기준 재수집"))]      # 안내성 문구(처음 쓰는 코스 등)는 빼고 셈
            log(f"[{mch}] 세탁 {len(R)} | 판정 {len(J) / len(R) * 100:.0f}% (기준 {int((R.sound_role == 'base').sum())}, 재수집 {int((R.sound_role == 'recollect').sum())}) "
                f"| ②-c 사건 세탁 {fp:.0f}% (평소보다 큰 소리 {lfp:.0f}%) | 탈수 느림 판정 {int(R.slow.sum())}/{int((R.rpm_role == 'judge').sum())}")
            for i, d, a in alerts[:8]:
                log(f"    알림: {i}번째 세탁({d}일째) {a}")
            if not alerts:
                log("    알림 없음")
            det = {}
            for name, (kor, kind) in SCN.items():
                n = 0
                for c in rng.permutation(list(J.wash)):
                    if n >= N_DET: break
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
                        sp = span_in(S, st, 0, rng=rng); f = 0.8
                    if sp is None: continue
                    t0, nw = sp; L = nw * 3
                    y, _ = sf.read(flac_of(c), start=t0 * SR, stop=(t0 + L) * SR, dtype="float32")
                    if len(y) < L * SR: continue
                    comp = make(name, len(y), SR, f, rng); keep = ~((S >= t0) & (S < t0 + L)); sid = st[np.argmin(np.abs(S - t0))]
                    for snr in [0, -6]:
                        Fw, Sw = window_feats(mix(y, comp, snr), t0)
                        Fm, Sm = np.concatenate([F[keep], Fw]), np.concatenate([S[keep], Sw]); stm = np.concatenate([st[keep], np.full(len(Sw), sid)])
                        ev = sustained_events(used_model[c].score(Fm, stm), Sm, stm)
                        det.setdefault((kor, snr), []).append(any(a < t0 + L and b > t0 for a, b, _ in ev))
                    n += 1
            d = {k: np.mean(v) * 100 for k, v in det.items()}
            log("    지속 고장 탐지 0 / -6 dB: " + ", ".join(f"{k} {d.get((k, 0), np.nan):.0f}/{d.get((k, -6), np.nan):.0f}%" for k, _ in SCN.values()))
            summary.append(dict(정책=pol, 기기=mch, 판정=len(J) / len(R) * 100, 오탐=fp, 음량오탐=lfp, 알림=sum(a.startswith("고장 의심") for _, _, a in alerts), **{f"{k}@{s}": v for (k, s), v in d.items()}))
    S = pd.DataFrame(summary)
    log("\n[정상기 3대 평균]"); log(S[~S.기기.str.contains("flt")].groupby("정책").mean(numeric_only=True).round(0).to_string())
    log("\n[고장기]"); log(S[S.기기.str.contains("flt")].set_index("정책").drop(columns="기기").round(0).to_string())
    (RESULTS / "final_evaluation.txt").write_text("\n".join(lines), encoding="utf-8")
