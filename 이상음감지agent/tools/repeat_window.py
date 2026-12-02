"""⑤ 반복 집계 규칙 비교 (사건 3회 고정): 날짜 기준 14일 / 7일 / 5일, 횟수 기준 최근 세탁 7회·5회 중 3회.

A. LARCO 실제 세탁 순서: 정상기 3대 잘못된 알림, 고장기 첫 알림 시점 (최종 설정: 15초 지속 + 평소보다 큰 소리 + 탈수 느림)
   ※ LARCO는 실험실이라 하루에 여러 번 세탁한 날이 많아 가정의 세탁 빈도와 다르다.
B. 가정 세탁 빈도별 몬테카를로 (세탁마다 독립 가정, 2만 번)
   - 고장 후 알림: 세탁 1회 사건 확률 p로 30일 안 알림 비율, 알림까지 일수 중앙값
   - 정상 오탐 알림: 세탁 1회 사건 확률 q(정상기 실측 3%)로 1년 동안 잘못된 알림이 1번 이상 날 확률
   세탁 빈도: 매일 / 주 4회 / 주 2회
실행: python tools/repeat_window.py   출력: outputs/results/repeat_window.txt
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd
from soundcare.config import RESULTS, AUDIO_META, DENSE_DIR, N_REPEAT
from soundcare.features import load_cached
from soundcare.monitor import WasherMonitor
from soundcare.level import load_level
from soundcare.reference import cached_plateaus, rpm_reference

MACHINES = ["becken_BWM5381IX", "KUNFT_KWM5316", "KUBO-1_KBWM8321", "becken-flt_BWM5381IX"]
RULES = [("14일 안", "d", 14), ("7일 안", "d", 7), ("5일 안", "d", 5), ("최근 7회 중", "w", 7), ("최근 5회 중", "w", 5)]
FREQ = {"매일": [0, 1, 2, 3, 4, 5, 6], "주 4회": [0, 2, 4, 6], "주 2회": [2, 6]}
P_FAULT = [0.72, 0.43, 0.38, 0.15]      # 합성 배수펌프 0 dB, 합성 베어링 0 dB, MIMII 펌프 평균, MIMII 펌프 id_04
Q_NORMAL = 0.03
rng = np.random.default_rng(1)


def wash_days(freq, n_days):
    return np.array([d for d in range(n_days) if d % 7 in FREQ[freq]], float)


def first_alert(hit, days, rule, n=N_REPEAT):
    """세탁별 사건 여부 hit, 세탁 날짜 days → 규칙상 첫 알림 세탁 번호 (없으면 None)."""
    kind, k = rule
    idx = np.flatnonzero(hit)
    for j in range(n - 1, len(idx)):
        i0, i1 = idx[j - n + 1], idx[j]
        if (kind == "d" and days[i1] - days[i0] < k) or (kind == "w" and i1 - i0 < k):
            return i1
    return None


if __name__ == "__main__":
    lines = []
    log = lambda s="": (print(s, flush=True), lines.append(s))
    am = pd.read_csv(AUDIO_META); am["cycle"] = am.file_name.str.replace(".wav", "", regex=False)
    am["t"] = pd.to_datetime(am.timestamp).dt.tz_localize(None); am = am.set_index("cycle")
    pl = cached_plateaus(); model_rpm = rpm_reference("becken_BWM5381IX")
    log(f"⑤ 반복 집계 규칙 비교 (같은 종류 사건 {N_REPEAT}회)")
    log("\n[A. LARCO 실제 세탁 순서] 고장 의심 알림 (몇 번째 세탁, 며칠째)")
    rec = {}
    for m in MACHINES:
        order = sorted([c for c in am[am.machine == m].index if (DENSE_DIR / f"{c}.npz").exists()], key=lambda c: am.loc[c, "t"])
        mon = WasherMonitor(rpm_model_centers=model_rpm if "flt" in m else None, safety=True); R = []
        for c in order:
            F, S, st = load_cached(c)
            R.append(mon.add_wash(c, am.loc[c, "t"], F, S, st, pl[pl.cycle == c].rpm.values, load_level(c)))
        R = pd.DataFrame(R)
        days = ((R.when - R.when.min()).dt.total_seconds() / 86400).values
        rec[m] = (days, {"지속 이상음": R.sound_events.map(bool).values, "평소보다 큰 소리": R.level_events.map(bool).values,
                         "탈수 느림": R.slow.values.astype(bool)})
    for name, kind, k in RULES:
        for m in MACHINES:
            days, hits = rec[m]
            out = [f"{kk} {i + 1}번째({int(days[i])}일)" for kk, h in hits.items() for i in [first_alert(h, days, (kind, k))] if i is not None]
            log(f"  {name} 3회 | {m}: " + (", ".join(out) if out else "알림 없음"))
    log("\n[B. 가정 세탁 빈도별 (세탁마다 독립 가정)]")
    rows = []
    for fq in FREQ:
        d30, d365 = wash_days(fq, 30), wash_days(fq, 365)
        for name, kind, k in RULES:
            r = dict(세탁빈도=fq, 규칙=f"{name} 3회")
            for p in P_FAULT:
                fa = [first_alert(rng.random(len(d30)) < p, d30, (kind, k)) for _ in range(20000)]
                ok = [d30[x] for x in fa if x is not None]
                r[f"p={p:.2f} 30일안"] = f"{len(ok) / len(fa) * 100:.0f}%"
                r[f"p={p:.2f} 중앙값"] = f"{np.median(ok) + 1:.0f}일" if len(ok) > len(fa) / 2 else "-"
            r["정상 1년 오탐알림"] = f"{np.mean([first_alert(rng.random(len(d365)) < Q_NORMAL, d365, (kind, k)) is not None for _ in range(20000)]) * 100:.1f}%"
            rows.append(r)
    log(pd.DataFrame(rows).to_string(index=False))
    log(f"\np: 세탁 1회 사건 확률 (0.72 합성 배수펌프 0 dB, 0.43 합성 베어링 0 dB, 0.38 MIMII 펌프 평균, 0.15 MIMII 펌프 id_04). 정상은 q={Q_NORMAL}.")
    log("정상 사건은 실제로는 뭉쳐서 나는 경향이 있어(새 코스, 계절) 독립 가정보다 오탐 알림이 많을 수 있다.")
    (RESULTS / "repeat_window.txt").write_text("\n".join(lines), encoding="utf-8")
