"""반복 등급(최근 세탁 5회 중 사건 세탁 수)별로 정상 세탁기와 고장(더미) 세탁기에서 얼마나 나오는가 → 등급별 고장 비율.

tools/severity_grades.py 결과: 세탁 1회의 '평소와 다른 정도'(사건 점수)는 정상 사건(1.04~1.53)과 고장 더미 사건(중앙값 약 1.2, 최대 1.7)이
겹쳐 등급으로 쓸 수 없었다. 구별력은 '사건이 났나'(정상 3% vs 고장 더미 33%)와 '반복되나'에서 나온다.

등급 = 최근 판정 세탁 5회 중 ②-c 사건이 난 세탁 수: 0 / 1 = 약 / 2 = 중 / 3 이상 = 강(= 고장 의심 알림)
  정상: LARCO 정상기 3대의 실제 세탁 순서에서 5회씩 밀어 가며 센 실측
  고장: 고장이 계속 남는다고 보고, 세탁 1회 사건 확률 p(합성 고장 더미 실측, tools/severity_grades.csv)로 이항 계산(세탁마다 독립 가정)
등급별 '고장일 비율' = 고장 비율 가정(1·5·20%)에 따라 베이즈 계산. 실제 고장 비율을 모르므로 예시다.
실행: python tools/repeat_grades.py   출력: outputs/results/repeat_grades.txt
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd
from math import comb
from soundcare.config import RESULTS, AUDIO_META, DENSE_DIR, REPEAT_LAST
from soundcare.features import load_cached
from soundcare.monitor import WasherMonitor
from soundcare.level import load_level
from soundcare.reference import cached_plateaus

NORMALS = ["becken_BWM5381IX", "KUNFT_KWM5316", "KUBO-1_KBWM8321"]
GRADES = [(0, "0회"), (1, "약 (1회)"), (2, "중 (2회)"), (3, "강 (3회 이상, 알림)")]


def gidx(k):
    return min(k, 3)


if __name__ == "__main__":
    lines = []
    log = lambda s="": (print(s, flush=True), lines.append(s))
    am = pd.read_csv(AUDIO_META); am["cycle"] = am.file_name.str.replace(".wav", "", regex=False)
    am["t"] = pd.to_datetime(am.timestamp).dt.tz_localize(None); am = am.set_index("cycle")
    pl = cached_plateaus()
    cnt = np.zeros(4)
    for m in NORMALS:
        order = sorted([c for c in am[am.machine == m].index if (DENSE_DIR / f"{c}.npz").exists()], key=lambda c: am.loc[c, "t"])
        mon = WasherMonitor(safety=True); ev = []
        for c in order:
            F, S, st = load_cached(c)
            r = mon.add_wash(c, am.loc[c, "t"], F, S, st, pl[pl.cycle == c].rpm.values, load_level(c))
            if r["sound_role"] == "judge":
                ev.append(bool(r["sound_events"]))
        for i in range(REPEAT_LAST - 1, len(ev)):
            cnt[gidx(sum(ev[i - REPEAT_LAST + 1:i + 1]))] += 1
    pn = cnt / cnt.sum()
    D = pd.read_csv(RESULTS / "severity_grades.csv"); F = D[D.kind == "고장(더미)"]
    ps = {"0 dB": (F[F.snr == 0].S > 0).mean(), "-6 dB": (F[F.snr == -6].S > 0).mean()}
    binom = lambda p: np.array([sum(comb(5, k) * p ** k * (1 - p) ** (5 - k) for k in range(5 + 1) if gidx(k) == g) for g in range(4)])
    log(f"반복 등급별 빈도 (최근 판정 세탁 {REPEAT_LAST}회 중 ②-c 사건 세탁 수)")
    log(f"정상: LARCO 정상기 3대 실측 {int(cnt.sum())}구간 / 고장(더미): 세탁 1회 사건 확률 0 dB {ps['0 dB'] * 100:.0f}%, -6 dB {ps['-6 dB'] * 100:.0f}%로 이항 계산")
    log("\n| 등급 | 정상 세탁기 | 고장(더미) 0 dB | 고장(더미) -6 dB |")
    log("|---|---|---|---|")
    PF = {k: binom(p) for k, p in ps.items()}
    for g, (_, name) in enumerate(GRADES):
        log(f"| {name} | {pn[g] * 100:.1f}% | {PF['0 dB'][g] * 100:.1f}% | {PF['-6 dB'][g] * 100:.1f}% |")
    log("\n[등급이 나왔을 때 고장일 비율] 고장 비율 가정별 (정상기에서 0회인 등급은 0.5회로 보수적으로 둠)")
    floor = 0.5 / cnt.sum()
    for snr in ["0 dB", "-6 dB"]:
        for prior in [0.01, 0.05, 0.2]:
            out = []
            for g, (_, name) in enumerate(GRADES[1:], 1):
                a, b = PF[snr][g] * prior, max(pn[g], floor) * (1 - prior)
                out.append(f"{name.split(' ')[0]} {a / (a + b) * 100:.0f}%")
            log(f"  고장 {snr}, 고장 비율 {prior * 100:.0f}% 가정: " + ", ".join(out))
    log("\n주의: 고장 쪽은 합성 더미 소리이고 세탁마다 독립이라고 가정했다. 실제 고장 비율과 실제 고장음의 탐지율을 모르므로 숫자는 예시이며 '고장 확률'로 표기하지 않는다.")
    (RESULTS / "repeat_grades.txt").write_text("\n".join(lines), encoding="utf-8")
