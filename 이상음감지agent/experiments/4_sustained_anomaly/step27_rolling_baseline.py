"""STEP 27. ②-c 기준 갱신 시험: 고정 기준(처음 10회) vs 갱신 기준(사건 없이 끝난 최근 10회).

배경(KUBO): 기준 세탁 10회가 모두 급수 물 온도 27~30°C. 3월(18°C)에 급수 '범위 밖'이 55%까지 올라
  정상 세탁의 대부분에서 사건이 남. 실제 가정도 수돗물 온도가 계절에 따라 바뀌므로 같은 문제가 생긴다.
갱신 기준: 판정할 때마다 '직전까지 사건 없이 끝난 세탁' 중 최근 10회로 기준(5회마다 다시 맞춤).
  사건이 난 세탁은 기준에 넣지 않는다 → 고장음이 기준에 흡수되는 것을 막는 장치(완전하진 않음: 놓친 약한 고장은 흡수될 수 있음).
측정: 정상기 3대, 기준 이후 세탁의 사건 난 비율(M=3, 5), 단계별 창 범위 밖 비율.
     더미 고장 탐지는 기준과 무관한 '한 세탁 안의 섞기'라 step24와 같은 방식으로 기준만 바꿔 일부 시나리오 확인.
출력: outputs/step27_report.txt
"""
import _paths  # noqa: F401  experiments 하위 폴더를 import 경로에 추가
import numpy as np, pandas as pd
from common import OUT
from sound_judge import Judge, STAGES
from step23b_course_baseline_events import load, runs, fit, K

REFIT = 5
MS = [3, 5]
MACHINES = ["KUBO-1_KBWM8321", "KUNFT_KWM5316", "becken_BWM5381IX"]


def ev(sc, S, st, m):
    return any(r["n"] >= m for r in runs(sc > 1, S, st))


if __name__ == "__main__":
    lines = []
    log = lambda s="": (print(s, flush=True), lines.append(s))
    log(f"②-c 기준 갱신: 고정(처음 {K}회) vs 갱신(사건 없이 끝난 최근 {K}회로 교체) vs 누적(처음 {K}회 + 사건 없던 최근 {K}회, {REFIT}회마다 다시 맞춤). 사건 판정은 M=5 기준으로 기준 편입 결정")
    am = pd.read_csv(__import__("common").AUDIO_META); am["cycle"] = am.file_name.str.replace(".wav", "", regex=False)
    am["t"] = pd.to_datetime(am.timestamp); am = am.set_index("cycle")
    for mch in MACHINES:
        J = Judge(mch)
        order = sorted(J.base_cycles + [c for c in am[am.machine == mch].index if c in set(J.judged_cycles)], key=lambda c: am.loc[c, "t"])
        order = [c for c in sorted(set(J.base_cycles) | set(order), key=lambda c: am.loc[c, "t"])]
        clean = list(J.base_cycles); roll = J.models["*"]; acc = J.models["*"]; since = 0
        res = {"고정": [], "갱신": [], "누적": []}
        for c in order:
            if c in J.base_cycles:
                continue
            F, S, st = load(c); stn = np.array(STAGES, dtype=object)[st]
            for name, mdl in [("고정", J.models["*"]), ("갱신", roll), ("누적", acc)]:
                sc = mdl.score(F.astype(np.float64), stn)
                res[name].append(dict(cycle=c, **{f"M{m}": ev(sc, S, st, m) for m in MS},
                                      **{s: (sc[st == i] > 1).mean() for i, s in enumerate(STAGES)}))
            if not res["갱신"][-1]["M5"]:
                clean.append(c)
            since += 1
            if since >= REFIT:
                roll = fit(clean[-K:]); acc = fit(list(J.base_cycles) + [c for c in clean[K:]][-K:]); since = 0
        for name, r in res.items():
            r = pd.DataFrame(r)
            log(f"[{mch}] {name}: 세탁 {len(r)} | 사건 난 세탁 M=3 {r.M3.mean() * 100:.0f}%, M=5 {r.M5.mean() * 100:.0f}% | "
                f"창 범위 밖 급수 {r['급수'].mean() * 100:.1f}% 세탁 {r['세탁'].mean() * 100:.1f}% 배수 {r['배수'].mean() * 100:.1f}%")
    (OUT / "step27_report.txt").write_text("\n".join(lines), encoding="utf-8")
