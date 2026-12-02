"""사용자 변경 알림(버튼)과 고장 의심 확인 질문이 잘못된 알림을 줄이는지, 진짜 고장을 덮지는 않는지.

LARCO 정상기 3대의 실제 세탁 순서, 기준 수집 뒤 8번째 세탁부터 15회 관찰. 섞는 소리는 tools/redteam_tests.py와 같다.
  고장 아닌 새 소리(LG 정상 작동음, 매 세탁) — 새 세제·세탁기 이동처럼 계속 이어지는 변화의 대용
    A 아무 조치 없음
    B 변화 직전에 사용자가 '바꿈' 버튼을 누름 (user_change)
    C 고장 의심과 함께 나온 질문에 '예'라고 답함 (answer_change(True))
  진짜 고장(합성 배수펌프 0 dB, 매 세탁)
    D 질문에 '아니오' → 점검 권장 유지 (확인용)
    E 질문에 '예'라고 잘못 답함 → 고장이 새 기준에 들어가 다시는 안 잡히는지 (위험 측정)
값: 시작 후 고장 의심이 뜬 횟수(질문에 답한 뒤 다시 뜬 것 포함)
실행: python tools/user_change_test.py   출력: outputs/results/user_change_test.txt
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd
from soundcare.config import RESULTS, CACHE, SR, AUDIO_META, DENSE_DIR, BASE_WASHES
from soundcare.features import load_cached
from soundcare.level import load_level
from soundcare.monitor import WasherMonitor
from soundcare.reference import cached_plateaus
from soundcare import dummy_faults, dummy_faults_lg
_argv, sys.argv = sys.argv, sys.argv[:1]
from redteam_tests import mixed
sys.argv = _argv

NORMALS = ["becken_BWM5381IX", "KUNFT_KWM5316", "KUBO-1_KBWM8321"]
ON, WATCH = 8, 15
SOUNDS = {"LG 급수 소리(고장 아님)": ("benign", "R6_valve", "fill"), "LG 탈수·배수 소리(고장 아님)": ("benign", "R3_pump", "drain"),
          "배수펌프 막힘(합성 고장)": ("fault", "S3_pump", "drain")}


def run(order, am, pl, start, feats, policy):
    mon = WasherMonitor(safety=True); alerts, answered, after = [], False, []
    for i, c in enumerate(order[:start + WATCH]):
        if policy == "B" and i == start:
            mon.user_change("세제 바꿈")
        F, S, st, L = feats[c] if (i >= start and c in feats) else (*load_cached(c), load_level(c))
        r = mon.add_wash(c, am.loc[c, "t"], F, S, st, pl[pl.cycle == c].rpm.values, L)
        if i >= start:
            if alerts:                                    # 첫 고장 의심 뒤에도 '평소와 다름'이 계속 나는가
                after.append(bool(r["sound_events"] or r["level_events"]))
            for a in r["alerts"]:
                if a.startswith("고장 의심") and "탈수" not in a:
                    alerts.append(i - start + 1)
            if r.get("question") and policy in "CDE" and not answered:
                mon.answer_change(policy in "CE"); answered = True
    return alerts, after


if __name__ == "__main__":
    lines = []
    log = lambda s="": (print(s, flush=True), lines.append(s))
    am = pd.read_csv(AUDIO_META); am["cycle"] = am.file_name.str.replace(".wav", "", regex=False)
    am["t"] = pd.to_datetime(am.timestamp).dt.tz_localize(None); am = am.set_index("cycle")
    pl = cached_plateaus(); seg = pd.read_csv(CACHE / "segments.csv")
    rows = []
    for m in NORMALS:
        order = sorted([c for c in am[am.machine == m].index if (DENSE_DIR / f"{c}.npz").exists()], key=lambda c: am.loc[c, "t"])
        start = BASE_WASHES + ON - 1
        for name, (typ, code, kind) in SOUNDS.items():
            rng = np.random.default_rng(abs(hash((m, code))) % 2 ** 32)
            if typ == "benign":
                comp = lambda n, f, r, code=code: dummy_faults_lg.make(code, n, SR, f, r, control=True)
            else:
                comp = lambda n, f, r, code=code: dummy_faults.make(code, n, SR, f, r)
            feats = {c: mixed(c, comp, kind, 0, seg, pl, rng) for c in order[start:start + WATCH]}
            for pol in (["A", "B", "C"] if typ == "benign" else ["D", "E"]):
                al, after = run(order, am, pl, start, feats, pol)
                rows.append(dict(machine=m, 소리=name, 조치=pol, 고장의심=len(al), 시점=al, 이후사건=sum(after), 이후세탁=len(after)))
                print(f"  {m} {name} {pol}: 고장 의심 {al}, 첫 알림 뒤 사건 {sum(after)}/{len(after)}", flush=True)
    D = pd.DataFrame(rows); D.to_csv(RESULTS / "user_change_test.csv", index=False, encoding="utf-8-sig")
    lab = {"A": "조치 없음", "B": "변화 직전 '바꿈' 버튼", "C": "질문에 '예'", "D": "질문에 '아니오'", "E": "질문에 '예'라고 잘못 답함"}
    log(f"사용자 변경 알림·확인 질문 시험 (LARCO 정상기 3대, 시작 후 {WATCH}회, 고장 의심 횟수 = 기기 3대 합계)")
    for name, g0 in D.groupby("소리", sort=False):
        log(f"\n[{name}]")
        for pol, g in g0.groupby("조치", sort=False):
            log(f"  {lab[pol]}: 고장 의심 {g.고장의심.sum()}회 (기기별 {list(g.고장의심)}, 시점 {list(g.시점)}), "
                f"첫 알림 뒤 '평소와 다름' {g.이후사건.sum()}/{g.이후세탁.sum()}세탁")
    log("\n해석: 고장 아닌 새 소리에서는 고장 의심이 적을수록 좋다(B·C가 A보다 적어야 함). 진짜 고장에서 E는 사용자가 잘못 답하면 "
        "고장이 새 기준에 들어가는 위험이다 — E에서도 다시 뜨면 위험이 작다.")
    (RESULTS / "user_change_test.txt").write_text("\n".join(lines), encoding="utf-8")
