"""알림 단위로 본 절충: 세탁 단위 사건이 아니라 사용자가 받는 '고장 의심 알림'으로 설정을 비교.

- 오탐 알림: LARCO 정상기 3대의 실제 세탁 시간순으로 ⑤(최근 세탁 5회 중 3회)를 적용해 알림 수를 센다.
- 고장 후 알림까지: 고장이 생긴 뒤 계속 남는다고 보고, 세탁마다 독립적으로 확률 p(MIMII 15초 지속 탐지율)로 사건이 난다고 둔다.
  최근 5회 중 3회 조건으로 몬테카를로 → 알림까지 걸린 세탁 수 중앙값, 30회 안 알림 비율.
설정: 현재(α 1.0) / α 0.9 / α 0.8, 평활 없음, 15초 지속. 사건 판정은 tools/tune_detection과 같은 방식(근사).
실행: python tools/alert_tradeoff.py   출력: outputs/alert_tradeoff.txt
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd
from soundcare.config import CACHE, RESULTS, AUDIO_META, DENSE_DIR
from soundcare.features import load_cached
from soundcare.monitor import WasherMonitor
from soundcare.reference import cached_plateaus
from soundcare.events import runs, RepeatCounter

CONFIGS = [1.0, 0.9, 0.8]
NORMALS = ["becken_BWM5381IX", "KUNFT_KWM5316", "KUBO-1_KBWM8321"]
rng = np.random.default_rng(0)

if __name__ == "__main__":
    lines = []
    log = lambda s="": (print(s, flush=True), lines.append(s))
    am = pd.read_csv(AUDIO_META); am["cycle"] = am.file_name.str.replace(".wav", "", regex=False)
    am["t"] = pd.to_datetime(am.timestamp).dt.tz_localize(None); am = am.set_index("cycle")
    pl = cached_plateaus()
    G = pd.read_csv(RESULTS / "tune_grid.csv")
    rows = []
    for a in CONFIGS:
        alerts, washes_n, ev_n = 0, 0, 0
        for mch in NORMALS:
            order = sorted([c for c in am[am.machine == mch].index if (DENSE_DIR / f"{c}.npz").exists()], key=lambda c: am.loc[c, "t"])
            mon = WasherMonitor(safety=True); rc = RepeatCounter()
            for c in order:
                F, S, st = load_cached(c); model = mon.sound.model
                r = mon.add_wash(c, am.loc[c, "t"], F, S, st, pl[pl.cycle == c].rpm.values)
                if r["sound_role"] != "judge":
                    continue
                ev = any(x["n"] >= 5 for x in runs(model.score(F, st) > a, S, st))
                washes_n += 1; ev_n += ev
                if rc.add("지속 이상음", am.loc[c, "t"], c, ev):
                    alerts += 1; rc.reset("지속 이상음")      # 점검 후 초기화했다고 보고 계속 센다
        g = G[(G.alpha == a) & (G.k == 1) & (G.M == 5)].iloc[0]
        p_pump = np.mean([g[c] for c in G if c.startswith("pump|") and c.endswith("|abnormal")])
        p_valve = np.mean([g[c] for c in G if c.startswith("valve|") and c.endswith("|abnormal")])

        def to_alert(p, sims=20000, horizon=60):
            hit = rng.random((sims, horizon)) < p
            out = []
            for h in hit:
                idx = np.flatnonzero(h)
                k = next((i for i in range(2, len(idx)) if idx[i] - idx[i - 2] < 5), None)
                out.append(idx[k] + 1 if k is not None else np.inf)
            out = np.array(out)
            return np.median(out), np.mean(out <= 30)
        mp, rp = to_alert(p_pump); mv, rv = to_alert(p_valve)
        rows.append(dict(α=a, 정상세탁_사건=ev_n / washes_n * 100, 정상기_오탐알림=alerts, 판정세탁=washes_n,
                         펌프_세탁당탐지=p_pump * 100, 펌프_알림까지_세탁=mp, 펌프_30회안_알림=rp * 100,
                         밸브_세탁당탐지=p_valve * 100, 밸브_30회안_알림=rv * 100))
        log(f"α={a}: 정상 세탁 사건 {ev_n / washes_n * 100:.0f}% → 정상기 3대 오탐 알림 {alerts}회 (판정 세탁 {washes_n}) | "
            f"펌프 고장 세탁당 {p_pump * 100:.0f}% → 알림까지 중앙값 {mp:.0f}회 세탁, 30회 안 {rp * 100:.0f}% | 밸브 30회 안 {rv * 100:.0f}%")
    pd.DataFrame(rows).to_csv(RESULTS / "alert_tradeoff.csv", index=False, encoding="utf-8-sig")
    (RESULTS / "alert_tradeoff.txt").write_text("\n".join(lines), encoding="utf-8")
