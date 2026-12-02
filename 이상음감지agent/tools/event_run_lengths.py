"""'왜 15초인가': 판정 세탁에서 '평소와 다름'(범위 밖 창)이 이어진 구간을 길이별로 센다.

최종 설정(누적 기준 + 재수집, 소리 판정만)으로 기기 4대의 판정 세탁 점수를 만들고, 같은 단계에서 이어진 범위 밖 구간
(사이 1창 끊김 허용) 길이 분포를 정상기와 고장기로 나눠 본다.
실행: python tools/event_run_lengths.py   출력: outputs/results/event_run_lengths.txt
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd
import soundcare.config as cfg
from soundcare.config import RESULTS, AUDIO_META, DENSE_DIR, WIN_S
from soundcare.features import load_cached
from soundcare.baseline import CumulativeBaseline
from soundcare.events import runs

MACHINES = ["becken_BWM5381IX", "KUNFT_KWM5316", "KUBO-1_KBWM8321", "becken-flt_BWM5381IX"]
BINS = [(3, 9), (9, 15), (15, 30), (30, 60), (60, 10 ** 9)]
LABEL = ["3~8초", "9~14초", "15~29초", "30~59초", "60초 이상"]

if __name__ == "__main__":
    cfg.LEVEL_ON = False
    am = pd.read_csv(AUDIO_META); am["cycle"] = am.file_name.str.replace(".wav", "", regex=False)
    am["t"] = pd.to_datetime(am.timestamp).dt.tz_localize(None); am = am.set_index("cycle")
    rows = []
    for m in MACHINES:
        order = sorted([c for c in am[am.machine == m].index if (DENSE_DIR / f"{c}.npz").exists()], key=lambda c: am.loc[c, "t"])
        b, L, n = CumulativeBaseline(), [], 0
        for c in order:
            F, S, st = load_cached(c); r = b.step(c, F, S, st)
            if r["role"] == "judge":
                n += 1; L += [x["n"] * WIN_S for x in runs(r["score"] > 1, S, st)]
        L = np.array(L)
        rows.append(dict(기기=m, 판정세탁=n, **{lab: int(((L >= a) & (L < z)).sum()) for lab, (a, z) in zip(LABEL, BINS)}))
    D = pd.DataFrame(rows).set_index("기기")
    D.loc["정상기 3대 합계"] = D.iloc[:3].sum()
    txt = "범위 밖 창이 이어진 구간 수 (길이별, 판정 세탁 전체)\n" + D.to_string()
    print(txt); (RESULTS / "event_run_lengths.txt").write_text(txt, encoding="utf-8")
