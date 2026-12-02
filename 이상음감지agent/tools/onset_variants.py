"""고장이 기준에 스며드는 문제 대책 비교 (tools/onset_eval.py와 같은 고장 시작 시험 + 정상기 오탐).

onset_eval 결과: 사건이 안 난 고장 세탁이 '사건 없던 세탁'으로 기준에 들어가 고장 소리를 평소로 배운다
(고장 세탁 중 사건 24~41%, 세탁 1회 시험 43~72%보다 낮음). 대책 후보:
  지금        : 사건 없던 세탁을 바로 기준 후보로
  지연 5      : 사건 없던 세탁은 판정 5회가 지난 뒤에 기준에 넣음 (그동안 반복 집계가 잡을 시간)
  엄격 3      : 범위 밖이 3창(9초) 이상 이어진 세탁은 사건이 아니어도 기준에 넣지 않음
  지연5+엄격3 : 둘 다   (1차 결과: outputs/results/onset_variants.txt — 모두 정상기 오탐이 늘어 2차로 아래를 비교)
2차: 지금 / 엄격 3 / 엄격 4(12초) / 의심 동결(최근 5회 중 사건이 있으면 기준에 넣지 않음) / 의심 동결+엄격 4
측정: 정상기 3대 사건 %·주의·고장 의심 수(고장 없음), 고장 시작 후 15회 동안 주의·고장 의심이 뜬 비율과 시점(합성 4종, 0 / -6 dB, 시작 8·16·24번째)
실행: python tools/onset_variants.py   출력: outputs/results/onset_variants.txt, onset_variants.csv
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd
from soundcare.config import RESULTS, CACHE, AUDIO_META, DENSE_DIR, BASE_WASHES
from soundcare.features import load_cached
from soundcare.monitor import WasherMonitor
from soundcare.level import load_level
from soundcare.reference import cached_plateaus
_argv, sys.argv = sys.argv, sys.argv[:1]
from onset_eval import mixed_wash, SCN, ONSETS, SNRS
sys.argv = _argv

NORMALS = ["becken_BWM5381IX", "KUNFT_KWM5316", "KUBO-1_KBWM8321"]
VARIANTS = {"지금": (0, 0, False), "엄격 3": (0, 3, False), "엄격 4": (0, 4, False), "의심 동결": (0, 0, True), "의심 동결+엄격 4": (0, 4, True)}
WATCH = 15


def run(order, feats, am, pl, lag, mr, fz, upto, mixed=None, start=None):
    mon = WasherMonitor(safety=True, lag=lag, max_run=mr, freeze=fz); first = {"주의": None, "고장 의심": None}; hits = 0; ev = []; notes = []
    for i, c in enumerate(order[:upto]):
        F, S, st, L = mixed[c] if (mixed is not None and i >= start) else feats[c]
        r = mon.add_wash(c, am.loc[c, "t"], F, S, st, pl[pl.cycle == c].rpm.values, L)
        if r["sound_role"] == "judge":
            ev.append(bool(r["sound_events"] or r["level_events"]))
        if start is not None and i >= start:
            hits += bool(r["sound_events"] or r["level_events"])
        for a in r["alerts"]:
            if "탈수" in a:
                continue
            notes.append(a.split(":")[0])
            for k in first:
                if a.startswith(k) and first[k] is None and start is not None and i >= start:
                    first[k] = i - start + 1
    return first, hits, ev, notes


if __name__ == "__main__":
    lines = []
    log = lambda s="": (print(s, flush=True), lines.append(s))
    am = pd.read_csv(AUDIO_META); am["cycle"] = am.file_name.str.replace(".wav", "", regex=False)
    am["t"] = pd.to_datetime(am.timestamp).dt.tz_localize(None); am = am.set_index("cycle")
    pl = cached_plateaus(); seg = pd.read_csv(CACHE / "segments.csv")
    rows, nrows = [], []
    for m in NORMALS:
        order = sorted([c for c in am[am.machine == m].index if (DENSE_DIR / f"{c}.npz").exists()], key=lambda c: am.loc[c, "t"])
        feats = {c: (*load_cached(c), load_level(c)) for c in order}
        for v, (lag, mr, fz) in VARIANTS.items():
            _, _, ev, notes = run(order, feats, am, pl, lag, mr, fz, len(order))
            nrows.append(dict(variant=v, machine=m, 사건=np.mean(ev) * 100, 주의=notes.count("주의"), 고장의심=notes.count("고장 의심")))
        first_on = BASE_WASHES + min(ONSETS) - 1
        for name, (kor, kind) in SCN.items():
            for snr in SNRS:
                mixed = {}
                for c in order[first_on:]:
                    rng = np.random.default_rng(abs(hash((m, name, snr, c))) % 2 ** 32)
                    mixed[c] = mixed_wash(c, name, kind, snr, seg, pl, rng)
                for on in ONSETS:
                    start = BASE_WASHES + on - 1
                    if start + WATCH > len(order):
                        continue
                    for v, (lag, mr, fz) in VARIANTS.items():
                        first, hits, _, _ = run(order, feats, am, pl, lag, mr, fz, start + WATCH, mixed, start)
                        rows.append(dict(variant=v, machine=m, 고장=kor, snr=snr, onset=on, 주의=first["주의"], 고장의심=first["고장 의심"], 사건=hits / WATCH))
                print(f"  {m} {kor} {snr:+d}dB 완료", flush=True)
    N, D = pd.DataFrame(nrows), pd.DataFrame(rows)
    D.to_csv(RESULTS / "onset_variants2.csv", index=False, encoding="utf-8-sig")
    log("고장이 기준에 스며드는 문제 대책 비교")
    log("\n[정상기 3대 (고장 없음)] 사건 % 평균, 주의·고장 의심 합계 (탈수 제외)")
    log(N.groupby("variant", sort=False).agg(사건=("사건", "mean"), 주의=("주의", "sum"), 고장의심=("고장의심", "sum")).round(1).to_string())
    for snr in SNRS:
        log(f"\n[고장 시작 후 {WATCH}회, SNR {snr:+d} dB] 고장 의심이 뜬 비율 / 주의가 뜬 비율 / 고장 세탁 중 사건 %, (고장 의심 시점 중앙값)")
        for kor in D.고장.unique():
            out = []
            for v in VARIANTS:
                g = D[(D.snr == snr) & (D.고장 == kor) & (D.variant == v)]
                a, c = g.고장의심.dropna(), g.주의.dropna()
                out.append(f"{v} {len(a)}/{len(g)}·{len(c)}/{len(g)}·{g.사건.mean() * 100:.0f}%" + (f"({np.median(a):.0f})" if len(a) else ""))
            log(f"  {kor}: " + " | ".join(out))
    (RESULTS / "onset_variants2.txt").write_text("\n".join(lines), encoding="utf-8")
