"""레드팀 점검 2·3: 우리 가정(정상 세탁기가 점점 변함)에서 약한 곳을 직접 시험한다.

시험 2 '서서히 커지는 고장': 고장 시작 세탁부터 15회 동안 고장음 크기를 -20 dB → 0 dB로 고르게 키운다(합성 4종).
        갑자기 0 dB로 시작하는 고장 시작 시험(tools/onset_eval.py)과 비교 → 약한 동안 기준에 스며드는지.
시험 3 '고장 아닌 새 소리': LG 공식 정상 작동음(변형 없음, data/lg_audio) — 급수 소리를 급수에, 탈수·배수 소리를 배수에 —
        를 0 dB로 매 세탁(100%) 또는 세탁의 40%에 섞는다. 새 세제·새 빨래 습관·주변 소음처럼 '고장은 아닌데 새로운 소리'의 대용.
        여기서 뜨는 고장 의심은 모두 잘못된 알림이다.
공통: LARCO 정상기 3대의 실제 세탁 순서, 최종 모니터(현재 config), 고장·새 소리 시작 = 기준 수집 뒤 8·20번째 세탁, 15회 관찰.
실행: python tools/redteam_tests.py   출력: outputs/results/redteam_tests.txt, redteam_tests.csv
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd, soundfile as sf
from soundcare.config import RESULTS, CACHE, SR, AUDIO_META, DENSE_DIR, BASE_WASHES
from soundcare.features import load_cached, window_feats
from soundcare.monitor import WasherMonitor
from soundcare.level import load_level, window_level
from soundcare.reference import cached_plateaus
from soundcare import dummy_faults, dummy_faults_lg
from soundcare.dummy_faults import mix
_argv, sys.argv = sys.argv, sys.argv[:1]
from evaluate import flac_of, span_in, SCN
sys.argv = _argv

NORMALS = ["becken_BWM5381IX", "KUNFT_KWM5316", "KUBO-1_KBWM8321"]
ONSETS, WATCH = [8, 20], 15
BENIGN = {"LG 급수 소리": ("R6_valve", "fill"), "LG 탈수·배수 소리": ("R3_pump", "drain")}


def mixed(c, comp_fn, kind, snr, seg, pl, rng):
    F, S, st = load_cached(c); L = load_level(c)
    if kind == "spin":
        p = pl[(pl.cycle == c) & (pl.end - pl.start >= 34)]
        if not len(p): return F, S, st, L
        q = p.iloc[rng.integers(len(p))]; sp = span_in(S, st, 2, int(q.start), int(q.end), rng); f = q.rpm / 60
    elif kind == "drain":
        g = seg[(seg.cycle == c) & (seg.stage == "배수")]
        if not len(g): return F, S, st, L
        q = g.iloc[rng.integers(len(g))]; sp = span_in(S, st, 2, int(q.start), int(q.end), rng); f = 1.0
    else:
        sp = span_in(S, st, 0, rng=rng); f = 0.8
    if sp is None: return F, S, st, L
    t0, nw = sp; n = nw * 3
    y, _ = sf.read(flac_of(c), start=t0 * SR, stop=(t0 + n) * SR, dtype="float32")
    if len(y) < n * SR: return F, S, st, L
    ym = mix(y, comp_fn(len(y), f, rng), snr)
    Fw, Sw = window_feats(ym, t0); Lw = window_level(ym, Sw - t0)
    keep = ~((S >= t0) & (S < t0 + n)); sid = st[np.argmin(np.abs(S - t0))]
    o = np.argsort(np.concatenate([S[keep], Sw]))
    return (np.concatenate([F[keep], Fw])[o], np.concatenate([S[keep], Sw])[o],
            np.concatenate([st[keep], np.full(len(Sw), sid)])[o], np.concatenate([L[keep], Lw])[o])


def sequence(order, am, pl, start, wash_feats):
    """start부터 wash_feats(i)가 돌려주는 특징을 넣는다(None이면 원본). → 첫 주의·고장 의심 세탁(시작 후 몇 번째), 사건 수."""
    mon = WasherMonitor(safety=True); first = {"주의": None, "고장 의심": None}; hits = 0
    for i, c in enumerate(order[:start + WATCH]):
        x = wash_feats(i - start, c) if i >= start else None
        F, S, st, L = x if x is not None else (*load_cached(c), load_level(c))
        r = mon.add_wash(c, am.loc[c, "t"], F, S, st, pl[pl.cycle == c].rpm.values, L)
        if i >= start:
            hits += bool(r["sound_events"] or r["level_events"])
            for a in r["alerts"]:
                for k in first:
                    if a.startswith(k) and first[k] is None and "탈수" not in a:
                        first[k] = i - start + 1
    return first, hits


if __name__ == "__main__":
    lines = []
    log = lambda s="": (print(s, flush=True), lines.append(s))
    am = pd.read_csv(AUDIO_META); am["cycle"] = am.file_name.str.replace(".wav", "", regex=False)
    am["t"] = pd.to_datetime(am.timestamp).dt.tz_localize(None); am = am.set_index("cycle")
    pl = cached_plateaus(); seg = pd.read_csv(CACHE / "segments.csv")
    rows = []
    for m in NORMALS:
        order = sorted([c for c in am[am.machine == m].index if (DENSE_DIR / f"{c}.npz").exists()], key=lambda c: am.loc[c, "t"])
        for on in ONSETS:
            start = BASE_WASHES + on - 1
            if start + WATCH > len(order):
                continue
            # 시험 2: 서서히 커지는 고장
            for name, (kor, kind) in SCN.items():
                rng = np.random.default_rng(abs(hash((m, name, on))) % 2 ** 32)
                comp = lambda n, f, r, name=name: dummy_faults.make(name, n, SR, f, r)
                ramp = lambda k, c: mixed(c, comp, kind, -20 + 20 * k / (WATCH - 1), seg, pl, rng)
                first, hits = sequence(order, am, pl, start, ramp)
                rows.append(dict(test="서서히 커지는 고장", machine=m, 소리=kor, onset=on, **first, 사건=hits))
                print(f"  [2] {m} {kor} 시작 {on}: 주의 {first['주의']} / 고장 의심 {first['고장 의심']} (사건 {hits}/{WATCH})", flush=True)
            # 시험 3: 고장 아닌 새 소리
            for kor, (code, kind) in BENIGN.items():
                for rate in [1.0, 0.4]:
                    rng = np.random.default_rng(abs(hash((m, code, on, rate))) % 2 ** 32)
                    on_wash = rng.random(WATCH) < rate
                    comp = lambda n, f, r, code=code: dummy_faults_lg.make(code, n, SR, f, r, control=True)
                    benign = lambda k, c: mixed(c, comp, kind, 0, seg, pl, rng) if on_wash[k] else None
                    first, hits = sequence(order, am, pl, start, benign)
                    rows.append(dict(test=f"고장 아닌 새 소리 {int(rate * 100)}%", machine=m, 소리=kor, onset=on, **first, 사건=hits))
                    print(f"  [3] {m} {kor} {int(rate * 100)}% 시작 {on}: 주의 {first['주의']} / 고장 의심 {first['고장 의심']} (사건 {hits}/{WATCH})", flush=True)
    D = pd.DataFrame(rows); D.to_csv(RESULTS / "redteam_tests.csv", index=False, encoding="utf-8-sig")
    log(f"레드팀 점검 2·3 (LARCO 정상기 3대 실제 세탁 순서, 시작 후 {WATCH}회 관찰, 현재 설정)")
    for t, g0 in D.groupby("test", sort=False):
        log(f"\n[{t}] 고장 의심이 뜬 경우 / 주의가 뜬 경우, (고장 의심 시점 중앙값), 시작 후 사건 수 평균")
        for s, g in g0.groupby("소리", sort=False):
            a, c = g["고장 의심"].dropna(), g["주의"].dropna()
            log(f"  {s}: 고장 의심 {len(a)}/{len(g)}" + (f" ({np.median(a):.0f}번째)" if len(a) else "") + f", 주의 {len(c)}/{len(g)}, 사건 {g.사건.mean():.1f}/{WATCH}")
    log("\n해석: 서서히 커지는 고장은 고장 시작 시험(갑자기 0 dB)과 비교한다. 고장 아닌 새 소리에서 뜬 고장 의심은 모두 잘못된 알림이다.")
    (RESULTS / "redteam_tests.txt").write_text("\n".join(lines), encoding="utf-8")
