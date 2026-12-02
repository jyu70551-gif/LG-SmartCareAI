"""우리 가정 그대로의 시험: 정상으로 쓰던 세탁기에 어느 날 고장이 생기면, 몇 번째 세탁에 '주의'·'고장 의심'이 뜨는가.

LARCO 정상기 3대의 실제 세탁 순서를 최종 모니터(누적 기준 + 재수집, 15초 지속, 평소보다 큰 소리, 최근 5회 중 2회 주의 / 3회 고장 의심)에 넣고,
고장 시작 세탁(onset)부터 모든 세탁에 같은 합성 고장(60초 이하, 해당 단계)을 섞는다. 기준 갱신도 실제처럼 돈다
(사건이 안 난 고장 세탁은 '사건 없던 세탁'으로 기준에 들어가 고장이 기준에 스며들 수 있다 → 그 영향도 그대로 반영).
  고장: 합성 4종(베어링·배수펌프·벨트 끼익·급수밸브), SNR 0 / -6 dB
  고장 시작: 기준 수집이 끝난 뒤 판정 세탁 8·16·24번째(기기별로 가능한 것만)
  출력: 고장 시작 후 주의·고장 의심까지 걸린 세탁 수(고장 세탁 1회째 = 1), 관찰 기간 안에 못 띄운 비율
실행: python tools/onset_eval.py [관찰 세탁 수=15]   출력: outputs/results/onset_eval.txt, onset_eval.csv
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
from soundcare.dummy_faults import make, mix
from evaluate import flac_of, span_in, SCN

NORMALS = ["becken_BWM5381IX", "KUNFT_KWM5316", "KUBO-1_KBWM8321"]
ONSETS = [8, 16, 24]            # 기준 수집 뒤 몇 번째 세탁부터 고장
WATCH = int(sys.argv[1]) if len(sys.argv) > 1 else 15
SNRS = [0, -6]


def mixed_wash(c, name, kind, snr, seg, pl, rng):
    """세탁 c에 고장 name을 섞은 (F, S, st, level). 섞을 구간이 없으면 원본."""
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
    ym = mix(y, make(name, len(y), SR, f, rng), snr)
    Fw, Sw = window_feats(ym, t0); Lw = window_level(ym, Sw - t0)
    keep = ~((S >= t0) & (S < t0 + n)); sid = st[np.argmin(np.abs(S - t0))]
    o = np.argsort(np.concatenate([S[keep], Sw]))
    return (np.concatenate([F[keep], Fw])[o], np.concatenate([S[keep], Sw])[o],
            np.concatenate([st[keep], np.full(len(Sw), sid)])[o], np.concatenate([L[keep], Lw])[o])


if __name__ == "__main__":
    lines = []
    log = lambda s="": (print(s, flush=True), lines.append(s))
    am = pd.read_csv(AUDIO_META); am["cycle"] = am.file_name.str.replace(".wav", "", regex=False)
    am["t"] = pd.to_datetime(am.timestamp).dt.tz_localize(None); am = am.set_index("cycle")
    pl = cached_plateaus(); seg = pd.read_csv(CACHE / "segments.csv")
    rows = []
    for m in NORMALS:
        order = sorted([c for c in am[am.machine == m].index if (DENSE_DIR / f"{c}.npz").exists()], key=lambda c: am.loc[c, "t"])
        for name, (kor, kind) in SCN.items():
            for snr in SNRS:
                cache = {}
                for on in ONSETS:
                    start = BASE_WASHES + on - 1                      # 고장 시작 세탁 위치(0부터)
                    if start + WATCH > len(order):
                        continue
                    rng = np.random.default_rng(hash((m, name, snr)) % 2 ** 32)
                    mon = WasherMonitor(safety=True); first = {"주의": None, "고장 의심": None}; hits = 0
                    for i, c in enumerate(order[:start + WATCH]):
                        if i >= start:
                            if c not in cache:
                                cache[c] = mixed_wash(c, name, kind, snr, seg, pl, rng)
                            F, S, st, L = cache[c]
                        else:
                            F, S, st = load_cached(c); L = load_level(c)
                        r = mon.add_wash(c, am.loc[c, "t"], F, S, st, pl[pl.cycle == c].rpm.values, L)
                        if i >= start:
                            hits += bool(r["sound_events"] or r["level_events"])
                            for a in r["alerts"]:
                                for k in first:
                                    if a.startswith(k) and first[k] is None and "탈수" not in a:
                                        first[k] = i - start + 1
                    rows.append(dict(machine=m, 고장=kor, snr=snr, onset=on, 주의=first["주의"], 고장의심=first["고장 의심"], 사건비율=hits / WATCH))
                    print(f"  {m} {kor} {snr:+d}dB 시작 {on}: 주의 {first['주의']} / 고장 의심 {first['고장 의심']} (사건 {hits}/{WATCH})", flush=True)
    D = pd.DataFrame(rows); D.to_csv(RESULTS / "onset_eval.csv", index=False, encoding="utf-8-sig")
    log(f"정상 세탁기에 고장이 생긴 뒤 알림까지 (LARCO 정상기 3대 실제 세탁 순서, 고장 시작 후 {WATCH}회 관찰)")
    log("값: 고장 세탁 몇 번째에 처음 떴나(중앙값), 괄호 = 관찰 기간 안에 뜬 비율")
    for snr in SNRS:
        log(f"\n[SNR {snr:+d} dB]")
        for kor, g in D[D.snr == snr].groupby("고장", sort=False):
            def s(col):
                v = g[col].dropna()
                return f"{np.median(v):.0f}번째 ({len(v)}/{len(g)})" if len(v) else f"- (0/{len(g)})"
            log(f"  {kor}: 주의 {s('주의')}, 고장 의심 {s('고장의심')}, 고장 세탁 중 사건 {g.사건비율.mean() * 100:.0f}%")
    (RESULTS / "onset_eval.txt").write_text("\n".join(lines), encoding="utf-8")
