"""실제 장치(아두이노 10비트 ADC + 피에조 소자) 모의 시험: LARCO 녹음을 '아두이노로 받은 것처럼' 바꿔서 판정이 유지되나.

LARCO 녹음: 접촉식 픽업(AKG C411) + USB 오디오 장치(M-Track Duo), 16비트, 11,025 Hz. 우리 장치: 피에조 소자 + 아두이노 10비트 ADC.
원리(몸체 진동을 받는 접촉식 센서)는 같고, 다른 점은 (1) ADC 칸 수(16비트 65,536칸 vs 10비트 1,024칸),
(2) 피에조 소자에 거는 회로. 피에조는 전기적으로 작은 커패시터라 입력 저항과 함께 '저역 차단 필터'가 된다(차단 주파수 = 1/(2πRC)).
  피에조 약 20 nF + 1 MΩ → 약 8 Hz (괜찮음) / 100 kΩ 두 개로 2.5 V 중간 전압(합성 50 kΩ) → 약 160 Hz (회전음 5~30 Hz가 깎임)
모의
  원본      : LARCO 16비트 그대로 (기존 캐시)
  10비트    : 기기마다 고정 증폭(첫 세탁의 99.99% 진폭이 최대 입력의 90%가 되게) 후 10비트로 양자화
  10비트+160Hz : 위 + 1차 160 Hz 저역 차단(잘못된 회로)
측정
  ②-c: 정상기 3대 사건·주의·고장 의심, 고장 시나리오 탐지 0 dB(배수펌프·베어링·급수밸브, 기기당 10회)
  ②-b: 세탁 전체에서 찾은 정속 구간 수와 rpm이 원본과 얼마나 다른지 (기기당 12회)
실행: python tools/device_sim.py [작업 프로세스 수=3]   출력: outputs/results/device_sim.txt, 캐시 outputs/cache/dense_dev10, dense_dev10hp
"""
import sys, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd, soundfile as sf
from scipy.signal import butter, sosfilt
from concurrent.futures import ProcessPoolExecutor
from soundcare.config import RESULTS, CACHE, SR, AUDIO_META, AUDIO_DIR, DENSE_DIR
from soundcare.features import window_feats, load_cached
from soundcare.level import window_level
from soundcare import rpm

NORMALS = ["becken_BWM5381IX", "KUNFT_KWM5316", "KUBO-1_KBWM8321"]
VARIANTS = {"10비트": ("dense_dev10", None), "10비트+160Hz": ("dense_dev10hp", 160.0)}
STAGE3 = {"급수": 0, "세탁": 1, "배수": 2, "탈수": 2}


def device(y, gain, hp=None, bits=10):
    x = np.asarray(y, np.float64)
    if hp:
        x = sosfilt(butter(1, hp, "highpass", fs=SR, output="sos"), x)
    full = 2 ** (bits - 1) - 1
    q = np.round(np.clip(x * gain, -1, 1) * full) / full
    return (q / gain).astype(np.float32)


def flac(c):
    return next(AUDIO_DIR.rglob(f"{c}.flac"))


def gain_of(c):
    y, _ = sf.read(flac(c), dtype="float32")
    return 0.9 / (np.percentile(np.abs(y), 99.99) + 1e-9)


def build(args):
    """build_feature_cache와 같은 창·단계로 장치 모의 특징 + 창 음량."""
    c, segs, gain, sub, hp = args
    out = CACHE / sub / f"{c}.npz"
    if out.exists():
        return 0
    motor = np.load(CACHE / "frame_labels" / f"{c}.npz")["motor"]
    y, _ = sf.read(flac(c), dtype="float32"); y = device(y, gain, hp)
    F, S, ST, L = [], [], [], []
    for r in segs.itertuples():
        if r.stage not in STAGE3:
            continue
        for c0 in range(r.start, r.end - 2, 600):
            c1 = min(r.end, c0 + 600); seg = y[c0 * SR:c1 * SR]
            if len(seg) < 3 * SR:
                continue
            f, s = window_feats(seg, c0); lv = window_level(seg, np.array(s) - c0)
            for fi, si, li in zip(f, s, lv):
                if r.stage == "세탁" and motor[si:si + 3].mean() < 0.5:
                    continue
                F.append(fi); S.append(si); ST.append(STAGE3[r.stage]); L.append(li)
    tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp, F=np.array(F, np.float32).reshape(-1, 80), start=np.array(S), stage=np.array(ST, np.int8), level=np.array(L, np.float32))
    tmp.replace(out)
    return len(F)


def rpm_job(args):
    c, gain, hp = args
    y, _ = sf.read(flac(c), dtype="float32")
    if gain is not None:
        y = device(y, gain, hp)
    return c, pd.DataFrame(rpm.wash_plateaus(y))


if __name__ == "__main__":
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    lines = []
    log = lambda s="": (print(s, flush=True), lines.append(s))
    am = pd.read_csv(AUDIO_META); am["cycle"] = am.file_name.str.replace(".wav", "", regex=False)
    am["t"] = pd.to_datetime(am.timestamp).dt.tz_localize(None); am = am.set_index("cycle")
    seg = pd.read_csv(CACHE / "segments.csv").sort_values(["cycle", "start"])
    order = {m: sorted([c for c in am[am.machine == m].index if (DENSE_DIR / f"{c}.npz").exists()], key=lambda c: am.loc[c, "t"]) for m in NORMALS}
    gains = {m: gain_of(order[m][0]) for m in NORMALS}
    log("실제 장치 모의: LARCO 녹음을 아두이노 10비트 ADC(+잘못된 회로 160 Hz 저역 차단)로 받은 것처럼 바꿔 판정")
    log("고정 증폭: " + ", ".join(f"{m[:6]} x{g:.1f}" for m, g in gains.items()))
    for v, (sub, hp) in VARIANTS.items():
        (CACHE / sub).mkdir(exist_ok=True)
        jobs = [(c, seg[seg.cycle == c], gains[m], sub, hp) for m in NORMALS for c in order[m]]
        print(f"[{v}] 특징 캐시 {len(jobs)}회...", flush=True)
        with ProcessPoolExecutor(nproc) as ex:
            list(ex.map(build, jobs))
    # ②-c: 원본·변형마다 모니터 + 고장 시나리오 탐지
    from soundcare.monitor import WasherMonitor
    from soundcare.level import load_level
    from soundcare.reference import cached_plateaus
    from soundcare.events import sustained_events
    from soundcare.dummy_faults import make, mix
    _argv, sys.argv = sys.argv, sys.argv[:1]
    from evaluate import span_in
    sys.argv = _argv
    import soundcare.config as cfg
    pl = cached_plateaus(); SCN = {"S3_pump": ("배수펌프", 2, "drain"), "S1_bearing": ("베어링", 2, "spin"), "S6_valve": ("급수밸브", 0, "fill")}
    rows = []
    for v, (sub, hp) in [("원본(16비트)", ("dense", None))] + list(VARIANTS.items()):
        cfg.DENSE_DIR = CACHE / sub
        for m in NORMALS:
            mon = WasherMonitor(safety=True); used, judged, notes = {}, [], []
            for c in order[m]:
                F, S, st = load_cached(c); used[c] = mon.sound.model
                r = mon.add_wash(c, am.loc[c, "t"], F, S, st, pl[pl.cycle == c].rpm.values, load_level(c), am.loc[c, "program_name"])
                if r["sound_role"] == "judge":
                    judged.append((c, bool(r["sound_events"]), bool(r["level_events"])))
                notes += [a.split(":")[0] for a in r["alerts"] if a.startswith(("주의", "고장 의심")) and "탈수" not in a]
            rng = np.random.default_rng(7); det = {}
            for name, (kor, sid, kind) in SCN.items():
                hits = []
                for c, _, _ in [judged[i] for i in rng.permutation(len(judged))]:
                    if len(hits) >= 10:
                        break
                    F, S, st = load_cached(c)
                    if kind == "spin":
                        p = pl[(pl.cycle == c) & (pl.end - pl.start >= 34)]
                        if not len(p): continue
                        q = p.iloc[0]; sp = span_in(S, st, 2, int(q.start), int(q.end), rng); f = q.rpm / 60
                    elif kind == "drain":
                        g = seg[(seg.cycle == c) & (seg.stage == "배수")]
                        if not len(g): continue
                        q = g.iloc[0]; sp = span_in(S, st, 2, int(q.start), int(q.end), rng); f = 1.0
                    else:
                        sp = span_in(S, st, 0, rng=rng); f = 0.8
                    if sp is None: continue
                    t0, nw = sp; L = nw * 3
                    y, _ = sf.read(flac(c), start=t0 * SR, stop=(t0 + L) * SR, dtype="float32")
                    if len(y) < L * SR: continue
                    ym = mix(y, make(name, len(y), SR, f, rng), 0)
                    if sub != "dense":
                        ym = device(ym, gains[m], hp)
                    Fw, Sw = window_feats(ym, t0)
                    keep = ~((S >= t0) & (S < t0 + L)); sidx = st[np.argmin(np.abs(S - t0))]
                    Fm, Sm, stm = np.concatenate([F[keep], Fw]), np.concatenate([S[keep], Sw]), np.concatenate([st[keep], np.full(len(Sw), sidx)])
                    ev = sustained_events(used[c].score(Fm, stm), Sm, stm)
                    hits.append(any(a < t0 + L and b > t0 for a, b, _ in ev))
                det[kor] = np.mean(hits) * 100 if hits else np.nan
            rows.append(dict(variant=v, machine=m, 사건=np.mean([e for _, e, _ in judged]) * 100, 큰소리=np.mean([l for _, _, l in judged]) * 100,
                             주의=notes.count("주의"), 고장의심=notes.count("고장 의심"), **det))
            print(f"  [{v}] {m}: " + ", ".join(f"{k} {x:.0f}" if isinstance(x, float) else f"{k} {x}" for k, x in rows[-1].items() if k not in ("variant", "machine")), flush=True)
    D = pd.DataFrame(rows); D.to_csv(RESULTS / "device_sim.csv", index=False, encoding="utf-8-sig")
    log("\n[②-c 정상기 3대] 사건·큰 소리 % 평균, 주의·고장 의심 합계, 고장 시나리오 탐지 % (0 dB, 기기당 10회)")
    log(D.groupby("variant", sort=False)[["사건", "큰소리", "배수펌프", "베어링", "급수밸브"]].mean().join(D.groupby("variant", sort=False)[["주의", "고장의심"]].sum()).round(1).to_string())
    # ②-b: 정속 구간 rpm
    picks = [c for m in NORMALS + ["becken-flt_BWM5381IX"] for c in sorted([c for c in am[am.machine == m].index if (DENSE_DIR / f"{c}.npz").exists()],
                                                                       key=lambda c: am.loc[c, "t"])[5:17]]
    gflt = gain_of(picks[-12])
    gmap = {c: gains.get(am.loc[c, "machine"], gflt) for c in picks}
    log("\n[②-b 탈수 rpm] 원본과 같은 세탁에서 찾은 정속 구간 수, 짝 rpm 차이 (정상기 3대 + 고장기, 세탁 12회씩)")
    base = {}
    with ProcessPoolExecutor(nproc) as ex:
        for c, P in ex.map(rpm_job, [(c, None, None) for c in picks]):
            base[c] = P
    for v, (sub, hp) in VARIANTS.items():
        with ProcessPoolExecutor(nproc) as ex:
            res = dict(ex.map(rpm_job, [(c, gmap[c], hp) for c in picks]))
        nb, nv, diffs = 0, 0, []
        for c in picks:
            b, x = base[c], res[c]; nb += len(b); nv += len(x)
            for r in b.itertuples():
                if len(x):
                    ov = (np.minimum(x.end, r.end) - np.maximum(x.start, r.start)) / (r.end - r.start)
                    if ov.max() >= 0.5:
                        diffs.append(abs(x.rpm.values[ov.argmax()] / r.rpm - 1) * 100)
        d = np.array(diffs)
        log(f"  {v}: 정속 구간 {nv}개 (원본 {nb}개, 짝 {len(d)}개), rpm 차이 중앙값 {np.median(d) if len(d) else np.nan:.4f}%, "
            f"0.1% 넘는 짝 {int((d > 0.1).sum()) if len(d) else 0}개 (탈수 느림 기준 0.5%)")
    (RESULTS / "device_sim.txt").write_text("\n".join(lines), encoding="utf-8")
