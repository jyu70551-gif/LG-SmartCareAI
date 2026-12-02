"""짧은 충격음 시험 2차: (A) 충격음을 실제처럼 오래 섞기, (B) 높은 주파수(2 kHz 이상) 충격 특징.

1차(tools/impact_test.py) 결과: 정상 세탁 자체에 빨래 떨어지는 소리 같은 충격음이 많아(세탁 단계 '튄 정도' 상위 1% = 181),
섞은 딸그락(151)이 묻혔고, 60초만 섞어 세탁 단계 창(약 1,500개) 중 비율도 거의 안 변했다.
A. 섞는 시간: 드럼 이물질·단추지퍼는 세탁 단계 전체, 댐퍼는 탈수 단계 시작 60초 (실제로 소리가 나는 시간)
B. 특징: 3초 창마다 프레임(1024점, 간격 256) 대역 에너지(dB)의 이웃 프레임 상승 최댓값
     전체 대역 = 지금 쓰는 'c0 최대 상승'과 같은 성격 / 고역 = 2 kHz 이상 대역만 (금속성 딸깍은 고역, 빨래 쿵은 저역이라는 가정)
감지(1차와 같음): 단계마다 기준 세탁 창의 99% 지점을 '튐' 기준 → 이번 세탁 그 단계의 튄 창 비율이 기준 세탁 최댓값 + 2%p 넘고 3개 이상이면 사건
     → 기준 = 처음 7회 + 사건 없던 최근 7회, 최근 5회 중 2회 주의 / 3회 고장 의심
소리: LG 공식 정상음 조각으로 만든 고장 시나리오 데이터. 드럼 이물질(매 세탁, 드럼 1회전마다), 댐퍼(매 세탁), 단추·지퍼(세탁의 40%, 무작위 시각)
실행: python tools/impact_test2.py [작업 프로세스 수=3]   출력: outputs/results/impact_test2.txt, 캐시 outputs/cache/impact/
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd, soundfile as sf, librosa
from concurrent.futures import ProcessPoolExecutor
from soundcare.config import RESULTS, CACHE, SR, AUDIO_META, DENSE_DIR, AUDIO_DIR, BASE_WASHES, RECENT_WASHES
from soundcare.features import load_cached
from soundcare.dummy_faults import mix
from soundcare import dummy_faults_lg as lg

NORMALS = ["becken_BWM5381IX", "KUNFT_KWM5316", "KUBO-1_KBWM8321"]
ON, WATCH, SNRS = 8, 10, [0, -6]
NFFT, HOP, FPW, HF = 1024, 256, 129, 2000
IMP = CACHE / "impact"
FEATS = {"전체 대역": 0, "고역(2 kHz 이상)": 1}


def band_db(y):
    """프레임별 전체·고역 에너지 dB (10분씩 나눠 계산)."""
    hi = np.fft.rfftfreq(NFFT, 1 / SR) >= HF
    full, high = [], []
    step = SR * 600
    for a in range(0, len(y), step):
        x = y[a:a + step + NFFT]
        if len(x) < NFFT:
            break
        P = np.abs(librosa.stft(x, n_fft=NFFT, hop_length=HOP, center=False)) ** 2
        n = min(P.shape[1], step // HOP) if a + step < len(y) else P.shape[1]
        full.append(10 * np.log10(P[:, :n].sum(0) + 1e-12)); high.append(10 * np.log10(P[hi, :n].sum(0) + 1e-12))
    return np.concatenate(full), np.concatenate(high)


def window_rise(full, high, S):
    out = np.zeros((len(S), 2), np.float32)
    for i, s in enumerate(S):
        f0 = int(s * SR / HOP); seg = slice(f0, f0 + FPW)
        if f0 + FPW <= len(full):
            out[i] = np.diff(full[seg]).max(), np.diff(high[seg]).max()
    return out


def runs_of(S, st, sid):
    o = np.argsort(S); S, st = S[o], st[o]; out, i = [], 0
    while i < len(S):
        j = i
        while j + 1 < len(S) and S[j + 1] - S[j] == 3 and st[j + 1] == st[i]:
            j += 1
        if st[i] == sid:
            out.append((int(S[i]), int(S[j]) + 3))
        i = j + 1
    return out


def obj_events():
    return lg._events(lg._src(lg.RAW["R2_object"][2], SR), SR)


def comp(kind, n, rng):
    if kind == "object":                                       # 드럼 1회전(약 0.8 Hz)마다 딸그락
        times = np.arange(0, n / SR, 1 / 0.8) * SR + rng.normal(0, 0.01 * SR, int(np.ceil(n / SR * 0.8)))
        return lg._norm(lg._place(n, times, obj_events(), rng))
    if kind == "buttons":                                      # 무작위 시각 딸그락
        return lg._norm(lg._place(n, np.sort(rng.uniform(0, n, int(n / SR * 1.5))), obj_events(), rng))
    return lg.make("R4_damper", n, SR, 1.0, rng)


def wash_feats(args):
    """세탁 하나의 창별 [전체 대역 상승, 고역 상승]. inject = (kind, stage, snr, seed) 또는 None(캐시)."""
    c, inject = args
    F, S, st = load_cached(c)
    path = IMP / f"{c}.npy"
    if inject is None and path.exists():
        return c, np.load(path)
    y, _ = sf.read(next(AUDIO_DIR.rglob(f"{c}.flac")), dtype="float32")
    if inject:
        kind, sid, snr, seed = inject; rng = np.random.default_rng(seed); y = y.copy()
        spans = runs_of(S, st, sid)
        if kind == "damper":
            spans = [(a, min(b, a + 60)) for a, b in spans[:1]]
        for a, b in spans:
            seg = y[a * SR:b * SR]
            if len(seg) > SR:
                y[a * SR:b * SR] = mix(seg, comp(kind, len(seg), rng), snr)
    full, high = band_db(y)
    X = window_rise(full, high, S)
    if inject is None:
        np.save(path, X)
    return c, X


class Detector:
    def __init__(self, col):
        self.col, self.anchor, self.clean, self.hist = col, [], [], []

    def _fit(self):
        base = self.anchor + self.clean[-RECENT_WASHES:]
        self.thr = {s: np.percentile(np.concatenate([X[st == s, self.col] for X, st in base if (st == s).any()]), 99) for s in range(3)}
        self.rmax = {s: max(self._rate(X, st, s)[0] for X, st in base) for s in range(3)}

    def _rate(self, X, st, s):
        k = st == s
        if not k.any():
            return 0.0, 0
        hit = int((X[k, self.col] > self.thr[s]).sum())
        return hit / k.sum(), hit

    def step(self, X, st):
        if len(self.anchor) < BASE_WASHES:
            self.anchor.append((X, st))
            if len(self.anchor) == BASE_WASHES:
                self._fit()
            return None
        ev = any(hit >= 3 and r > self.rmax[s] + 0.02 for s in range(3) for r, hit in [self._rate(X, st, s)])
        if not ev:
            self.clean.append((X, st)); self._fit()
        self.hist.append(ev)
        k = sum(self.hist[-5:])
        return dict(event=ev, note="고장 의심" if (ev and k >= 3) else "주의" if (ev and k == 2) else None)


def run_seq(order, X, st_of, col, start=None, inj=None):
    det = Detector(col); ev, notes, first = [], [], None
    for i, c in enumerate(order[:(start + WATCH) if start is not None else len(order)]):
        x = inj.get(c, X[c]) if (inj is not None and i >= start) else X[c]
        r = det.step(x, st_of[c])
        if r and (start is None or i >= start):
            ev.append(r["event"])
            if r["note"]:
                notes.append(r["note"])
                if r["note"] == "고장 의심" and first is None and start is not None:
                    first = i - start + 1
    return ev, notes, first


if __name__ == "__main__":
    IMP.mkdir(exist_ok=True)
    lines = []
    log = lambda s="": (print(s, flush=True), lines.append(s))
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    am = pd.read_csv(AUDIO_META); am["cycle"] = am.file_name.str.replace(".wav", "", regex=False)
    am["t"] = pd.to_datetime(am.timestamp).dt.tz_localize(None); am = am.set_index("cycle")
    order = {m: sorted([c for c in am[am.machine == m].index if (DENSE_DIR / f"{c}.npz").exists()], key=lambda c: am.loc[c, "t"]) for m in NORMALS}
    allc = [c for m in NORMALS for c in order[m]]
    print(f"정상 세탁 특징 계산 {len(allc)}회...", flush=True)
    with ProcessPoolExecutor(nproc) as ex:
        X = dict(ex.map(wash_feats, [(c, None) for c in allc]))
    st_of = {c: load_cached(c)[2] for c in allc}
    SC = {"드럼 이물질 (고장, 세탁 단계 전체, 매 세탁)": ("object", 1, 1.0), "댐퍼 불량 (고장, 탈수 시작 60초, 매 세탁)": ("damper", 2, 1.0),
          "단추·지퍼 (고장 아님, 세탁 단계 전체, 세탁의 40%)": ("buttons", 1, 0.4)}
    jobs, meta = [], []
    for m in NORMALS:
        start = BASE_WASHES + ON - 1
        for name, (kind, sid, rate) in SC.items():
            for snr in SNRS:
                rng = np.random.default_rng(abs(hash((m, kind, snr))) % 2 ** 32)
                use = rng.random(WATCH) < rate if rate < 1 else np.ones(WATCH, bool)
                for k, c in enumerate(order[m][start:start + WATCH]):
                    if use[k]:
                        jobs.append((c, (kind, sid, snr, int(rng.integers(1 << 30))))); meta.append((m, name, snr, c))
    print(f"충격음 섞은 세탁 특징 계산 {len(jobs)}회...", flush=True)
    INJ = {}
    with ProcessPoolExecutor(nproc) as ex:
        for (m, name, snr, c), (_, x) in zip(meta, ex.map(wash_feats, jobs)):
            INJ.setdefault((m, name, snr), {})[c] = x
    rows = []
    for fname, col in FEATS.items():
        for m in NORMALS:
            ev, notes, _ = run_seq(order[m], X, st_of, col)
            rows.append(dict(특징=fname, machine=m, 소리="정상 (아무것도 안 섞음)", snr=None, 사건=np.mean(ev) * 100, 주의=notes.count("주의"), 고장의심=notes.count("고장 의심"), 첫=None))
            start = BASE_WASHES + ON - 1
            for name in SC:
                for snr in SNRS:
                    ev, notes, first = run_seq(order[m], X, st_of, col, start, INJ.get((m, name, snr), {}))
                    rows.append(dict(특징=fname, machine=m, 소리=name, snr=snr, 사건=np.mean(ev) * 100, 주의=notes.count("주의"), 고장의심=notes.count("고장 의심"), 첫=first))
    D = pd.DataFrame(rows); D.to_csv(RESULTS / "impact_test2.csv", index=False, encoding="utf-8-sig")
    log("짧은 충격음 시험 2차 (LARCO 정상기 3대, LG 공식 정상음 조각으로 만든 고장 시나리오 데이터)")
    log("값: 사건 비율, 고장 의심이 뜬 기기 수/3, 첫 고장 의심 시점 중앙값 (고장·고장 아님은 시작 후 10회)")
    for fname in FEATS:
        log(f"\n[특징: {fname}]")
        for (name, snr), g in D[D.특징 == fname].groupby(["소리", "snr"], dropna=False, sort=False):
            fa = g.첫.dropna()
            log(f"  {name}{'' if pd.isna(snr) else f' {int(snr):+d} dB'}: 사건 {g.사건.mean():.0f}%, 주의 {g.주의.sum()}, 고장 의심 뜬 기기 {int((g.고장의심 > 0).sum())}/3"
                + (f" (첫 {np.median(fa):.0f}번째)" if len(fa) else ""))
    log("\n판단: 고장 2종은 고장 의심이 떠야 하고, 정상·단추·지퍼에서는 없어야 '충격음을 살려도 방향과 맞다'.")
    (RESULTS / "impact_test2.txt").write_text("\n".join(lines), encoding="utf-8")
