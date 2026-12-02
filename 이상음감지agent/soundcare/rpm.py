"""②-b 탈수 회전 속도: 회전음 기본주파수 → rpm → 기준 rpm 단계와 비교.

- track(): 8초 창·2초 간격 FFT로 (f0, 전원 험 주파수, 선명도). 험 계열(MAINS_HZ/2 배수) 제거.
- wash_plateaus(): 세탁 1회 오디오 → 탈수 후보 구간(spin_regions) → 정속 구간 → rpm (전원 험 2×MAINS_HZ의 세탁 중앙값으로 녹음기 시계 보정).
  low=True면 525 Hz로 낮춘 저역 계산(기기 탑재용, tools/test_rpm_lowband.py).
- plateaus(): 오디오 조각 하나의 정속 구간 (험은 구간별 값).
- RpmBaseline: 자기 기준선(처음 정속 구간 있는 RPM_BASE_WASHES회) 또는 모델 기준 rpm(model_centers)과 비교.
  기준에 없던 rpm 단계는 서로 다른 세탁 RPM_LEARN_N회 관찰 후 추가. 배음 착시(2배, 1600 rpm 초과) 제거.
  한계: 처음부터 느린 기기는 자기 기준선으로 못 잡는다 → 모델 기준 rpm이 있으면 그것을 쓴다 (experiments/step20).
"""
import numpy as np
from .config import (SR, MAINS_HZ, RPM_BASE_WASHES, RPM_CLUSTER_TOL, RPM_LEARN_N, RPM_MAX, RPM_SLOW,
                     PLATEAU_MIN_SHARP, PLATEAU_MIN_DUR)

WIN, HOP = 8, 2
F0 = np.arange(5.0, 30.0, 0.005)
HUM = 2.0 * MAINS_HZ                    # 시계 보정에 쓰는 전원 험 (50 Hz 전원 → 100 Hz, 60 Hz → 120 Hz)
HUM_STEP = MAINS_HZ / 2.0                # 걸러낼 험 계열 간격 (25 Hz / 30 Hz)
HUM_RPM = HUM_STEP * 60                  # 험과 겹쳐 측정 불가인 rpm (1500 / 1800)
LOW_DECIM = 21                           # 저역 계산(기기 탑재용): 11025 Hz → 525 Hz로 낮춰 2^14점 FFT (tools/test_rpm_lowband.py)


def _grid(sr, nfft):
    freq = np.fft.rfftfreq(nfft, 1 / sr)
    return dict(sr=sr, nfft=nfft, FREQ=freq, DF=freq[1],
                HUM_MASK=(freq > 20) & (np.abs(freq - HUM_STEP * np.round(freq / HUM_STEP)) < 0.4),
                BAND=(freq > 3) & (freq < 200))


FULL = _grid(SR, 2 ** 18)                # 원래 계산: 8초 창, 해상도 0.042 Hz, FFT 메모리 약 2 MB
LOW = _grid(SR / LOW_DECIM, 2 ** 14)     # 저역 계산: 해상도 0.032 Hz, FFT 메모리 약 64 KB
NFFT, FREQ, DF, HUM_MASK, BAND = FULL["nfft"], FULL["FREQ"], FULL["DF"], FULL["HUM_MASK"], FULL["BAND"]


def lowband(x):
    """기기에서 하는 것과 같은 저역 변환: 안티앨리어싱 필터 + 1/21 솎아내기 (200 Hz 아래만 남김)."""
    from scipy.signal import resample_poly
    return resample_poly(np.asarray(x, np.float64), 1, LOW_DECIM)


def _peak(L, p):
    a, b, g = L[p - 1], L[p], L[p + 1]
    den = a - 2 * b + g
    return p + (0.5 * (a - g) / den if den != 0 else 0.0)


def track(x, g=FULL):
    """g = FULL(원래 표본율) 또는 LOW(lowband(x)를 넣을 때)."""
    FREQ, DF, HUM_MASK, BAND = g["FREQ"], g["DF"], g["HUM_MASK"], g["BAND"]
    n, h = int(round(WIN * g["sr"])), int(round(HOP * g["sr"]))
    out, win = [], np.hanning(n)
    for i in range(0, len(x) - n + 1, h):
        P = np.abs(np.fft.rfft(x[i:i + n] * win, g["nfft"])) ** 2
        L = np.log(P + 1e-12)
        hb = (FREQ > HUM - 1) & (FREQ < HUM + 1)
        hp = np.flatnonzero(hb)[0] + int(np.argmax(L[hb]))
        near = (FREQ > HUM - 10) & (FREQ < HUM + 10)
        hum = _peak(L, hp) * DF if L[hp] - np.median(L[near]) > HUM_PROM else np.nan   # 주변보다 10 dB 이상 뚜렷해야 험
        L = L.copy(); L[HUM_MASK] = np.median(L[BAND]); P = np.exp(L)
        sc = np.zeros(len(F0))
        for k in range(1, 5):
            idx = np.round(k * F0 / DF).astype(int)
            sc += np.max(np.stack([L[np.clip(idx + d, 0, len(L) - 1)] for d in range(-2, 3)]), 0)
        j = int(np.argmax(sc)); sharp = sc[j] - np.median(sc)
        ests, wts = [], []
        for k in range(1, 7):
            lo, hi = int(k * F0[j] * 0.994 / DF), int(k * F0[j] * 1.006 / DF) + 1
            if hi + 1 >= len(L):
                break
            p = lo + int(np.argmax(L[lo:hi]))
            ests.append(_peak(L, p) * DF / k); wts.append(P[p])
        o = np.argsort(ests); cw = np.cumsum(np.array(wts)[o])
        out.append((float(np.array(ests)[o][np.searchsorted(cw, cw[-1] / 2)]), hum, sharp))
    return np.array(out).reshape(-1, 3)


def _raw_plateaus(tr, t0):
    """f0가 ±0.3% 안에서 10프레임(20초) 이상 유지되는 구간 (거르기 전)."""
    res, i = [], 0
    while i < len(tr):
        j = i
        while j + 1 < len(tr) and abs(tr[j + 1, 0] - np.median(tr[i:j + 2, 0])) / tr[i, 0] < 0.003:
            j += 1
        if j - i + 1 >= 10:
            seg = tr[i:j + 1]
            res.append(dict(start=t0 + i * HOP, end=t0 + j * HOP + WIN, f0=float(np.median(seg[:, 0])),
                            hum=_nanmed(seg[:, 1]), sharp=float(np.median(seg[:, 2]))))
        i = j + 1
    return res


HUM_PROM = np.log(10.0)                  # 험 봉우리가 주변(±10 Hz) 중앙값보다 10 dB(파워) 이상 높아야 험으로 인정


def _nanmed(v):
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    return float(np.median(v)) if len(v) else np.nan


def hum_or_nominal(hum):
    """녹음에 전원 험이 없거나 엉뚱한 값이면(공칭값에서 0.5% 넘게 벗어남) 시계 보정 없이 공칭값을 쓴다.
    LARCO 녹음기는 험이 녹음돼 시계를 맞출 수 있었지만, 아두이노·피에조처럼 험이 안 들어오는 장치도 있다.
    그때는 장치 시계 오차가 그대로 남지만, 같은 장치의 자기 기준선과 비교하므로 일정한 오차는 상쇄된다."""
    return hum if (not np.isnan(hum) and abs(hum / HUM - 1) <= 0.005) else HUM


def _keep(res, hum):
    """험 기준으로 rpm 계산 + 믿을 만한 구간만 (선명도, 길이, 험 계열 착시 제외)."""
    hum = hum_or_nominal(hum)
    out = []
    for p in res:
        rpm = p["f0"] * 60 * HUM / hum
        if p["sharp"] >= PLATEAU_MIN_SHARP and p["end"] - p["start"] >= PLATEAU_MIN_DUR and abs(rpm / HUM_RPM - 1) > 0.01:
            out.append(dict(start=p["start"], end=p["end"], rpm=rpm, sharp=p["sharp"]))
    return out


def plateaus(x, t0=0, low=False):
    """오디오 조각 → [dict(start, end, rpm, sharp)]. 험은 조각 안 정속 구간별 값. low=True: 저역 계산(기기 탑재용)."""
    tr = track(lowband(x), LOW) if low else track(x)
    return [q for p in _raw_plateaus(tr, t0) for q in _keep([p], p["hum"])]


def spin_regions(y):
    """소리만으로 탈수 후보 구간 [(시작초, 끝초)]: 1초마다 300 Hz 아래 대역 에너지가 상위인 30초 이상 구간
    (experiments/3_spin_rpm/step10 spin_candidates와 같은 규칙. 기기에서는 MFCC용 1024점 FFT를 그대로 쓰면 된다)."""
    from scipy.ndimage import median_filter
    edges = np.r_[0, np.geomspace(40, SR / 2, 24)]; bc = np.sqrt(edges[:-1] * edges[1:] + 1)
    nfft, hop = 1024, 512
    bidx = np.digitize(np.fft.rfftfreq(nfft, 1 / SR), edges[1:-1]); win = np.hanning(nfft)
    n = len(y) // SR
    if n < 30:
        return []
    x = np.asarray(y[:n * SR]).reshape(n, SR); idx = np.arange(0, SR - nfft + 1, hop)
    A = []
    for k in range(0, n, 60):                                  # 60초씩 (메모리)
        P = (np.abs(np.fft.rfft(x[k:k + 60].astype(np.float64)[:, idx[:, None] + np.arange(nfft)] * win, axis=-1)) ** 2).mean(1)
        A.append(10 * np.log10(np.stack([P[:, bidx == b].mean(1) for b in range(len(edges) - 1)], 1) + 1e-12))
    A = np.concatenate(A)
    lf = median_filter(A[:, bc < 300].mean(1), 9)
    lo, hi = np.median(lf), np.percentile(lf, 99.5)
    m = lf > lo + 0.5 * (hi - lo)
    on = np.flatnonzero(m)
    for a, b in zip(on[:-1], on[1:]):                          # 20초 이하 틈 메우기
        if 1 < b - a <= 21:
            m[a:b] = True
    d = np.flatnonzero(np.diff(np.r_[0, m.astype(int), 0]))
    return [(int(s), int(e)) for s, e in zip(d[::2], d[1::2]) if e - s >= 30]


def wash_plateaus(y, low=False):
    """세탁 1회 전체 오디오 → 정속 구간 목록. 탈수 후보 구간마다 추적하고, 험은 세탁 전체 중앙값으로 보정한다
    (최종 평가에 쓴 캐시 outputs/cache/step15·18_plateaus와 같은 방식). low=True: 저역 계산."""
    n = len(y) // SR; raw = []
    for s, e in spin_regions(y):
        s0, e0 = max(0, s - 10), min(n, e + 10)
        x = np.asarray(y[s0 * SR:e0 * SR], np.float64)
        raw += _raw_plateaus(track(lowband(x), LOW) if low else track(x), s0)
    return _keep(raw, _nanmed([p["hum"] for p in raw])) if raw else []


def clean_rpms(r):
    r = np.asarray(r, float); r = r[(r <= RPM_MAX) & (np.abs(r / HUM_RPM - 1) > 0.01)]   # 험 계열과 겹치는 rpm = 착시
    dbl = (np.abs(r[:, None] / 2 / r[None] - 1) < 0.01).any(1) if len(r) else np.zeros(0, bool)
    return r[~dbl]


def centers_from(rpm, tol=RPM_CLUSTER_TOL, min_n=3):
    if not len(rpm):
        return np.array([])
    v = np.sort(rpm); groups, cur = [], [v[0]]
    for x in v[1:]:
        if x / cur[-1] - 1 < tol:
            cur.append(x)
        else:
            groups.append(cur); cur = [x]
    groups.append(cur)
    return np.array([np.median(g) for g in groups if len(g) >= min_n])


class RpmBaseline:
    def __init__(self, model_centers=None):
        self.C = np.array(model_centers, float) if model_centers is not None else None
        self.learn = model_centers is None       # 모델 기준 rpm은 고정 (학습하면 느린 단계를 기준으로 흡수함)
        self.base, self.pend = [], []           # 기준 수집용 rpm, 학습 대기 [(rpm, 세탁)]
        self.n_base = 0

    def step(self, wid, rpms):
        """세탁 1회의 정속 구간 rpm 목록 → dict(role, score, slow)."""
        r = clean_rpms(rpms)
        if self.C is None:
            if not len(r):
                return dict(role="hold")
            self.base += list(r); self.n_base += 1
            if self.n_base >= RPM_BASE_WASHES:
                self.C = centers_from(np.array(self.base))
            return dict(role="base")
        if not len(r) or not len(self.C):
            return dict(role="hold")
        near = np.abs(r[:, None] / self.C[None] - 1)
        ok = (near.min(1) < 0.03) & ~(np.abs(r[:, None] / 2 / self.C[None] - 1) < 0.01).any(1)
        if self.learn:
            self.pend += [(x, wid) for x in r[near.min(1) >= 0.03]]
            self._learn()
        if not ok.any():
            return dict(role="hold")
        score = float(np.median(r[ok] / self.C[near[ok].argmin(1)]))
        return dict(role="judge", score=score, slow=score < RPM_SLOW)

    def _learn(self):
        if not self.pend:
            return
        v = np.array([x for x, _ in self.pend]); w = np.array([c for _, c in self.pend])
        for c0 in centers_from(v, min_n=1):
            m = np.abs(v / c0 - 1) < RPM_CLUSTER_TOL
            if len(set(w[m])) >= RPM_LEARN_N and np.abs(c0 / self.C - 1).min() >= 0.03:
                self.C = np.sort(np.r_[self.C, np.median(v[m])])
                self.pend = [p for p, mm in zip(self.pend, m) if not mm]
                return self._learn()
