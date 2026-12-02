"""더미 고장음 시나리오 6종 — 정상 녹음 위에 더하는 '고장 성분' 합성기.

주의: 실제 고장 녹음이 아니다. 각 고장의 물리적 특징(회전 주기 연동, 충격, 공진 등)을 단순화해 만든 것이다.
이 데이터로 검증한 탐지율은 '이런 성분이 섞이면 잡힌다'까지만 말해 준다. 실제 고장에서 같은 소리가 난다는 보장은 없다.

공통: make(name, n, sr, f_rot, rng) → 길이 n, RMS 1로 맞춘 신호. f_rot = 드럼 회전 주파수(Hz).
"""
import _paths  # noqa: F401  experiments 하위 폴더를 import 경로에 추가
import numpy as np
from scipy.signal import butter, sosfilt

SCENARIOS = {
    # 이름: (한글 이름, 넣을 단계, 설명)
    "S1_bearing": ("베어링 마모", "배수", "회전 주기로 울렁이는 저음 굉음 + 결함 주파수(회전×3.6) 금속 충격(공진 2.8 kHz)"),
    "S2_object": ("이물질 걸림(동전·와이어)", "세탁", "드럼 1회전마다 금속성 딸깍(2.1/3.4/4.6 kHz 감쇠 공진)"),
    "S3_pump": ("배수펌프 이물·막힘", "배수", "임펠러가 이물질을 치는 덜컥거림(약 47 Hz 반복) + 간헐 공기 흡입 소음(1–4 kHz)"),
    "S4_damper": ("서스펜션·댐퍼 불량", "배수", "세탁조가 외함을 치는 둔탁한 쿵, 0.3–1초 불규칙 간격(50–80 Hz 감쇠 + 짧은 충격)"),
    "S5_belt": ("벨트 슬립·모터 끼익", "배수", "1.5→3 kHz로 올라가는 끼익음(배음 포함), 0.4–1.2초씩 간헐적"),
    "S6_valve": ("급수밸브 떨림", "급수", "100 Hz 계열 떨림(홀수 배음 많은 버즈) + 수격 쿵"),
}


def _bp(x, lo, hi, sr, order=4):
    return sosfilt(butter(order, [lo, hi], btype="band", fs=sr, output="sos"), x)


def _ring(sr, freqs, tau, dur=0.03, rng=None):
    t = np.arange(int(dur * sr)) / sr
    ph = rng.uniform(0, 2 * np.pi, len(freqs)) if rng is not None else np.zeros(len(freqs))
    return sum(np.sin(2 * np.pi * f * t + p) for f, p in zip(freqs, ph)) * np.exp(-t / tau)


def _place(n, times, kernel, amps):
    y = np.zeros(n + len(kernel))
    for t, a in zip(times, amps):
        i = int(t)
        if 0 <= i < n:
            y[i:i + len(kernel)] += a * kernel
    return y[:n]


def _norm(y):
    return y / (np.sqrt(np.mean(y ** 2)) + 1e-12)


def make(name, n, sr, f_rot, rng):
    t = np.arange(n) / sr
    if name == "S1_bearing":
        rumble = _bp(rng.standard_normal(n), 100, 400, sr) * (1 + 0.6 * np.sin(2 * np.pi * f_rot * t))
        bpfo = 3.6 * f_rot
        times = np.arange(0, n / sr, 1 / bpfo) * sr + rng.normal(0, 0.002 * sr, int(np.ceil(n / sr * bpfo)))
        hits = _place(n, times, _ring(sr, [2800], 0.002, 0.015), rng.uniform(0.5, 1.0, len(times)))
        return _norm(_norm(rumble) + 0.8 * _norm(hits))
    if name == "S2_object":
        times = np.arange(0, n / sr, 1 / f_rot) * sr + rng.normal(0, 0.01 * sr, int(np.ceil(n / sr * f_rot)))
        k = _ring(sr, [2100, 3400, 4600], 0.004, 0.04, rng)
        return _norm(_place(n, times, k, rng.uniform(0.4, 1.0, len(times))))
    if name == "S3_pump":
        rate = 47.0
        times = np.arange(0, n / sr, 1 / rate) * sr
        rattle = _place(n, times, _ring(sr, [700, 1500], 0.003, 0.012, rng), rng.uniform(0, 1, len(times)) ** 2)
        burst = np.zeros(n)
        for s in rng.uniform(0, n / sr, max(1, int(n / sr / 3))):
            i, L = int(s * sr), int(rng.uniform(0.15, 0.4) * sr)
            burst[i:i + L] += np.hanning(len(burst[i:i + L]))
        air = _bp(rng.standard_normal(n), 1000, 4000, sr) * burst
        return _norm(_norm(rattle) + 0.7 * _norm(air))
    if name == "S4_damper":
        # 세탁조가 외함을 치는 간헐적 쿵: 0.3~1.0초 간격 불규칙 (탈수 회전이 빨라 매 회전 치지는 않음)
        times = np.cumsum(rng.uniform(0.3, 1.0, int(n / sr / 0.3) + 1)) * sr
        k = _ring(sr, [55, 78], 0.05, 0.25, rng)
        k[: int(0.004 * sr)] += rng.standard_normal(int(0.004 * sr)) * 0.7
        return _norm(_place(n, times, k, rng.uniform(0.6, 1.0, len(times))))
    if name == "S5_belt":
        y = np.zeros(n)
        s = rng.uniform(0, 1.0)
        while s < n / sr:
            L = rng.uniform(0.4, 1.2); i0, i1 = int(s * sr), min(n, int((s + L) * sr))
            tt = np.arange(i1 - i0) / sr
            f = 1500 + 1500 * tt / L
            ph = 2 * np.pi * np.cumsum(f) / sr
            seg = (np.sin(ph) + 0.4 * np.sin(2 * ph) * (2 * f < sr / 2)) * np.hanning(i1 - i0)
            y[i0:i1] += seg * (1 + 0.3 * np.sin(2 * np.pi * 18 * tt))
            s += L + rng.uniform(1.0, 3.0)
        return _norm(y)
    if name == "S6_valve":
        f0 = 100 * (1 + rng.normal(0, 0.003))
        buzz = np.sign(np.sin(2 * np.pi * f0 * t)) * (1 + 0.2 * np.sin(2 * np.pi * 3 * t))
        buzz = _bp(buzz, 90, 3000, sr)
        k = _ring(sr, [35, 60], 0.08, 0.3, rng)
        hammer = _place(n, rng.uniform(0, n, max(1, int(n / sr / 8))), k, np.ones(max(1, int(n / sr / 8))))
        return _norm(_norm(buzz) + 0.6 * _norm(hammer))
    raise KeyError(name)


def mix(y, comp, snr_db):
    """정상 녹음 y에 고장 성분을 SNR(성분/녹음 RMS)로 더한다."""
    g = np.sqrt(np.mean(y ** 2)) * 10 ** (snr_db / 20)
    return (y + g * comp).astype(np.float32)
