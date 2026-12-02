"""lg_audio(LG 정상 작동음, 휴대폰 녹음)를 변형해 만든 더미 고장음 6종 + 대조.

주의
  - 원본 17종은 모두 LG가 안내하는 '정상 작동음'이다. 고장음이 아니다.
  - 고장 더미 = 원본을 '고장처럼' 변형(지속화, 반복 증가, 찌그러짐, 음높이 저하, 나오면 안 되는 단계에 출현).
  - 대조   = 같은 원본을 변형 없이 반복. 휴대폰 녹음이라 대조만 섞어도 '평소와 다른 소리'로 잡힐 수 있으므로,
             (고장 더미 탐지율 - 대조 탐지율)만 '고장다움'을 잡은 몫으로 본다.
  - 실제 고장 녹음이 아니므로 결과는 '이런 변형이 섞이면 잡힌다'까지만 의미한다.
make(code, n, sr, f_rot, rng, control=False) → RMS 1 신호.
"""
import _paths  # noqa: F401  experiments 하위 폴더를 import 경로에 추가
import glob, os
from functools import lru_cache
import numpy as np, librosa
from common import DATA

RAW = {
    # 코드: (한글, 단계, 원본 파일 앞부분, 변형 설명)
    "R1_bearing": ("베어링 마모", "탈수", "06_급탈수_시_간헐적_쇠갈림", "간헐 쇠갈림 → 끊김 없이 지속, -3반음, 회전 주기 울렁임"),
    "R2_object": ("이물질 걸림", "세탁", "03_세탁시_철퍼덕_소리_와_딸그락", "딸그락만 잘라 드럼 1회전마다 반복"),
    "R3_pump": ("배수펌프 막힘", "배수", "06_탈수_배수_동작_중", "47 Hz 덜컥 변조 + 찌그러짐"),
    "R4_damper": ("댐퍼 불량", "탈수", "08_탈수_초반_텅텅", "초반에만 나는 쿵을 정속 탈수 내내 0.3~1초 불규칙 반복"),
    "R5_motor": ("모터·기어 이상", "탈수", "02_모터_기어_동작", "-4반음 + 회전 주파수 측대역(갈림) + 찌그러짐"),
    "R6_valve": ("급수밸브 떨림", "급수", "02_급수시", "12 Hz로 끊기는 떨림 + 100 Hz 버즈"),
}


@lru_cache(None)
def _src(prefix, sr):
    f = [p for p in glob.glob(str(DATA / "lg_audio" / "*.mp3")) if os.path.basename(p).startswith(prefix)][0]
    y, _ = librosa.load(f, sr=sr)
    return y.astype(np.float64)


def _norm(y):
    return y / (np.sqrt(np.mean(y ** 2)) + 1e-12)


def _loop(x, n):
    return np.tile(x, int(np.ceil(n / len(x))))[:n]


def _active(y, sr, q=50):
    """RMS가 중앙값 이상인 프레임만 이어 붙임 (간헐 → 지속)."""
    hop = 256
    r = librosa.feature.rms(y=y, frame_length=1024, hop_length=hop)[0]
    keep = np.repeat(r >= np.percentile(r, q), hop)[: len(y)]
    return y[: len(keep)][keep]


def _events(y, sr, L=0.25):
    on = librosa.onset.onset_detect(y=y, sr=sr, units="samples", backtrack=True)
    n = int(L * sr)
    ev = [y[o:o + n] * np.hanning(2 * n)[n:] for o in on if o + n <= len(y)]
    ev.sort(key=lambda e: -np.abs(e).max())
    return ev[: max(3, len(ev) // 2)]          # 큰 것 절반


def _place(n, times, evs, rng):
    out = np.zeros(n + max(len(e) for e in evs))
    for t in times:
        e = evs[rng.integers(len(evs))]; i = int(t)
        if 0 <= i < n:
            out[i:i + len(e)] += e * rng.uniform(0.6, 1.0)
    return out[:n]


def make(code, n, sr, f_rot, rng, control=False):
    kor, stage, prefix, _ = RAW[code]
    y = _src(prefix, sr)
    if control:
        return _norm(_loop(y, n))
    t = np.arange(n) / sr
    if code == "R1_bearing":
        x = librosa.effects.pitch_shift(_active(y, sr).astype(np.float32), sr=sr, n_steps=-3).astype(np.float64)
        return _norm(_loop(x, n) * (1 + 0.6 * np.sin(2 * np.pi * f_rot * t)))
    if code == "R2_object":
        times = np.arange(0, n / sr, 1 / f_rot) * sr + rng.normal(0, 0.01 * sr, int(np.ceil(n / sr * f_rot)))
        return _norm(_place(n, times, _events(y, sr), rng))
    if code == "R3_pump":
        x = _loop(y, n) * (1 + 0.8 * (np.sin(2 * np.pi * 47 * t) > 0.6))
        return _norm(np.tanh(4 * _norm(x)))
    if code == "R4_damper":
        times = np.cumsum(rng.uniform(0.3, 1.0, int(n / sr / 0.3) + 1)) * sr
        return _norm(_place(n, times, _events(y, sr, 0.35), rng))
    if code == "R5_motor":
        x = librosa.effects.pitch_shift(y.astype(np.float32), sr=sr, n_steps=-4).astype(np.float64)
        x = _loop(x, n) * (1 + 0.7 * np.sin(2 * np.pi * max(f_rot, 1.0) * 2 * t))
        return _norm(np.tanh(3 * _norm(x)))
    if code == "R6_valve":
        x = _loop(y, n) * (0.3 + 0.7 * (np.sin(2 * np.pi * 12 * t) > 0))
        buzz = np.sign(np.sin(2 * np.pi * 100 * t)) * np.abs(_norm(x)).mean()
        return _norm(_norm(x) + 0.7 * buzz * (0.3 + 0.7 * (np.sin(2 * np.pi * 12 * t) > 0)))
    raise KeyError(code)
