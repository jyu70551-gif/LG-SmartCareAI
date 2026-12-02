"""②-b 전원 주파수 설정(MAINS_HZ) 검증 — 합성 신호. 실제 60 Hz 녹음은 없으므로 이 시험이 유일한 근거다.

합성: 정해진 rpm의 회전음(기본+배음 1~6차) + 전원 험(2×전원, 전원/2 배수 계열) + 잡음, 60초.
녹음기 시계 오차 +0.3%를 넣는다(모든 주파수 ×1.003). 시계 보정이 맞으면 원래 rpm이 나와야 한다.
경우: 50 Hz 신호를 50 설정 / 60 Hz 신호를 60 설정 / 60 Hz 신호를 50 설정(잘못된 설정).
실행: python tools/test_rpm_mains.py
"""
import sys, importlib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import soundcare.config as cfg

SR, DUR, CLOCK = cfg.SR, 60, 1.003
rng = np.random.default_rng(0)


def synth(rpm, mains):
    t = np.arange(DUR * SR) / SR
    f0 = rpm / 60 * CLOCK
    y = sum(np.sin(2 * np.pi * k * f0 * t + rng.uniform(0, 6)) / k for k in range(1, 7))
    y += 0.3 * np.sin(2 * np.pi * 2 * mains * CLOCK * t)
    y += sum(0.1 * np.sin(2 * np.pi * k * mains / 2 * CLOCK * t) for k in range(1, 9))
    return (y + 0.5 * rng.standard_normal(len(t))).astype(np.float32)


if __name__ == "__main__":
    for sig, setting in [(50, 50), (60, 60), (60, 50)]:
        cfg.MAINS_HZ = setting
        import soundcare.rpm as rpm_mod
        rpm_mod = importlib.reload(rpm_mod)
        res = []
        for true in [400, 800, 1000, 1200, 1400]:
            ps = rpm_mod.plateaus(synth(true, sig))
            est = np.median([p["rpm"] for p in ps]) if ps else np.nan
            res.append(f"{true}→{est:.1f} ({(est / true - 1) * 100:+.2f}%)" if ps else f"{true}→보류")
        print(f"신호 {sig} Hz / 설정 {setting} Hz: " + ", ".join(res))
