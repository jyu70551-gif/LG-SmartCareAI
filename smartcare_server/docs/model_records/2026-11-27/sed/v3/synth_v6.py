"""Synthesis v6 = v5 with parameter ranges set from the literature (user request: widen only inside each fault's real range).
 bearing_wear : defect repetition 3.0-5.5 x drum speed  (BPFO 3.05-3.57x / BPFI 4.95-5.43x for 6203-6205 deep-groove
                bearings; v5's 5.5-7.5x was outside this) ; structural resonance 2.5-5 kHz (bearing noise band 2-5 kHz,
                washing-machine abnormal-sound patent; defect impacts excite high-frequency resonances)
 snag_squeal  : pitch 1.5-4.5 kHz (stick-slip squeak 200 Hz-10 kHz; kept narrow so it stays clear of knock/rattle bands)
 rattle_buzz  : contact rate 5-13 /s (follows drum speed, max 12.8 Hz here), body modes 55-110 Hz (rattle/buzz limit 30-60 Hz)
 unbalance    : 1.2-3 knocks /s (one per revolution, rises with speed), modes x0.8-1.25
 coin_hits    : metal modes x0.85-1.15 (coin size 18-26.5 mm)
 inlet_hiss   : hiss 1.5-7 kHz, whistle in half of the clips (high pressure / clogged filter, valve cavitation)
A generator may return (f, mask, band) so the level band follows the pitch actually drawn.
All placement rules unchanged.
"""
import numpy as np
from synth_v5 import *
from synth_v5 import _bp, _modes, _place, _episodes, squeal_rate
from synth_faults_v2 import _lp, _conv


def bearing_wear_v6(n, rng, rot, f_rot=F_ROT_HIGH):
    t = np.arange(n) / SR; fr = rng.uniform(2500, 5000)
    am = 1 + 0.6 * np.sin(2 * np.pi * f_rot * t + rng.uniform(0, 6.28))
    jit = np.cumsum(rng.standard_normal(n)) * 0.002
    tone = 0.6 * (np.sin(2 * np.pi * fr * t + jit) + 0.25 * np.sin(2 * np.pi * 2 * fr * t + 2 * jit))
    growl = _bp(rng.standard_normal(n), 300, 1200) * 2.0 * (1 + 0.8 * np.sin(2 * np.pi * f_rot * t))
    ticks = np.zeros(n); bp = f_rot * rng.uniform(3.0, 5.5); tm = fr * rng.uniform(0.6, 0.9)
    for s in np.arange(rng.uniform(0, 1 / bp), n / SR, 1 / bp):
        i = int(s * SR); L = min(160, n - i)
        if L > 0: ticks[i:i + L] += _modes([tm, tm * 1.3], [0.002, 0.0015], L / SR, rng)[:L] * 0.8
    gate = _conv(rot.astype(float), np.hanning(3200) / 1600)
    return am * (tone + growl + ticks) * gate, rot


def snag_squeal_v6(n, rng, rot, rate=2.0):
    allowed = rot & _episodes(n, rng, (1, 2), (3.0, 5.5))
    f0 = rng.uniform(1500, 4500); per = 1.0 / rate
    d = min(0.12, rng.uniform(0.25, 0.4) * per); t = np.arange(int(d * SR)) / SR
    def one():
        vib = 1 + 0.015 * np.sin(2 * np.pi * 30 * t + rng.uniform(0, 6.28))
        ph = 2 * np.pi * np.cumsum(f0 * vib) / SR
        tone = np.sin(ph) + 0.4 * np.sin(2 * ph) + 0.15 * np.sin(3 * ph)
        rough = 1 + 0.5 * np.sign(np.sin(2 * np.pi * rng.uniform(150, 250) * t))
        env = np.minimum(1, t / 0.005) * np.exp(-t / (0.6 * d))
        return (tone * rough * 0.7 + _bp(rng.standard_normal(len(t)), 1000, 5000) * 0.5) * env
    ev = []; s = rng.uniform(0, per) * SR
    while s < n:
        if allowed[int(s)]: ev.append((s, one() * rng.uniform(0.85, 1.15)))
        s += per * SR * rng.uniform(0.99, 1.01)
    f, m = _place(n, ev)
    return f, m, (f0 * 0.8, f0 * 1.2)            # same relative band as v5 (2400-3600 around ~3 kHz)


def rattle_v6(n, rng, rot):
    allowed = rot & _episodes(n, rng, (1, 2), (2.0, 5.0))
    rate = rng.uniform(5, 13); m1 = rng.uniform(55, 90); m2 = m1 * rng.uniform(1.15, 1.25); ev = []; s = 0.0; k = 0
    while s < n:
        if allowed[int(s)]:
            w = _modes([m1 * rng.uniform(0.97, 1.03), m2 * rng.uniform(0.97, 1.03), 2 * m1], [0.07, 0.06, 0.03], 0.2, rng, amp=[1, 0.8, 0.3])
            slap = _bp(rng.standard_normal(int(0.012 * SR)), 200, 1500) * np.hanning(int(0.012 * SR)) * 1.2
            w[:len(slap)] += slap
            ev.append((s, w * (1.0 if k % 2 == 0 else 0.45) * rng.uniform(0.7, 1.3)))
        s += SR / (2 * rate) * rng.uniform(0.96, 1.04); k += 1
    return _place(n, ev)


def unbalance_v6(n, rng, rot, rate=None):
    allowed = rot & _episodes(n, rng, (1, 3), (1.2, 2.5)); rate = rng.uniform(1.2, 3.0); sc = rng.uniform(0.8, 1.25)
    ev = []; s = 0.0
    while s < n:
        if allowed[int(s)]:
            w = _modes(np.array([55, 95, 160]) * sc, [0.09, 0.06, 0.03], 0.35, rng, amp=[1, 0.7, 0.4])
            w[:int(0.006 * SR)] += _lp(rng.standard_normal(int(0.006 * SR)), 2500) * 0.8
            ev.append((s, w * rng.uniform(0.5, 1.2)))
        s += SR / rate * rng.uniform(0.9, 1.1)
    return _place(n, ev)


def coin_v6(n, rng, rot):
    ev = []; base = np.array([2100, 3400, 4700, 6200]) * rng.uniform(0.85, 1.15)
    cand = np.flatnonzero(rot[::SR // 100]) * (SR // 100)
    if len(cand) == 0: return np.zeros(n), np.zeros(n, bool)
    for s in np.sort(rng.choice(cand, size=min(len(cand), rng.integers(3, 9)), replace=False)):
        for k in range(1 if rng.random() > 0.35 else rng.integers(2, 4)):
            w = _modes(base * rng.uniform(0.95, 1.05, 4), rng.uniform(0.012, 0.04, 4), 0.12, rng, amp=rng.uniform(0.4, 1, 4))
            w[:32] += rng.standard_normal(32)
            ev.append((s + k * rng.uniform(0.03, 0.07) * SR, w * rng.uniform(0.4, 1.0)))
    return _place(n, ev)


def inlet_v6(n, rng, rot):
    t = np.arange(n) / SR; lo = rng.uniform(1500, 2500)
    hiss = _bp(rng.standard_normal(n), lo, 7000)
    wob = _lp(rng.standard_normal(n), 2); wob = 0.7 + 0.3 * wob / (np.abs(wob).max() + 1e-9)
    y = hiss * wob
    if rng.random() < 0.5:
        wh_on = _conv(_episodes(n, rng, (1, 3), (1.0, 3.0)).astype(float), np.hanning(4000) / 2000)
        y = y + 0.4 * np.std(hiss) * np.sqrt(2) * np.sin(2 * np.pi * (rng.uniform(2500, 4000) * t + 15 * np.sin(2 * np.pi * 0.3 * t))) * wh_on
    return y, np.ones(n, bool)


TYPES['bearing_wear'].update(gen=bearing_wear_v6)
TYPES['snag_squeal'].update(gen=snag_squeal_v6)
TYPES['rattle_buzz'].update(gen=rattle_v6)
TYPES['unbalance_knock'].update(gen=unbalance_v6)
TYPES['coin_hits'].update(gen=coin_v6, band=(1700, 7000))
TYPES['inlet_hiss'].update(gen=inlet_v6, band=(1500, 7000))
