"""Create new hose/body-contact style rattling on a normal spin background."""
import hashlib
import json
from pathlib import Path

from archive_utils import load_spin_background

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

def main():
    sr, seed = 16000, 2026112603
    rng = np.random.default_rng(seed)
    background, row = load_spin_background(index=2, min_rotating_s=8)
    sound = np.zeros(sr * 10)
    onsets, time, k = [], 2.05, 0
    contact_rate = 9.4
    slap_filter = butter(2, [200, 1500], fs=sr, btype='bandpass', output='sos')
    while time < 6.05 - .2:
        t = np.arange(int(.2 * sr)) / sr
        modes = np.array([72, 88, 144]) * rng.uniform(.97, 1.03, 3)
        hit = sum(amp * np.sin(2*np.pi*f*t+rng.uniform(0, 2*np.pi)) * np.exp(-t/decay)
                  for amp, f, decay in zip([1., .8, .3], modes, [.07, .06, .03]))
        slap = sosfilt(slap_filter, rng.normal(size=int(.012*sr))) * np.hanning(int(.012*sr))
        hit[:len(slap)] += 1.2 * slap
        hit *= np.minimum(t/.001, 1) * (1.0 if k % 2 == 0 else .45) * rng.uniform(.7, 1.3)
        pos = round(time * sr)
        sound[pos:pos+len(hit)] += hit
        onsets.append(round(time, 4))
        time += sr / (2 * contact_rate) * rng.uniform(.96, 1.04) / sr
        k += 1
    active = np.abs(sound) > np.max(np.abs(sound)) * .02
    level_filter = butter(2, [55, 1500], fs=sr, btype='bandpass', output='sos')
    bg_band = sosfilt(level_filter, background)
    synth_band = sosfilt(level_filter, sound)
    gain = 1.7 * np.sqrt(np.mean(bg_band[active]**2)) / max(np.sqrt(np.mean(synth_band[active]**2)), 1e-9)
    mixed = background + sound * gain
    scale = min(1., .94 / max(np.max(np.abs(mixed)), 1e-9))
    out = Path('outputs'); out.mkdir(exist_ok=True)
    path = out / 'rattle_buzz_new.wav'
    sf.write(path, mixed * scale, sr, subtype='PCM_16')
    metadata = {'seed': seed, 'sample_rate': sr, 'duration_s': 10, 'expected_label': 'rattle_buzz',
        'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'background_clip': row['filename'],
        'source_recording': row['source_recording'], 'source_start_s': row['source_start_s'],
        'background_stage': row['stage'], 'background_is_existing_test_recording': True,
        'new_overlay': True, 'contact_rate_hz': contact_rate, 'contact_onsets_s': onsets,
        'mix_gain': float(gain), 'peak_scale': float(scale), 'weights_retrained': False}
    (out / 'rattle_buzz_new.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    print(path)

if __name__ == '__main__': main()
