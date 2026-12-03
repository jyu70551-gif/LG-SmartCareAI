"""Create a new deterministic metallic impact sequence, mixed with a normal background.

No archived synthesis code or existing fault waveform is executed/reused.
"""
import hashlib
import json
from pathlib import Path

from archive_utils import load_spin_background

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

def main():
    sr, seed = 16000, 2026112601
    rng = np.random.default_rng(seed)
    background, row = load_spin_background(index=0, min_rotating_s=None)
    metal = np.zeros(10 * sr)
    onsets = [1.34, 1.405, 2.87, 4.19, 4.248, 6.03, 7.61, 7.688, 8.47]
    impacts = []
    for start in onsets:
        t = np.arange(int(.18 * sr)) / sr
        freqs = np.array([2100, 3400, 4700, 6200]) * rng.uniform(.89, 1.11, 4)
        decay = rng.uniform(.017, .037, 4)
        hit = sum(rng.uniform(.4, 1) * np.sin(2*np.pi*f*t + rng.uniform(0, 2*np.pi))
                  * np.exp(-t/d) for f, d in zip(freqs, decay))
        hit[:40] += rng.normal(0, .65, 40) * np.exp(-np.arange(40)/10)
        hit *= np.minimum(t/.0008, 1) * rng.uniform(.6, 1)
        a = round(start * sr)
        metal[a:a+len(hit)] += hit
        impacts.append({'onset_s': start, 'offset_s': round(start+.18, 3), 'modes_hz': freqs.tolist()})
    # Attenuate frequencies beyond the body/panel range, then add a short room tail.
    metal = sosfilt(butter(2, 5200, fs=sr, output='sos'), metal)
    delay = int(.014 * sr)
    metal[delay:] += .16 * metal[:-delay].copy()
    active = np.abs(metal) > np.max(np.abs(metal)) * .015
    # New overlay level is chosen once; no selection based on model predictions.
    gain = (np.sqrt(np.mean(background[active]**2)) * 2.0
            / max(np.sqrt(np.mean(metal[active]**2)), 1e-9))
    metal *= gain
    mixture = background + metal
    scale = min(1., .94 / max(np.max(np.abs(mixture)), 1e-9))
    out = Path('outputs'); out.mkdir(exist_ok=True)
    path = out / 'metal_collision_new.wav'
    sf.write(path, mixture * scale, sr, subtype='PCM_16')
    metadata = {'seed': seed, 'sample_rate': sr, 'duration_s': 10,
        'expected_label': 'coin_hits', 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'background_clip': row['filename'], 'source_recording': row['source_recording'],
        'source_start_s': row['source_start_s'], 'background_stage': row['stage'],
        'new_overlay': True, 'background_is_existing_test_recording': True,
        'impacts': impacts, 'mix_gain': float(gain), 'peak_scale': float(scale)}
    (out / 'metal_collision_new.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    print(path)

if __name__ == '__main__': main()
