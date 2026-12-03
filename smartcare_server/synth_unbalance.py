"""New low-frequency unbalance knocks on an event-free spin background."""
import hashlib
import json
from pathlib import Path

from archive_utils import load_spin_background

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

def main():
    sr, seed = 16000, 2026112602
    rng = np.random.default_rng(seed)
    background, row = load_spin_background(index=1, min_rotating_s=8)
    sound = np.zeros(sr * 10)
    onsets = []
    for start, end in [(1.25, 3.45), (5.9, 8.25)]:
        time = start
        while time < end - .35:
            t = np.arange(int(.35 * sr)) / sr
            modes = np.array([55, 95, 160]) * rng.uniform(.9, 1.1)
            hit = sum(amp * np.sin(2*np.pi*f*t+rng.uniform(0, 2*np.pi)) * np.exp(-t/decay)
                      for amp, f, decay in zip([1., .7, .4], modes, [.09, .06, .03]))
            slap = sosfilt(butter(2, 2500, fs=sr, output='sos'), rng.normal(size=int(.006*sr)))
            hit[:len(slap)] += slap * np.hanning(len(slap)) * .8
            hit *= np.minimum(t/.002, 1) * rng.uniform(.65, 1.1)
            pos = round(time * sr)
            sound[pos:pos+len(hit)] += hit
            onsets.append(round(time, 4))
            time += (1/2.1) * rng.uniform(.92, 1.08)
    active = np.abs(sound) > np.max(np.abs(sound)) * .02
    band = butter(2, [40, 1200], btype='bandpass', fs=sr, output='sos')
    bg_band = sosfilt(band, background)
    synth_band = sosfilt(band, sound)
    gain = 1.5 * np.sqrt(np.mean(bg_band[active]**2)) / max(np.sqrt(np.mean(synth_band[active]**2)), 1e-9)
    mixed = background + sound * gain
    scale = min(1., .94 / max(np.max(np.abs(mixed)), 1e-9))
    out = Path('outputs'); out.mkdir(exist_ok=True)
    path = out / 'unbalance_knock_new.wav'
    sf.write(path, mixed * scale, sr, subtype='PCM_16')
    metadata = {'seed': seed, 'sample_rate': sr, 'duration_s': 10, 'expected_label': 'unbalance_knock',
        'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'background_clip': row['filename'],
        'source_recording': row['source_recording'], 'source_start_s': row['source_start_s'],
        'background_is_existing_test_recording': True, 'new_overlay': True,
        'knock_onsets_s': onsets, 'mix_gain': float(gain), 'peak_scale': float(scale),
        'weights_retrained': False}
    (out / 'unbalance_knock_new.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    print(path)

if __name__ == '__main__': main()
