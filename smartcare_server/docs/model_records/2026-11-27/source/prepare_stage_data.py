"""Read the supplied ZIP as data; cache trusted four-stage log-mel features."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import io
import json
from math import gcd
from pathlib import Path
import time
import zipfile

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import torch

from stage_model import FEATURE_CONFIG, STAGE_NAMES, logmel, mel_transform

TEST = {'180304_underwear1.8kg.mp3', '180316towel quilt2.4KG.mp3', 'ordinary clothes-75X37t.mp3'}
VAL = {'180309 sheet1kg.mp3', 'ordinary clothes-sOjhQ5.mp3'}

def decode_name(name):
    try: return name.encode('cp437').decode('cp949')
    except (UnicodeEncodeError, UnicodeDecodeError): return name

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive')
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    archive = Path(args.archive) if args.archive else next(Path('C:/Users/aicam/Desktop/3rd Project').glob('*r9984s6rxd-1/10*.zip'))
    folder = Path('data/stage_cnn'); folder.mkdir(parents=True, exist_ok=True)
    manifest_path = folder / 'manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if manifest['archive_bytes'] == archive.stat().st_size and manifest['feature_config'] == FEATURE_CONFIG:
            print('Existing feature cache:', manifest['sample_count'], 'clips', flush=True); return
        raise RuntimeError('Feature cache settings changed; choose a new cache directory')
    torch.set_num_threads(1)
    transform = mel_transform()
    with zipfile.ZipFile(archive) as z:
        index = {decode_name(i.filename): i for i in z.infolist() if not i.is_dir()}
        label_name = next(n for n in index if n.endswith('/labels_10s.csv'))
        labels_bytes = z.read(index[label_name])
        all_rows = list(csv.DictReader(io.StringIO(labels_bytes.decode('utf-8-sig'))))
        rows = [r for r in all_rows if r['reliability'].startswith('높음') and r['state'] in STAGE_NAMES]
        clips = {Path(n).name: i for n, i in index.items() if '/10초_클립/신뢰도_높음/' in n and n.endswith('.mp3')}
        assert len({r['file'] for r in rows}) == 15
        X = np.lib.format.open_memmap(folder/'features.npy', mode='w+', dtype=np.float16, shape=(len(rows), 64, 250))
        metadata = [None] * len(rows)
        start = time.monotonic()
        def process(k):
            r = rows[k]
            wave, rate = sf.read(io.BytesIO(z.read(clips[r['clip_name']])), dtype='float32', always_2d=True)
            wave = wave.mean(1)
            if rate != 16000:
                factor = gcd(rate, 16000)
                wave = resample_poly(wave, 16000//factor, rate//factor)
            if len(wave) < 159000: raise ValueError('Unexpected short training audio')
            wave = np.pad(wave[:160000], (0, max(0, 160000-len(wave)))).astype(np.float32)
            pcm = (np.clip(wave, -1, 1)*32767).astype('<i2')
            return k, logmel(wave, transform), {
                'file': r['file'], 'clip_name': r['clip_name'], 'start_s': float(r['start_s']),
                'label': STAGE_NAMES.index(r['state']), 'reliability': r['reliability'],
                'split': 'test' if r['file'] in TEST else 'val' if r['file'] in VAL else 'train',
                'pcm_sha256': hashlib.sha256(pcm.tobytes()).hexdigest(),
                'rms': float(np.sqrt(np.mean(wave**2)))}
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(process, k) for k in range(len(rows))]
            for done, future in enumerate(as_completed(futures), 1):
                k, feature, meta = future.result(); X[k] = feature; metadata[k] = meta
                if done % 250 == 0 or done == len(rows):
                    print(f'features {done}/{len(rows)} elapsed={time.monotonic()-start:.1f}s', flush=True)
        X.flush()
    # Exact duplicate PCM must not cross splits. Keep train > validation > test, without relabeling.
    priority = {'train': 0, 'val': 1, 'test': 2}
    seen, kept, duplicate_count = {}, [], 0
    for k in sorted(range(len(metadata)), key=lambda k: priority[metadata[k]['split']]):
        meta = metadata[k]
        if meta['pcm_sha256'] in seen:
            duplicate_count += 1; continue
        seen[meta['pcm_sha256']] = meta['split']; meta['feature_index'] = k; kept.append(meta)
    recordings = {split: sorted({r['file'] for r in kept if r['split'] == split}) for split in priority}
    assert not (set(recordings['train']) & set(recordings['test']))
    assert not (set(recordings['train']) & set(recordings['val']))
    assert not (set(recordings['val']) & set(recordings['test']))
    counts = {split: dict(Counter(STAGE_NAMES[r['label']] for r in kept if r['split'] == split)) for split in priority}
    manifest = {'version': 1, 'archive_bytes': archive.stat().st_size,
        'labels_sha256': hashlib.sha256(labels_bytes).hexdigest(), 'feature_config': FEATURE_CONFIG,
        'sample_count': len(kept), 'source_sample_count': len(rows), 'removed_exact_pcm_duplicates': duplicate_count,
        'recordings': recordings, 'class_counts': counts, 'samples': kept,
        'label_limitations': 'Dataset stage labels include pseudo-labels; agreement is not independently measured real-device accuracy.'}
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'sample_count': len(kept), 'splits': {s: len(recordings[s]) for s in priority},
                      'counts': counts, 'duplicates_removed': duplicate_count}, ensure_ascii=True), flush=True)

if __name__ == '__main__': main()
