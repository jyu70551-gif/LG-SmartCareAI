"""Snapshot stage experiments and historical SED evidence without executing ZIP code."""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import zipfile

from archive_utils import decode_name, find_archive

ROOT = Path(__file__).resolve().parent

def seal(folder):
    folder = Path(folder)
    files = [{'path': p.relative_to(folder).as_posix(), 'bytes': p.stat().st_size,
              'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}
             for p in sorted(folder.rglob('*')) if p.is_file() and p.name != 'manifest.json']
    (folder/'manifest.json').write_text(json.dumps({'files': files}, ensure_ascii=False, indent=2), encoding='utf-8')
    return len(files)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive')
    parser.add_argument('--destination')
    args = parser.parse_args()
    now = datetime.now(timezone(timedelta(hours=9)))
    folder = Path(args.destination) if args.destination else ROOT/'docs/model_records'/now.strftime('%Y-%m-%d')
    if folder.exists(): raise FileExistsError('Snapshot exists; choose a new --destination to preserve earlier records')
    archive = find_archive(args.archive)
    folder.mkdir(parents=True)
    def put(relative, content):
        target = folder/relative; target.parent.mkdir(parents=True, exist_ok=True); target.write_bytes(content)
    # Only model/evaluation files are copied; no env files or customer DB/audio.
    for p in (ROOT/'outputs/stage_training').iterdir():
        if p.suffix in {'.json', '.csv'}: put(Path('stage')/p.name, p.read_bytes())
    put('stage/data_manifest.json', (ROOT/'data/stage_cnn/manifest.json').read_bytes())
    for p in (ROOT/'assets/stage_cnn').rglob('*'):
        if p.is_file() and p.suffix in {'.pt', '.json'}:
            put(Path('weights/stage')/p.relative_to(ROOT/'assets/stage_cnn'), p.read_bytes())
    sed_summaries = {}
    with zipfile.ZipFile(archive) as z:
        for item in z.infolist():
            name = decode_name(item.filename)
            parts = PurePosixPath(name).parts
            if item.is_dir() or len(parts) < 3: continue
            model = parts[1]
            if not model.startswith('SED_모델_CRNN_v'): continue
            version = model.removeprefix('SED_모델_CRNN_')
            relative = Path(*parts[2:])
            if '..' in relative.parts or relative.is_absolute(): raise ValueError('Unsafe ZIP path')
            ext = relative.suffix.lower()
            if ext not in {'.json', '.csv', '.md', '.py', '.npz', '.pt'}: continue
            if item.file_size > 5_000_000: continue
            content = z.read(item)
            put(Path('weights/sed' if ext == '.pt' else 'sed')/version/relative, content)
            if relative.name == 'summary.json': sed_summaries[f'{version}/{relative.as_posix()}'] = json.loads(content)
    active_sed = ROOT/'assets/best.pt'
    archived_sed = folder/'weights/sed/v3/fa/best.pt'
    assert active_sed.read_bytes() == archived_sed.read_bytes(), 'Active SED differs from archived v3 FA'
    for name in ['best.pt', 'norm.npz', 'postproc.json', 'sound_types.csv']:
        put(Path('weights/active_sed')/name, (ROOT/'assets'/name).read_bytes())
    for name in ['archive_utils.py', 'stage_model.py', 'stage_detector.py', 'prepare_stage_data.py', 'train_stage_cnn.py',
                 'verify_stage_model.py', 'detector.py', 'server.py', 'models.py', 'requirements.txt']:
        put(Path('source')/name, (ROOT/name).read_bytes())
    provenance = {'saved_at': now.isoformat(), 'source_archive': str(archive),
        'source_archive_bytes': archive.stat().st_size, 'source_archive_code_executed': False,
        'sed_metrics_origin': 'Existing ZIP evaluation outputs, not a new evaluation',
        'stage_metrics_origin': '2026-11-27 local CPU experiment',
        'active_sed': 'CRNN v3 FA; byte-identical to ZIP fa/best.pt',
        'active_stage': json.loads((ROOT/'assets/stage_cnn/config.json').read_text(encoding='utf-8'))['version'],
        'sed_summaries': sed_summaries}
    put('provenance.json', json.dumps(provenance, ensure_ascii=False, indent=2).encode('utf-8'))
    print(json.dumps({'destination': str(folder), 'files': seal(folder), 'active_sed_matches': True}))

if __name__ == '__main__': main()
