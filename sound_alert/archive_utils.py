"""Shared access to the supplied dataset ZIP; archive code is never executed."""
import csv
import io
from pathlib import Path
import zipfile


def decode_name(name):
    try:
        return name.encode('cp437').decode('cp949')
    except (UnicodeEncodeError, UnicodeDecodeError):
        return name


def find_archive(path=None):
    if path is not None:
        archive = Path(path)
        if not archive.is_file():
            raise FileNotFoundError(f'Dataset ZIP not found: {archive}')
        return archive
    candidates = sorted((Path.home() / 'Desktop/3rd Project').glob('*r9984s6rxd-1/10*.zip'))
    if len(candidates) != 1:
        raise FileNotFoundError('Expected one dataset ZIP; specify its path explicitly')
    return candidates[0]


def load_spin_background(index=0, min_rotating_s=None, archive=None):
    """Select an event-free v3 test clip in its original metadata order."""
    import soundfile as sf

    with zipfile.ZipFile(find_archive(archive)) as z:
        entries = {decode_name(item.filename): item for item in z.infolist() if not item.is_dir()}
        meta = next(name for name in entries if '_v3/meta/clips_test.csv' in name)
        rows = csv.DictReader(io.StringIO(z.read(entries[meta]).decode('utf-8-sig')))
        eligible = [row for row in rows if not row['types'] and row['stage'] == '탈수'
                    and (min_rotating_s is None or float(row['rotating_s']) >= min_rotating_s)]
        row = eligible[index]
        name = meta.split('/meta/')[0] + '/audio/test/' + row['filename']
        background, rate = sf.read(io.BytesIO(z.read(entries[name])), dtype='float32')
    if rate != 16000 or background.shape != (160000,):
        raise ValueError('Expected a ten-second 16kHz mono background')
    return background, row
