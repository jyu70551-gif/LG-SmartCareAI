"""Copy only inference assets from the supplied ZIP. Never execute archive code."""
import pathlib
import sys
import zipfile

from archive_utils import decode_name, find_archive

def main():
    archive = find_archive(sys.argv[1] if len(sys.argv) > 1 else None)

    target = pathlib.Path(__file__).parent / 'assets'
    target.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for item in z.infolist():
            name = decode_name(item.filename)
            dest = None
            if name.endswith('SED_모델_CRNN_v3/fa/best.pt'): dest = 'best.pt'
            if name.endswith('SED_모델_CRNN_v3/fa/postproc.json'): dest = 'postproc.json'
            if name.endswith('SED_모델_CRNN_v3/norm.npz'): dest = 'norm.npz'
            if name.endswith('SED_합성데이터셋_v3/meta/sound_types.csv'): dest = 'sound_types.csv'
            if dest:
                (target / dest).write_bytes(z.read(item))
                print(dest)
    for name in ('best.pt', 'postproc.json', 'norm.npz', 'sound_types.csv'):
        if not (target / name).is_file(): raise RuntimeError(f'Missing asset: {name}')


if __name__ == '__main__': main()
