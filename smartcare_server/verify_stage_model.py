"""Replay four held-out archive clips through the actual phase CNN and local DB.

SED and the normal-range check are disabled here to isolate phase persistence; no LLM or phone requests occur.
"""
import argparse
import io
import json
from math import gcd
from pathlib import Path
from unittest.mock import patch
import zipfile

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from fastapi.testclient import TestClient

from db_runtime import loop_factory
from archive_utils import decode_name, find_archive
from stage_model import STAGES
import server


def main():
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive')
    args = parser.parse_args()
    archive = find_archive(args.archive)
    manifest = json.loads(Path('data/stage_cnn/manifest.json').read_text(encoding='utf-8'))
    chosen = [next(s for s in manifest['samples'] if s['split'] == 'test' and s['label'] == k) for k in range(4)]
    report = []
    with zipfile.ZipFile(archive) as z, patch('server.Detector') as sed, patch('server.Adviser') as adviser,             patch.dict('os.environ', {'ANOMALY_ENABLED': '0'}):
        members = {Path(decode_name(i.filename)).name: i for i in z.infolist()
                   if not i.is_dir() and '/10초_클립/신뢰도_높음/' in decode_name(i.filename)}
        sed.return_value.detect.return_value = []
        adviser.return_value.client = None
        with TestClient(server.app, backend_options={'loop_factory': loop_factory}) as client:
            assert client.get('/health').json()['stage_model']
            with client.websocket_connect('/ws/audio') as ws:
                sid = ws.receive_json()['session_id']
                for sample in chosen:
                    wave, rate = sf.read(io.BytesIO(z.read(members[sample['clip_name']])), dtype='float32', always_2d=True)
                    wave = wave.mean(1)
                    if rate != 16000:
                        factor = gcd(rate, 16000)
                        wave = resample_poly(wave, 16000//factor, rate//factor)
                    wave = np.pad(wave[:160000], (0, max(0, 160000-len(wave))))
                    pcm = (np.clip(wave, -1, 1)*32767).astype('<i2').tobytes()
                    ws.send_bytes(pcm)
                    value = ws.receive_json()
                    assert value['type'] == 'detection'
                    report.append({'recording': sample['file'], 'clip': sample['clip_name'],
                                   'dataset_label': STAGES[sample['label']], **value['stage']})
            response = client.post(f'/api/sessions/{sid}/notes', json={
                'author': 'DB integration test', 'content': 'Held-out phase CNN replay; SED/LLM/push disabled.'})
            response.raise_for_status()
            windows = client.get(f'/api/sessions/{sid}').json()['windows']
            assert len(windows) == 4
            windows = sorted(windows, key=lambda w: w['start_s'])
            for row, window in zip(report, windows):
                for key in ['stage_estimate', 'stage_source', 'stage_confidence', 'stage_model_version']:
                    assert row[key] == window[key], (row, window)
    result = {'session_id': sid, 'scope': 'Actual phase CNN and PostgreSQL; SED mocked; no LLM/push', 'windows': report}
    output = Path('outputs/stage_training/db_replay.json')
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=True, indent=2))


if __name__ == '__main__': main()
