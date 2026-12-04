"""Validate real SED evidence + support summary locally; intentionally sends no mobile push."""
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np
import soundfile as sf

from db_runtime import loop_factory
from server import app

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('audio')
    parser.add_argument('--result', default='outputs/support_evidence_result.json')
    args = parser.parse_args()
    y, sr = sf.read(args.audio, dtype='float32')
    if sr != 16000 or y.shape != (160000,): raise ValueError('Provide a 10-second 16kHz mono sample')
    pcm = (np.clip(y, -1, 1)*32767).astype('<i2').tobytes()
    with patch.dict('os.environ', {'NTFY_TOPIC': ''}):
        with TestClient(app, backend_options={'loop_factory': loop_factory}) as client:
            with client.websocket_connect('/ws/audio') as ws:
                sid = ws.receive_json()['session_id']
                for i in range(0, len(pcm), 32000): ws.send_bytes(pcm[i:i+32000])
                detection = ws.receive_json()
                if not any(not e['normal'] for e in detection['events']): raise RuntimeError('No abnormal sound detected')
                notice = ws.receive_json()
                if notice['push']['status'] != 'not_configured': raise RuntimeError('This verification must not publish a push')
            record = client.get('/api/sessions/'+sid).json()
            if record['session']['status'] != 'disconnected': raise RuntimeError('Session not finalized')
            if not record['audio_clips']: raise RuntimeError('No audio evidence was stored')
            for clip in record['audio_clips']:
                response = client.get(clip['audio_url'])
                if response.status_code != 200 or hashlib.sha256(response.content).hexdigest() != clip['sha256']:
                    raise RuntimeError('Audio playback evidence mismatch')
            if not record['support_summary']: raise RuntimeError('No summary was stored')
            if client.get('/health').json()['llm_configured'] and record['support_summary']['source'] != 'llm':
                raise RuntimeError('LLM support summary fell back to rules')
            output = {'input_file': args.audio, 'input_sha256': hashlib.sha256(Path(args.audio).read_bytes()).hexdigest(),
                      'session_id': sid, 'database_record': record}
            Path(args.result).write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding='utf-8')
            print(json.dumps({'session_id': sid, 'clips': len(record['audio_clips']),
                'source': record['support_summary']['source'], 'model': record['support_summary']['model'],
                'repeat_counts': [g['repeat_count'] for g in record['support_summary']['facts']['groups']],
                'push_sent': False}))

if __name__ == '__main__': main()
