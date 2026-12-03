"""Real-model smoke test; sends one mobile alert using the configured topic.

Usage: python verify_pipeline.py assets/demo_coin.flac
"""
import json
import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient
from server import app
from db_runtime import loop_factory

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('audio')
    parser.add_argument('--expected-label')
    parser.add_argument('--result', default='smoke_result.json')
    args = parser.parse_args()
    y, sr = sf.read(args.audio, dtype='float32')
    if sr != 16000 or y.ndim != 1 or len(y) != 160000:
        raise ValueError('Provide a 10-second, 16kHz mono sample')
    pcm = (np.clip(y, -1, 1) * 32767).astype('<i2').tobytes()
    with TestClient(app, backend_options={'loop_factory': loop_factory}) as client:
        health = client.get('/health').json()
        with client.websocket_connect('/ws/audio') as ws:
            session_message = ws.receive_json()
            for offset in range(0, len(pcm), 32000):
                ws.send_bytes(pcm[offset:offset + 32000])
            detection = ws.receive_json()
            if not any(not e['normal'] for e in detection['events']):
                raise RuntimeError('No actionable event detected')
            if args.expected_label and not any(e['label'] == args.expected_label for e in detection['events']):
                raise RuntimeError('Expected event not detected')
            notification = ws.receive_json()
            result = dict(session_id=session_message['session_id'], input_file=args.audio, input_sha256=hashlib.sha256(Path(args.audio).read_bytes()).hexdigest(),
                          health=health, detection=detection, notification=notification)
            Path(args.result).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
            print(json.dumps({'labels': sorted(set(e['label'] for e in detection['events'])),
                              'source': notification['source'], 'push': notification['push']}))
            if notification['push']['status'] != 'accepted_by_provider':
                raise RuntimeError('Push not accepted by provider')
            if health['llm_configured'] and notification['source'] != 'llm':
                raise RuntimeError('LLM configured but fallback used; inspect server error')
            if args.expected_label and notification['event']['label'] != args.expected_label:
                raise RuntimeError('First notification did not match expected label; inspect detections')
            if health.get('database_connected'):
                detail = client.get('/api/sessions/' + session_message['session_id']).json()
                if not any(n['id'] == notification['id'] for n in detail['notifications']):
                    raise RuntimeError('Notification missing from database')
                print(json.dumps({'database_saved': True, 'events': len(detail['events']),
                                  'notifications': len(detail['notifications']),
                                  'push_attempts': len(detail['push_attempts'])}))
        if health.get('database_connected'):
            final = client.get('/api/sessions/' + session_message['session_id']).json()
            if final['session']['status'] != 'disconnected' or final['session']['ended_at'] is None:
                raise RuntimeError('Session final state was not persisted on disconnect')
            result['database_record'] = final
            Path(args.result).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')

if __name__ == '__main__': main()
