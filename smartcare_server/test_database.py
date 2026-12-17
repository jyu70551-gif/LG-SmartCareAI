"""Integration tests against the configured local PostgreSQL (no LLM or push calls).

Run explicitly: python -m unittest -v test_database
Creates marked verification sessions; never deletes existing records.
"""
import asyncio
import os
import hashlib
import io
from datetime import datetime
from pathlib import Path
import tempfile
import wave
import unittest
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from fastapi.testclient import TestClient
from sqlalchemy.exc import IntegrityError

from database import Database
from db_runtime import loop_factory
import server
import audio_evidence
from test_pipeline import event, analyzed
import numpy as np

class DatabaseTests(unittest.TestCase):
    def setUp(self):
        policy = patch.dict(os.environ, {'EVENT_ALERT_POLICY': 'immediate'})   # storage tests use first-detection alerts
        policy.start()
        self.addCleanup(policy.stop)

    def test_first_notification_only_even_after_five_minutes_and_push_failure(self):
        with patch.dict(os.environ, {'ANOMALY_ENABLED': '0'}), \
             patch('server.Detector') as detector, patch('server.Adviser') as adviser, \
             patch('server.push_notification', new_callable=AsyncMock) as push:
            detector.return_value.analyze.side_effect = analyzed((
                [[event()]] + [[]] * 29 + [[event()], [event('rattle_buzz')]]))
            adviser.return_value.client = None
            adviser.return_value.explain = AsyncMock(return_value={
                'title': 'Deduplication test', 'message': 'test', 'source': 'rule'})
            push.return_value = {'status': 'failed', 'error': 'test failure'}
            with TestClient(server.app, backend_options={'loop_factory': loop_factory}) as client:
                with client.websocket_connect('/ws/audio') as ws:
                    sid = ws.receive_json()['session_id']
                    for index in range(32):
                        ws.send_bytes(bytes(320000))
                        self.assertEqual(ws.receive_json()['type'], 'detection')
                        if index in (0, 31):
                            self.assertEqual(ws.receive_json()['type'], 'notification')
                    ws.send_json({'type': 'end'})
                    self.assertEqual(ws.receive_json()['type'], 'session_ended')
                detail = client.get(f'/api/sessions/{sid}').json()
                self.assertEqual(len(detail['notifications']), 2)
                self.assertEqual(len(detail['events']), 3)
                self.assertEqual(len(detail['audio_clips']), 3)
                self.assertEqual(sorted(e['alert_decision'] for e in detail['events']),
                                 ['cooldown', 'notify', 'notify'])
                self.assertEqual(push.await_count, 2)

    def test_evidence_context_customer_checks_and_repeat_count(self):
        with patch('server.Detector') as detector, patch('server.Adviser') as adviser, patch('server.push_notification') as push:
            detector.return_value.analyze.side_effect = analyzed([
                [{**event('rattle_buzz'), 'onset': 8., 'offset': 10.}],
                [{**event('rattle_buzz'), 'onset': 0., 'offset': 2.}], []])
            adviser.return_value.client = None
            adviser.return_value.explain = AsyncMock(return_value={'title': 'DB 검증 알림', 'message': 'test',
                'source': 'rule', 'reason': 'integration_test'})
            push.return_value = {'status': 'not_configured'}
            with TestClient(server.app, backend_options={'loop_factory': loop_factory}) as client:
                with client.websocket_connect('/ws/audio') as ws:
                    sid = ws.receive_json()['session_id']
                    ws.send_json({'type': 'context', 'capture_started_at': '2026-11-27T08:00:00+09:00',
                        'stage_estimate': 'spin', 'stage_source': 'test_metadata',
                        'conditions': {'course': 'standard', 'spin_rpm': 800}})
                    self.assertEqual(ws.receive_json()['type'], 'context')
                    ws.send_bytes(bytes(320000)); ws.receive_json(); ws.receive_json()
                    ws.send_bytes(bytes(320000)); ws.receive_json()
                    ws.send_bytes(bytes(320000)); ws.receive_json()
                detail = client.get(f'/api/sessions/{sid}').json()
                self.assertEqual(len(detail['audio_clips']), 2)
                group = detail['support_summary']['facts']['groups'][0]
                self.assertEqual((group['repeat_count'], group['detected_segments']), (1, 2))
                self.assertEqual(group['stages'][0]['source'], 'test_metadata')
                self.assertEqual(group['conditions'][0]['spin_rpm'], 800)
                self.assertEqual(len(group['representative_clips']), 2)
                first = min(detail['events'], key=lambda e: e['occurred_at'])
                self.assertEqual(datetime.fromisoformat(first['occurred_at']), datetime.fromisoformat('2026-11-27T08:00:08+09:00'))
                for clip in detail['audio_clips']:
                    self.assertNotIn('storage_key', clip)
                    response = client.get(clip['audio_url'])
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(hashlib.sha256(response.content).hexdigest(), clip['sha256'])
                    with wave.open(io.BytesIO(response.content)) as audio:
                        self.assertEqual(audio.getnframes(), 48000)
                    self.assertEqual(client.get(clip['audio_url'], headers={'Range': 'bytes=0-43'}).status_code, 206)
                self.assertEqual(client.get(f'/api/audio-clips/{uuid4()}').status_code, 404)
                invalid = client.post(f'/api/sessions/{sid}/customer-checks', json={
                    'author': 'DB integration test', 'observation': 'test fixture', 'event_id': str(uuid4())})
                self.assertEqual(invalid.status_code, 422)
                response = client.post(f'/api/sessions/{sid}/customer-checks', json={
                    'author': 'DB integration test', 'observation': 'Fixture: hose was touching the body',
                    'action_taken': 'Fixture: repositioned hose', 'result': 'persists', 'event_id': first['id']})
                self.assertEqual(response.status_code, 201)
                updated = client.get(f'/api/sessions/{sid}').json()
                self.assertEqual(len(updated['customer_checks']), 1)
                self.assertEqual(updated['support_summary']['facts']['customer_checks'][0]['result'], 'persists')
                summary_id = updated['support_summary']['id']
                self.assertEqual(client.post(f'/api/sessions/{sid}/support-summary').json()['id'], summary_id)

    def test_history_suppression_notes_and_reconnection(self):
        advice = {'title': 'DB 검증 알림', 'message': '로컬 DB 저장 검증용 기록입니다.',
                  'source': 'rule', 'reason': 'integration_test'}
        with patch('server.Detector') as detector, patch('server.Adviser') as adviser, patch('server.push_notification') as push:
            detector.return_value.analyze.side_effect = analyzed([[event('door_lock', True), event()],
                                                      [event('door_lock', True), event()], []])
            adviser.return_value.client = None
            adviser.return_value.explain = AsyncMock(return_value=advice)
            push.return_value = {'status': 'accepted_by_provider', 'provider_message_id': 'integration-test'}
            with TestClient(server.app, backend_options={'loop_factory': loop_factory}) as client:
                self.assertTrue(client.get('/health').json()['database_connected'])
                with client.websocket_connect('/ws/audio') as ws:
                    sid = ws.receive_json()['session_id']
                    ws.send_bytes(bytes(320000))
                    self.assertEqual(ws.receive_json()['type'], 'detection')
                    notification = ws.receive_json()
                    ws.send_bytes(bytes(320000)); ws.receive_json()
                    ws.send_bytes(bytes(320000)); ws.receive_json()
                    # Ordinary client disconnect must COMMIT the final session state too.
                response = client.post(f'/api/sessions/{sid}/notes', json={
                    'author': 'DB integration test', 'content': '자동 검증용 세탁 세션입니다.'})
                self.assertEqual(response.status_code, 201)
                self.assertIsNone(response.json()['confirmed_cause'])
                self.assertEqual(client.get('/api/sessions/not-a-uuid').status_code, 422)
                self.assertEqual(client.get(f'/api/sessions/{uuid4()}').status_code, 404)
                self.assertEqual(client.get('/api/sessions?limit=101').status_code, 422)
                push.assert_awaited_once()
            # New app lifecycle / SQLAlchemy engine: verify durability independently.
            with TestClient(server.app, backend_options={'loop_factory': loop_factory}) as client:
                detail = client.get(f'/api/sessions/{sid}').json()
                self.assertEqual(detail['session']['processed_seconds'], 30)
                self.assertEqual(detail['session']['status'], 'disconnected')
                self.assertIsNotNone(detail['session']['ended_at'])
                self.assertEqual(detail['session']['received_bytes'], 960000)
                self.assertEqual(len(detail['windows']), 3)
                self.assertEqual(len(detail['events']), 4)
                self.assertTrue(all(w['stage_estimate'] == 'unknown' for w in detail['windows']))
                self.assertTrue(all(e['occurred_at'] is None for e in detail['events']))
                self.assertEqual(sorted(e['alert_decision'] for e in detail['events']),
                                 ['cooldown', 'normal', 'normal', 'notify'])
                self.assertEqual(len(detail['notifications']), 1)
                self.assertEqual(detail['notifications'][0]['id'], notification['id'])
                self.assertEqual(detail['push_attempts'][0]['provider_message_id'], 'integration-test')
                self.assertEqual(len(detail['consultation_notes']), 1)
                summaries = client.get('/api/sessions?limit=100').json()
                summary = next(s for s in summaries if s['id'] == sid)
                self.assertEqual(summary['event_count'], 4)
                self.assertEqual(summary['notification_count'], 1)
                self.assertTrue(summary['is_test'])

    def test_normal_range_check_records_and_notifications(self):
        """정상 범위 이탈 판정: 조각 기록, 합친 알림(이벤트 id 연결), 반복 알림, 목록·상세·상담 자료."""
        from test_anomaly import FakeSession, fake_detector
        session = FakeSession({1: {'counted': True}, 2: {'counted': True, 'alarm_start': True}}, level='고장 의심 (반복)')
        with patch.dict('os.environ', {'OPENAI_API_KEY': ''}):
            guide = server.Adviser()
        with patch('server.Detector') as detector, patch('server.Adviser') as adviser, \
                patch('server.AnomalyDetector', return_value=fake_detector(session)), patch('server.push_notification') as push:
            detector.return_value.analyze.side_effect = analyzed([[], [event()], [], []])
            adviser.return_value.client = None
            adviser.return_value.knowledge, adviser.return_value.guide = guide.knowledge, guide.guide
            adviser.return_value.explain = AsyncMock(return_value={'title': 'DB 검증 알림', 'message': 'test',
                'source': 'rule', 'reason': 'integration_test'})
            push.return_value = {'status': 'not_configured'}
            with TestClient(server.app, backend_options={'loop_factory': loop_factory}) as client:
                server.app.state.stage_detector = None
                with client.websocket_connect('/ws/audio') as ws:
                    sid = ws.receive_json()['session_id']
                    for k in range(4):
                        ws.send_bytes(bytes(320000)); ws.receive_json()
                        if k == 1: ws.receive_json()                           # immediate event notification only
                    ws.send_json({'type': 'end'})
                    completion = ws.receive_json()
                    self.assertEqual(completion['type'], 'session_ended')
                client.post(f'/api/sessions/{sid}/notes', json={'author': 'DB integration test', 'content': '정상 범위 판정 저장 검증'})
                detail = client.get(f'/api/sessions/{sid}').json()
                self.assertEqual(sorted(w['start_s'] for w in detail['anomaly_windows']), [10, 20])
                self.assertEqual(detail['anomaly_stage_counts'], {'정상': 2, '이상 카운트': 2})
                self.assertEqual(sorted(n['kind'] for n in detail['notifications']), ['event', 'wash_summary'])
                self.assertEqual(len(detail['push_attempts']), 2)
                self.assertEqual(detail['session']['status'], 'completed')
                self.assertFalse(detail['session']['anomaly_summary']['recorded_in_history'])
                level = completion['anomaly_summary']['level']
                self.assertEqual(detail['support_summary']['facts']['anomaly']['level'], level)
                listed = next(s for s in client.get('/api/sessions?limit=100').json() if s['id'] == sid)
                self.assertEqual(listed['notification_count'], 2)
                self.assertEqual(listed['anomaly_level'], level)
                self.assertEqual(listed['anomaly_counted'], 2)
                self.assertTrue(listed['is_test'])

    def test_transaction_rolls_back_invalid_event(self):
        async def run():
            db = Database(os.environ['DATABASE_URL'])
            sid = str(uuid4())
            try:
                await db.start_session(sid)
                window = await db.start_window(sid, 0, bytes(320000))
                bad = {**event(), 'score': 2}
                with tempfile.TemporaryDirectory() as folder, patch.object(audio_evidence, 'ROOT', Path(folder)):
                    with self.assertRaises(IntegrityError):
                        await db.save_events(window, [bad], ['notify'], bytes(320000))
                    self.assertEqual(list(Path(folder).iterdir()), [])
                detail = await db.detail(sid)
                self.assertEqual(detail['events'], [])
                self.assertEqual(detail['windows'][0]['status'], 'processing')
                await db.fail_window(window)
                await db.add_note(sid, 'DB integration test', '제약조건·롤백 자동 검증용 세션입니다.', None)
                await db.end_session(sid, 'failed', 0, 320000, 0)
            finally:
                await db.close()
        asyncio.run(run(), loop_factory=loop_factory)

if __name__ == '__main__': unittest.main()
