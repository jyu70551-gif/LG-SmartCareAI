"""Local PostgreSQL integration: identities, device isolation, and explicit completion."""
import asyncio
import os
import unittest
from uuid import uuid4
from unittest.mock import AsyncMock, patch
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from database import Database
from db_runtime import loop_factory
from test_anomaly import FakeSession, fake_detector
import server

def summary(alarm=True, windows=30):
    return dict(level='changed' if alarm else 'normal', windows=windows, min_windows=30,
                alarm_phases=['pooled'] if alarm else [], alarms=[], stage_counts={})

class DeviceHistoryTests(unittest.TestCase):
    def test_history_is_device_scoped_and_excludes_short_or_interrupted(self):
        async def run():
            db = Database(os.environ['DATABASE_URL'])
            try:
                u1 = await db.create_user('History test A')
                u2 = await db.create_user('History test B')
                d1 = await db.create_device(u1['id'], 'A washer')
                d2 = await db.create_device(u2['id'], 'B washer')
                async def finish(device, alarm=True, completed=True, windows=30):
                    sid = str(uuid4())
                    await db.start_session(sid, device_id=device['id'] if device else None)
                    result = await db.finalize_anomaly_summary(sid, summary(alarm, windows), completed)
                    await db.end_session(sid, 'completed' if completed else 'disconnected', windows*10, 0, 0)
                    return result
                self.assertEqual((await finish(d1))['repeat_phases'], [])
                self.assertEqual((await finish(d2))['repeat_phases'], [])
                self.assertFalse((await finish(d1, completed=False))['recorded_in_history'])
                self.assertFalse((await finish(d1, windows=1))['recorded_in_history'])
                self.assertFalse((await finish(None))['recorded_in_history'])
                self.assertEqual((await finish(d1))['repeat_phases'], ['pooled'])
                self.assertTrue((await finish(d1, alarm=False))['repeat_phases'])
                # Latest three now contain only one alarm after another clean completion.
                self.assertEqual((await finish(d1, alarm=False))['repeat_phases'], [])
                with self.assertRaises(ValueError):
                    await db.start_session(str(uuid4()), user_id=u2['id'], device_id=d1['id'])
                items = await db.list_sessions(100, 0, user_id=u1['id'], device_id=d1['id'])
                self.assertTrue(items)
                self.assertTrue(all(i['user_id']==u1['id'] and i['device_id']==d1['id'] for i in items))
            finally: await db.close()
        asyncio.run(run(), loop_factory=loop_factory)

    def test_end_summary_once_and_repeat_only_for_same_registered_device(self):
        plan = {1: {'counted': True}, 2: {'counted': True, 'alarm_start': True}}
        push = AsyncMock(return_value={'status': 'not_configured'})
        with patch.dict('os.environ', {'ANOMALY_MIN_WINDOWS': '1', 'OPENAI_API_KEY': ''}), \
             patch('server.Detector') as detector, patch('server.AnomalyDetector') as factory, \
             patch('server.push_notification', push):
            detector.return_value.detect.return_value = []
            factory.return_value.version = 'test-knn'
            factory.return_value.session.side_effect = lambda: FakeSession(plan)
            with TestClient(server.app, backend_options={'loop_factory': loop_factory}) as client:
                self.assertEqual(client.post('/api/users', json={'name': '   '}).status_code, 422)
                user = client.post('/api/users', json={'name': 'Device integration test'}).json()
                device = client.post('/api/devices', json={'user_id': user['id'], 'name': 'Test washer'}).json()
                other = client.post('/api/users', json={'name': 'Other user'}).json()
                with self.assertRaises(WebSocketDisconnect):
                    with client.websocket_connect(f"/ws/audio?user_id={other['id']}&device_id={device['id']}") as ws: ws.receive_json()
                for wash in range(2):
                    with client.websocket_connect('/ws/audio?device_id='+device['id']) as ws:
                        first = ws.receive_json(); sid = first['session_id']
                        self.assertEqual(first['user_id'], user['id'])
                        before = push.await_count
                        for _ in range(4): ws.send_bytes(bytes(320000)); self.assertEqual(ws.receive_json()['type'], 'detection')
                        self.assertEqual(push.await_count, before)
                        ws.send_json({'type': 'end'})
                        done = ws.receive_json()
                        self.assertEqual(done['type'], 'session_ended')
                    self.assertEqual(push.await_count, before+1)
                    detail = client.get('/api/sessions/'+sid).json()
                    self.assertEqual(detail['session']['device_id'], device['id'])
                    self.assertEqual(detail['session']['status'], 'completed')
                    self.assertEqual([n['kind'] for n in detail['notifications']], ['wash_summary' if wash==0 else 'repeat'])
                listed = client.get('/api/sessions', params={'device_id': device['id'], 'user_id': user['id']}).json()
                self.assertEqual(len(listed), 2)

if __name__=='__main__': unittest.main()
