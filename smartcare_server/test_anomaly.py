"""정상 범위 이탈 판정(anomaly.py)과 서버 연결 시험. 실제 판정기 파일이 없으면 마지막 시험만 건너뛴다."""
import asyncio
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

import numpy as np

import anomaly
import server
from test_pipeline import analyzed


def result(t, counted=False, alarm_start=False, ratio=1.4):
    exceed = counted
    return dict(t_sec=t, phase='전체', dist=None, ratio=ratio if exceed else .5, shape_ratio=1.2 if exceed else .4,
                exceed=exceed, size_only=False, noise_prob=.1 if exceed else None, held=False, counted=counted,
                stage='이상 카운트' if counted else '정상', alarm=alarm_start, alarm_start=alarm_start,
                size_alarm=False, tone_db=0.0, tone_flag=False, level_db=-30.0)


class FakeSession:
    """창 k 를 넣으면 창 k-1 의 결과가 나온다 (실제 파이프라인과 같은 한 창 지연)."""
    def __init__(self, plan, level='정상 범위'):
        self.plan, self.level, self.k = plan, level, 0
        self.notifier = anomaly.AnomalyNotifier()

    def _out(self, k):
        return [result(10 * k, **self.plan.get(k, {}))] if k >= 0 else []

    def push(self, pcm):
        self.k += 1
        return self._out(self.k - 2)

    def flush(self):
        return self._out(self.k - 1)

    def end(self, wash_id, record_history=True):
        alarmed = any(v.get('alarm_start') for v in self.plan.values())
        self.record_history = record_history
        level = self.level
        if not record_history and level.startswith('고장 의심'):
            level = '평소와 다름 (이번 세탁)' if alarmed else '정상 범위'
        return {'level': level, 'alarm_phases': ['전체'] if alarmed else [], 'alarms': [], 'windows': self.k,
                'min_windows': anomaly.min_windows(), 'stage_counts': {}}


def fake_detector(session):
    det = MagicMock(version='test-knn')
    det.session.return_value = session
    return det


def coin(normal=False, label='coin_hits'):
    return dict(label=label, normal=normal, onset=1, offset=3, score=.9)


class NotifierTests(unittest.TestCase):
    def test_combined_when_both_flag_same_window(self):
        n = anomaly.AnomalyNotifier()
        self.assertEqual(n.decide(result(0, counted=True), ['coin_hits']), ('combined', ['coin_hits']))
        # 같은 소리는 세션당 한 번, k-NN 경보 시작은 이미 알렸으므로 따로 보내지 않음
        self.assertEqual(n.decide(result(10, counted=True, alarm_start=True), ['coin_hits']), (None, []))
        self.assertEqual(n.decide(result(20, counted=True), ['rattle_buzz']), ('combined', ['rattle_buzz']))

    def test_anomaly_once_per_session(self):
        n = anomaly.AnomalyNotifier()
        self.assertEqual(n.decide(result(0, counted=True), []), (None, []))
        self.assertEqual(n.decide(result(10, counted=True, alarm_start=True), []), ('anomaly', []))
        self.assertEqual(n.decide(result(50, counted=True, alarm_start=True), []), (None, []))

    def test_event_without_knn_count_is_not_combined(self):
        n = anomaly.AnomalyNotifier()
        self.assertEqual(n.decide(result(0), ['coin_hits']), (None, []))


class MessageTests(unittest.TestCase):
    def setUp(self):
        with patch.dict('os.environ', {'OPENAI_API_KEY': ''}):
            self.adviser = server.Adviser()

    def test_combined_message_merges_symptoms(self):
        facts = [self.adviser.knowledge['coin_hits']]
        m = anomaly.combined_message(result(0, counted=True), facts, self.adviser.guide)
        self.assertEqual(m['title'], '금속 충돌음 + 평소와 다른 소리')
        self.assertIn('정상 허용선의 1.40배', m['message'])
        self.assertIn('\n\n지금 할 일\n①', m['message'])
        self.assertIn('\n③', m['message'])
        self.assertEqual(m['reference_coverage'], 'direct')

    def test_general_only_sound_does_not_claim_cause(self):
        facts = [self.adviser.knowledge['bearing_wear']]
        m = anomaly.combined_message(result(0, counted=True), facts, self.adviser.guide)
        self.assertEqual(m['reference_coverage'], 'general_only')
        self.assertIn('소리만으로 원인을 판단하기 어려워요', m['message'])
        self.assertNotIn('베어링', m['message'])

    def test_repeat_message(self):
        m = anomaly.repeat_message({'level': '고장 의심 (반복) · 861Hz 반복'})
        self.assertIn('서비스센터', m['message'])
        self.assertIn('삐', m['message'])


class ServerFlowTests(unittest.TestCase):
    def setUp(self):
        isolation = patch.dict('os.environ', {'DATABASE_URL': '', 'NTFY_TOPIC': '', 'OPENAI_API_KEY': '',
                                               'EVENT_ALERT_POLICY': 'immediate'})   # these tests cover k-NN flow
        isolation.start()
        self.addCleanup(isolation.stop)

    def test_event_immediate_knn_once_on_explicit_end(self):
        session = FakeSession({1: {'counted': True}, 2: {'counted': True, 'alarm_start': True}})
        push = AsyncMock(return_value={'status': 'not_configured'})
        with patch('server.Detector') as detector, patch('server.AnomalyDetector', return_value=fake_detector(session)), patch('server.push_notification', push):
            detector.return_value.analyze.side_effect = analyzed([[], [coin()], [], []])
            with TestClient(server.app) as client:
                with client.websocket_connect('/ws/audio') as ws:
                    ws.receive_json()
                    for k in range(4):
                        ws.send_bytes(bytes(320000))
                        self.assertEqual(ws.receive_json()['type'], 'detection')
                        if k == 1: self.assertEqual(ws.receive_json()['kind'], 'event')
                    self.assertEqual(push.await_count, 1)
                    ws.send_json({'type': 'end'})
                    done = ws.receive_json()
                    self.assertEqual(done['type'], 'session_ended')
                    self.assertTrue(done['anomaly_summary']['completed'])
            self.assertEqual(push.await_count, 2)
            self.assertFalse(session.record_history)

    def test_disconnect_does_not_send_knn_notification(self):
        session = FakeSession({1: {'counted': True}, 2: {'counted': True, 'alarm_start': True}})
        push = AsyncMock(return_value={'status': 'not_configured'})
        with patch('server.Detector') as detector, patch('server.AnomalyDetector', return_value=fake_detector(session)), patch('server.push_notification', push):
            detector.return_value.analyze.return_value = ([], np.zeros((250, 9)))
            with TestClient(server.app) as client:
                with client.websocket_connect('/ws/audio') as ws:
                    ws.receive_json()
                    for _ in range(4):
                        ws.send_bytes(bytes(320000)); ws.receive_json()
            push.assert_not_awaited()
            self.assertFalse(session.record_history)

    def test_clean_completed_wash_does_not_push(self):
        session = FakeSession({})
        push = AsyncMock(return_value={'status': 'not_configured'})
        with patch('server.Detector') as detector, patch('server.AnomalyDetector', return_value=fake_detector(session)), patch('server.push_notification', push):
            detector.return_value.analyze.return_value = ([], np.zeros((250, 9)))
            with TestClient(server.app) as client:
                with client.websocket_connect('/ws/audio') as ws:
                    ws.receive_json()
                    ws.send_bytes(bytes(320000)); ws.receive_json()
                    ws.send_json({'type': 'end'})
                    self.assertEqual(ws.receive_json()['type'], 'session_ended')
            push.assert_not_awaited()

    def test_invalid_identity_rejected(self):
        from starlette.websockets import WebSocketDisconnect
        with patch('server.Detector'):
            with TestClient(server.app) as client:
                for value in ['invalid', '11111111-1111-1111-1111-111111111111']:
                    with self.assertRaises(WebSocketDisconnect) as caught:
                        with client.websocket_connect('/ws/audio?device_id=' + value) as ws:
                            ws.receive_json()
                    self.assertEqual(caught.exception.code, 1008)

    def test_end_discards_incomplete_window_without_inference(self):
        with patch.dict('os.environ', {'ANOMALY_ENABLED': '0'}), patch('server.Detector') as detector:
            with TestClient(server.app) as client:
                with client.websocket_connect('/ws/audio') as ws:
                    ws.receive_json()
                    ws.send_bytes(bytes(32000))
                    ws.send_json({'type': 'end'})
                    done = ws.receive_json()
                    self.assertEqual(done['processed_seconds'], 0)
                    self.assertEqual(done['discarded_bytes'], 32000)
            detector.return_value.analyze.assert_not_called()

    def test_invalid_end_is_not_completion(self):
        session = FakeSession({})
        push = AsyncMock(return_value={'status': 'not_configured'})
        with patch('server.Detector'), patch('server.AnomalyDetector', return_value=fake_detector(session)), patch('server.push_notification', push):
            with TestClient(server.app) as client:
                with client.websocket_connect('/ws/audio') as ws:
                    ws.receive_json()
                    ws.send_json({'type': 'end', 'unexpected': True})
                    self.assertEqual(ws.receive()['code'], 1008)
            push.assert_not_awaited()

    def test_disabled_check_keeps_event_detection(self):
        with patch.dict('os.environ', {'ANOMALY_ENABLED': '0'}), patch('server.Detector') as detector:
            detector.return_value.analyze.return_value = ([], np.zeros((250, 9)))
            with TestClient(server.app) as client:
                self.assertIsNone(client.get('/health').json()['anomaly_model'])
                with client.websocket_connect('/ws/audio') as ws:
                    ws.receive_json(); ws.send_bytes(bytes(320000))
                    self.assertEqual(ws.receive_json()['type'], 'detection')


@unittest.skipUnless(anomaly.setting('ANOMALY_MODEL').is_file(), '정상 범위 판정기 파일이 없음 (becken_정상범위_이탈_판정기/outputs/model)')
class RealModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.env = patch.dict('os.environ', {'ANOMALY_HISTORY': str(Path(cls.tmp.name) / 'history.json')})
        cls.env.start()
        import detector as server_detector
        cls.server_detector = server_detector
        cls.det = anomaly.AnomalyDetector()

    @classmethod
    def tearDownClass(cls):
        cls.env.stop()
        cls.tmp.cleanup()

    def test_agent_import_does_not_replace_server_detector(self):
        import detector
        self.assertIs(detector, self.server_detector)
        self.assertTrue(hasattr(detector, 'Detector'))

    def test_silence_is_not_judged_and_short_session_not_recorded(self):
        s = self.det.session()
        out = s.push(bytes(320000)) + s.push(bytes(320000)) + s.flush()
        self.assertEqual([r['stage'] for r in out], ['무음', '무음'])
        self.assertEqual([r['t_sec'] for r in out], [0, 10])
        summary = s.end('unit-test')
        self.assertEqual(summary['level'], '판정 없음 (소리 없음)')
        self.assertFalse(summary['recorded_in_history'])
        json.dumps(summary)


if __name__ == '__main__': unittest.main()
