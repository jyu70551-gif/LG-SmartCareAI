import unittest
import asyncio
import numpy as np
from pydantic import ValidationError
from unittest.mock import AsyncMock, patch
from fastapi.testclient import TestClient
import server

def event(label='coin_hits', normal=False):
    return dict(label=label, normal=normal, onset=1, offset=3, score=.9)

def analyzed(windows):
    """Mock Detector.analyze side effects: event lists with silent frame probabilities."""
    return [(events, np.zeros((250, 9))) for events in windows]

class PipelineTests(unittest.TestCase):
    def setUp(self):
        isolation = patch.dict('os.environ', {'DATABASE_URL': '', 'ANOMALY_ENABLED': '0'})
        isolation.start()
        self.addCleanup(isolation.stop)

    def test_dashboard_serves_page_and_local_assets(self):
        with TestClient(server.app) as client:
            page = client.get('/')
            self.assertEqual(page.status_code, 200)
            self.assertIn('text/html', page.headers['content-type'])
            self.assertIn('세탁 소리 케어 이력', page.text)
            self.assertEqual(client.get('/ui/app.js').status_code, 200)
            self.assertEqual(client.get('/ui/styles.css').status_code, 200)
            self.assertEqual(client.get('/ui/best.pt').status_code, 404)

    def test_llm_uses_requested_model_and_lg_reference(self):
        from unittest.mock import MagicMock
        with patch.dict('os.environ', {'OPENAI_API_KEY': '', 'OPENAI_MODEL': 'gpt-5.6-terra'}):
            adviser = server.Adviser()
            adviser.client = MagicMock()
            adviser.client.responses.create = AsyncMock(return_value=MagicMock(output_text='{"cause":"동전 등이 통에 닿았을 수 있어요.","action":"통 안의 이물을 확인해 주세요."}'))
            result = asyncio.run(adviser.explain(event()))
            args = adviser.client.responses.create.call_args.kwargs
        self.assertEqual(args['model'], 'gpt-5.6-terra')
        self.assertIn('세탁통 접촉', args['input'])
        self.assertEqual(result['source'], 'llm')
        self.assertEqual(result['reference_coverage'], 'direct')
        self.assertIn('lge.co.kr', result['reference_url'])
        self.assertEqual(result['title'], '금속 충돌음 감지')
        self.assertIn('\n\n지금 할 일\n①', result['message'])
        self.assertIn('\n②', result['message'])

    def test_bearing_fallback_does_not_claim_component_failure(self):
        with patch.dict('os.environ', {'OPENAI_API_KEY': ''}):
            result = asyncio.run(server.Adviser().explain(event('bearing_wear')))
        self.assertEqual(result['reference_coverage'], 'general_only')
        self.assertNotIn('베어링', result['message'])

    def test_push_json_and_provider_ack(self):
        from unittest.mock import MagicMock
        with patch.dict('os.environ', {'NTFY_TOPIC': 'unit-test', 'NTFY_SERVER': 'https://ntfy.sh'}):
            with patch('httpx.AsyncClient') as factory:
                client = factory.return_value.__aenter__.return_value
                response = MagicMock()
                client.post = AsyncMock(return_value=response)
                result = asyncio.run(server.push_notification('확인해 주세요'))
                self.assertEqual(result['status'], 'accepted_by_provider')
                self.assertEqual(client.post.call_args.kwargs['json']['topic'], 'unit-test')
                self.assertEqual(client.post.call_args.kwargs['json']['message'], '확인해 주세요')
                response.raise_for_status.assert_called_once()

    def test_adviser_without_key_uses_reference(self):
        with patch.dict('os.environ', {'OPENAI_API_KEY': ''}):
            result = asyncio.run(server.Adviser().explain(event()))
        self.assertEqual(result['source'], 'rule')
        self.assertEqual(result['reason'], 'llm_not_configured')

    def test_gate(self):
        gate = server.AlertGate()
        self.assertFalse(gate.allow(event('door_lock', True), 0))
        self.assertTrue(gate.allow(event(), 0))
        self.assertFalse(gate.allow(event(), 10))
        self.assertFalse(gate.allow(event(), 300))
        self.assertFalse(gate.allow(event(), 4800))
        self.assertTrue(gate.allow(event('rattle_buzz'), 300))
        self.assertTrue(server.AlertGate().allow(event(), 0))

    def test_stage_predictions_require_provenance(self):
        with self.assertRaises(ValidationError):
            server.CaptureContext(type='context', stage_estimate='spin')
        with self.assertRaises(ValidationError):
            server.CaptureContext(type='context', stage_estimate='spin', stage_source='model', stage_confidence=.9)
        with self.assertRaises(ValidationError):
            server.CaptureContext(type='context', capture_started_at='2026-11-27T08:00:00')
        value = server.CaptureContext(type='context')
        self.assertEqual(value.stage_estimate, 'unknown')
        self.assertIsNone(value.stage_confidence)

    def test_support_summary_uses_only_structured_facts(self):
        from unittest.mock import MagicMock
        with patch.dict('os.environ', {'OPENAI_API_KEY': ''}):
            adviser = server.Adviser()
        adviser.client = MagicMock()
        adviser.client.responses.create = AsyncMock(return_value=MagicMock(output_text='기록된 소음을 확인해 주세요.'))
        facts = {'groups': [{'sound': '금속 충돌음', 'repeat_count': 1,
            'first_audio_s': 1., 'last_audio_s': 2., 'stages': [{'stage': 'spin'}]}],
            'customer_check_count': 0}
        result = asyncio.run(adviser.summarize_support(facts))
        self.assertEqual(result['source'], 'llm')
        args = adviser.client.responses.create.call_args.kwargs
        self.assertIn('동작 단계는 요약에 언급하지 마세요', args['instructions'])
        self.assertNotIn('stages', args['input'])
        self.assertNotIn('input_audio', args['input'])

    def test_stream_buffers_detects_and_notifies(self):
        with patch.dict('os.environ', {'NTFY_TOPIC': '', 'EVENT_ALERT_POLICY': 'immediate'}),              patch('server.Detector') as detector, patch('server.Adviser') as adviser:
            detector.return_value.analyze.return_value = ([event('door_lock', True), event()], np.zeros((250, 9)))
            adviser.return_value.client = None
            adviser.return_value.explain = AsyncMock(return_value={'message': '확인해 주세요', 'source': 'llm'})
            with TestClient(server.app) as client:
                with client.websocket_connect('/ws/audio') as ws:
                    self.assertEqual(ws.receive_json()['type'], 'session')
                    for _ in range(10): ws.send_bytes(bytes(32000))
                    self.assertEqual(ws.receive_json()['type'], 'detection')
                    self.assertEqual(ws.receive_json()['type'], 'notification')
                    for _ in range(10): ws.send_bytes(bytes(32000))
                    self.assertEqual(ws.receive_json()['type'], 'detection')
                self.assertEqual(detector.return_value.analyze.call_count, 2)
                adviser.return_value.explain.assert_awaited_once()

    def test_stream_waits_for_repeated_windows_before_notifying(self):
        from alert_policy import load_policy
        repeats = load_policy()['rules']['coin_hits']['repeats']
        probs = np.zeros((250, 9)); probs[:, 3] = 1.0                       # coin_hits strong for the whole window
        with patch.dict('os.environ', {'NTFY_TOPIC': ''}), patch('server.Detector') as detector, patch('server.Adviser') as adviser:
            detector.return_value.analyze.return_value = ([event()], probs)
            adviser.return_value.client = None
            adviser.return_value.explain = AsyncMock(return_value={'message': '확인해 주세요', 'source': 'llm'})
            with TestClient(server.app) as client:
                self.assertEqual(client.get('/health').json()['event_alert_policy']['mode'], 'wash-repeat')
                with client.websocket_connect('/ws/audio') as ws:
                    ws.receive_json()
                    for window in range(repeats + 1):
                        ws.send_bytes(bytes(320000))
                        self.assertEqual(ws.receive_json()['type'], 'detection')
                        if window == repeats - 1:
                            self.assertEqual(ws.receive_json()['type'], 'notification')
                adviser.return_value.explain.assert_awaited_once()

    def test_stream_does_not_notify_isolated_detection(self):
        probs = np.zeros((250, 9)); probs[:, 3] = 1.0
        with patch.dict('os.environ', {'NTFY_TOPIC': ''}), patch('server.Detector') as detector, patch('server.Adviser') as adviser:
            detector.return_value.analyze.side_effect = [([event()], probs), ([], np.zeros((250, 9)))]
            adviser.return_value.client = None
            adviser.return_value.explain = AsyncMock()
            with TestClient(server.app) as client:
                with client.websocket_connect('/ws/audio') as ws:
                    ws.receive_json()
                    for _ in range(2):
                        ws.send_bytes(bytes(320000))
                        self.assertEqual(ws.receive_json()['type'], 'detection')
                adviser.return_value.explain.assert_not_awaited()

    def test_bad_packet(self):
        with patch('server.Detector'), patch('server.Adviser') as adviser:
            adviser.return_value.client = None
            with TestClient(server.app) as client:
                with client.websocket_connect('/ws/audio') as ws:
                    ws.receive_json(); ws.send_bytes(b'x')
                    self.assertEqual(ws.receive()['code'], 1009)

    def test_stream_does_not_load_or_run_phase_model(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        phase_model = Mock()
        with patch.dict('os.environ', {'STAGE_MODEL_ENABLED': '1'}), \
             patch.dict('sys.modules', {'stage_detector': SimpleNamespace(StageDetector=phase_model)}), \
             patch('server.Detector') as detector, patch('server.Adviser') as adviser:
            detector.return_value.analyze.return_value = ([], np.zeros((250, 9)))
            adviser.return_value.client = None
            with TestClient(server.app) as client:
                self.assertIsNone(client.get('/health').json()['stage_model'])
                with client.websocket_connect('/ws/audio') as ws:
                    ws.receive_json(); ws.send_bytes(bytes(320000))
                    result = ws.receive_json()
                self.assertEqual(result['type'], 'detection')
                self.assertEqual(result['stage']['stage_estimate'], 'unknown')
                self.assertIsNone(result['stage']['stage_model_version'])
                phase_model.assert_not_called()
                detector.return_value.analyze.assert_called_once()

    def test_ce_stage_is_display_only_when_enabled(self):
        import numpy as np
        noise = (np.random.RandomState(0).randn(160000) * 3000).astype('<i2').tobytes()
        with patch.dict('os.environ', {'CE_STAGE_ENABLED': '1'}), \
             patch('server.Detector') as detector, patch('server.Adviser') as adviser:
            detector.return_value.analyze.return_value = ([], np.zeros((250, 9)))
            adviser.return_value.client = None
            with TestClient(server.app) as client:
                self.assertEqual(client.get('/health').json()['stage_model'], 'ce_stage_v1')
                with client.websocket_connect('/ws/audio') as ws:
                    ws.receive_json()
                    results = []
                    for _ in range(3):
                        ws.send_bytes(noise); results.append(ws.receive_json())
            got = [[(w['start_s'], w['final']) for w in r['stage_model']['windows']] for r in results]
            # 창 결과는 10초 뒤에 확정되고, 그 전에는 임시 결과로 다시 보낸다.
            self.assertEqual(got, [[(0, False)], [(0, True), (10, False)], [(10, True), (20, False)]])
            for w in results[2]['stage_model']['windows']:
                self.assertIn(w['label'], {'inlet', 'wash', 'soak', 'spin'})
            # 표시 전용: 클라이언트가 보낸 단계 맥락과 이벤트 검출은 그대로다.
            self.assertEqual(results[2]['stage']['stage_estimate'], 'unknown')
            self.assertEqual(detector.return_value.analyze.call_count, 3)

    def test_ce_stage_failure_keeps_event_detection(self):
        from unittest.mock import Mock
        stage = Mock()
        stage.config = {'model': 'ce_stage_v1'}
        stage.session.return_value.push.side_effect = RuntimeError('boom')
        with patch.dict('os.environ', {'CE_STAGE_ENABLED': '1'}), patch('ce_stage.CEStage', return_value=stage), \
             patch('server.Detector') as detector, patch('server.Adviser') as adviser:
            detector.return_value.analyze.return_value = ([], np.zeros((250, 9)))
            adviser.return_value.client = None
            with TestClient(server.app) as client:
                with client.websocket_connect('/ws/audio') as ws:
                    ws.receive_json()
                    ws.send_bytes(bytes(320000)); a = ws.receive_json()
                    ws.send_bytes(bytes(320000)); b = ws.receive_json()
            self.assertEqual(a['stage_model']['error'], 'stage_failed')
            self.assertNotIn('stage_model', b)
            self.assertEqual(detector.return_value.analyze.call_count, 2)
            stage.session.return_value.push.assert_called_once()

    def test_rule_summary_omits_legacy_phase_metadata(self):
        from support_summary import rule_summary
        text = rule_summary({'groups': [{'sound': '금속 충돌음', 'repeat_count': 1,
            'first_audio_s': 1., 'last_audio_s': 2., 'stages': [{'stage': 'spin'}]}],
            'customer_check_count': 0})
        self.assertIn('금속 충돌음', text)
        self.assertNotIn('동작 단계', text)
        self.assertNotIn('spin', text)

if __name__ == '__main__': unittest.main()
