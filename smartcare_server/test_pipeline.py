import unittest
import asyncio
from pydantic import ValidationError
from unittest.mock import AsyncMock, patch
from fastapi.testclient import TestClient
import server

def event(label='coin_hits', normal=False):
    return dict(label=label, normal=normal, onset=1, offset=3, score=.9)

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
        self.assertTrue(gate.allow(event(), 300))
        self.assertTrue(gate.allow(event('rattle_buzz'), 300))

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
        adviser.client.responses.create = AsyncMock(return_value=MagicMock(output_text='동작 단계는 미확인입니다.'))
        facts = {'groups': [], 'customer_check_count': 0}
        result = asyncio.run(adviser.summarize_support(facts))
        self.assertEqual(result['source'], 'llm')
        args = adviser.client.responses.create.call_args.kwargs
        self.assertIn('동작 단계 미확인', args['instructions'])
        self.assertNotIn('input_audio', args['input'])

    def test_stream_buffers_detects_and_notifies(self):
        with patch.dict('os.environ', {'NTFY_TOPIC': ''}), patch('server.Detector') as detector, patch('server.Adviser') as adviser:
            detector.return_value.detect.return_value = [event('door_lock', True), event()]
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
                self.assertEqual(detector.return_value.detect.call_count, 2)
                adviser.return_value.explain.assert_awaited_once()

    def test_bad_packet(self):
        with patch('server.Detector'), patch('server.Adviser') as adviser:
            adviser.return_value.client = None
            with TestClient(server.app) as client:
                with client.websocket_connect('/ws/audio') as ws:
                    ws.receive_json(); ws.send_bytes(b'x')
                    self.assertEqual(ws.receive()['code'], 1009)

    def test_phase_failure_does_not_stop_sound_detection(self):
        from unittest.mock import MagicMock
        with patch('server.Detector') as detector, patch('server.Adviser') as adviser:
            detector.return_value.detect.return_value = []
            adviser.return_value.client = None
            with TestClient(server.app) as client:
                server.app.state.stage_detector = MagicMock(version='test-failed-phase')
                server.app.state.stage_detector.detect.side_effect = RuntimeError('test failure')
                with self.assertLogs('smartcare', level='ERROR'):
                    with client.websocket_connect('/ws/audio') as ws:
                        ws.receive_json(); ws.send_bytes(bytes(320000))
                        result = ws.receive_json()
                self.assertEqual(result['type'], 'detection')
                self.assertEqual(result['stage']['stage_estimate'], 'unknown')
                self.assertEqual(result['stage']['stage_model_version'], 'test-failed-phase')
                detector.return_value.detect.assert_called_once()

if __name__ == '__main__': unittest.main()
