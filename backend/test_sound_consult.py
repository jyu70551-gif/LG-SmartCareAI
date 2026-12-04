"""하나의 챗봇: 소리 알림 → 상담 앱 소리 알림 상담 → A/S 접수 → 고객·기사 리포트 (sound_consult.py)."""
import json
import os
import threading
import unittest
from datetime import datetime, timedelta
from http.client import HTTPConnection
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock
from uuid import uuid4

import sound_consult
import tech_report
from case_store import JsonCaseStore
from web_app import KST, SmartCareServer


def _alert(scenario="coin"):
    """as_agent 시나리오로 만든 알림 1건 (진단 서버 /api/sound-context 응답과 같은 모양)."""
    sound_report, crosscheck = tech_report._uc2()
    sessions, device = sound_report.SCENARIOS[scenario]()
    ctx = sound_consult.sound_chat().chat_context(sessions, device, crosscheck.check(sessions, device))
    return {"ctx": ctx, "sessions": sessions, "device": device}


@unittest.skipUnless(tech_report.available(), "as_agent 폴더가 없음")
class SoundConsultTest(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory()
        self.store = JsonCaseStore(Path(self.folder.name))
        self.server = SmartCareServer(("127.0.0.1", 0), store=self.store)
        self.worker = threading.Thread(target=self.server.serve_forever)
        self.worker.start()
        self.browser = str(uuid4())
        env = mock.patch.dict(os.environ, {"OPENAI_API_KEY": ""})  # 규칙 답변으로 확인
        env.start()
        self.addCleanup(env.stop)

    def tearDown(self):
        self.server.shutdown()
        self.worker.join()
        self.server.server_close()
        self.folder.cleanup()

    def call(self, method, path, payload=None, browser=None):
        conn = HTTPConnection("127.0.0.1", self.server.server_port, timeout=10)
        headers = {"X-SmartCare-Browser": browser or self.browser}
        if payload is not None:
            headers["Content-Type"] = "application/json"
        conn.request(method, path, json.dumps(payload) if payload is not None else None, headers)
        response = conn.getresponse()
        body = response.read().decode("utf-8")
        conn.close()
        return response.status, body

    def post(self, path, payload):
        status, body = self.call("POST", path, payload)
        return status, json.loads(body)

    def test_alert_to_booking_in_one_chatbot(self):
        alert = _alert("coin")
        with mock.patch.object(sound_consult, "fetch_alert", return_value=alert) as fetch:
            status, started = self.post("/api/cases/sound", {"sound": "live-120000-coin"})
        fetch.assert_called_once_with("live-120000-coin")
        self.assertEqual(status, 200)
        self.assertEqual(started["status"], "sound_consult")
        self.assertEqual(started["message"], alert["ctx"]["opening"])
        self.assertEqual(started["choices"], [q["q"] for q in alert["ctx"]["suggested_questions"]])
        self.assertEqual(started["customer_report"]["status"], "sound_consult")  # 예약 전에도 고객 리포트
        root = "/api/cases/" + started["case_id"]

        first = alert["ctx"]["suggested_questions"][0]
        _, reply = self.post(root + "/message", {"text": first["q"]})
        self.assertEqual(reply["status"], "sound_consult")
        self.assertEqual(reply["message"], first["answer"])  # 키 없음 → 규칙 답변
        self.assertEqual(self.post(root + "/message", {"text": "가" * 301})[0], 400)

        page_status, page = self.call("GET", root + "/customer-page")
        self.assertEqual(page_status, 200)
        self.assertIn("우리 집 세탁기 소리 안내", page)
        self.assertIn("방문 점검이 필요하면", page)

        service = next(q["q"] for q in alert["ctx"]["suggested_questions"] if q["intent"] == "service")
        _, requested = self.post(root + "/message", {"text": service})
        self.assertEqual(requested["status"], "service_requested")
        visit = (datetime.now(KST) + timedelta(days=2)).date().isoformat()
        _, booked = self.post(root + "/schedule", {"date": visit, "time": "10:00", "phone": ""})
        self.assertEqual(booked["status"], "service_submitted")

        case = self.store.load(started["case_id"])
        self.assertEqual(case.service_reason, "sound_alert_" + alert["ctx"]["triage"]["level"])
        self.assertEqual(case.sound_alert["alert_id"], "live-120000-coin")
        self.assertTrue(case.sound_alert["sessions"])
        page_status, page = self.call("GET", root + "/customer-page")
        self.assertIn("방문 예약 요청이 접수됐어요", page)
        self.assertNotIn("연락처", page)  # 번호를 적지 않으면 줄을 뺀다
        tech_status, tech = self.call("GET", "/tech/" + started["case_id"])
        self.assertEqual(tech_status, 200)
        self.assertIn("소리 감지 기록", tech)

    def test_hazard_and_owner(self):
        with mock.patch.object(sound_consult, "fetch_alert", return_value=_alert("unbalance")):
            _, started = self.post("/api/cases/sound", {"sound": "unbalance"})
        self.assertNotIn("persists", json.dumps(started["report_fields"], ensure_ascii=False))  # 고객 화면엔 쉬운 말
        root = "/api/cases/" + started["case_id"]
        _, reply = self.post(root + "/message", {"text": "타는 냄새가 나요"})
        self.assertEqual(reply["status"], "service_offered")
        self.assertEqual(self.call("GET", root + "/customer-page", browser=str(uuid4()))[0], 404)

    def test_bad_alert_id_and_server_down(self):
        self.assertEqual(self.post("/api/cases/sound", {"sound": "../x"})[0], 400)
        with mock.patch.object(sound_consult, "SOUND_SERVER", "http://127.0.0.1:9"):
            status, body = self.post("/api/cases/sound", {"sound": "coin"})
        self.assertEqual(status, 400)
        self.assertIn("8770", body["error"])


if __name__ == "__main__":
    unittest.main()
