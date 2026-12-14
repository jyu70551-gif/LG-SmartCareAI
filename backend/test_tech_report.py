"""기사 방문 전 리포트 연결부 테스트: 매뉴얼 행 파싱, 방문 결과 기록, KPI.

실행: cd backend && python -m unittest test_tech_report
"""
import json
import threading
import unittest
from datetime import datetime, timedelta, timezone
from http.client import HTTPConnection
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import tech_report
from case_store import Case, JsonCaseStore
from web_app import SmartCareServer

KST = timezone(timedelta(hours=9))


class ManualRows(unittest.TestCase):
    def test_items_split_questions_and_stop_at_next_code(self):
        body = ("배수 호스가 올려져 있나요? • 배수 호스를 내려주세요. 제품 내부가 얼어 있나요? • 관리하기를 참고하세요. "
                "• 계속되면 서비스센터에 문의하세요. dE1, dEz 세탁기 문을 완전히 닫지 않았나요? • 문을 닫으세요.")
        items = tech_report._items(body, "X PDF 40쪽")
        self.assertEqual([i["question"] for i in items], ["배수 호스가 올려져 있나요?", "제품 내부가 얼어 있나요?"])
        self.assertEqual(items[1]["instruction"], "관리하기를 참고하세요. 계속되면 서비스센터에 문의하세요.")
        self.assertEqual(items[0]["ref"], "X PDF 40쪽")

    def test_no_manual_means_no_official(self):
        self.assertIsNone(tech_report.official_for("F21WDU", "OE", Path("없는 경로/manuals.zip")))
        self.assertIsNone(tech_report.official_for(None, "OE"))


@unittest.skipUnless(tech_report.available(), "as_agent 폴더가 없음")
class VisitResult(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.store = JsonCaseStore(self.dir)
        self.server = SmartCareServer(("127.0.0.1", 0), store=self.store)
        self.worker = threading.Thread(target=self.server.serve_forever)
        self.worker.start()
        self.conn = HTTPConnection("127.0.0.1", self.server.server_port, timeout=60)

    def tearDown(self):
        self.conn.close()
        self.server.shutdown()
        self.worker.join()
        self.server.server_close()
        self.tmp.cleanup()

    def case(self, **over):
        base = dict(browser_id=str(uuid4()), device_id=str(uuid4()), model="F21WDU", error_code="PE",
                    status="service_submitted", symptoms=["물 받다가 PE가 떠요"],
                    service_request={"preferred_visit_at": "2026-12-03T10:00+09:00"})
        c = Case(**{**base, **over})
        self.store.save(c)
        return c

    def get(self, path):
        self.conn.request("GET", path)
        r = self.conn.getresponse()
        return r.status, r.read().decode("utf-8")

    def post(self, path, payload):
        self.conn.request("POST", path, json.dumps(payload), {"Content-Type": "application/json"})
        r = self.conn.getresponse()
        return r.status, json.loads(r.read())

    def test_record_visit_then_next_report_uses_it(self):
        first = self.case()
        status, page = self.get(f"/tech/{first.case_id}")
        self.assertEqual(status, 200)
        self.assertIn("id='visit'", page)
        self.assertIn("value='level_sensor'", page)

        path = f"/tech/{first.case_id}/result"
        for bad, message in [({}, "원인"), ({"cause_id": "other"}, "기타"),
                             ({"cause_id": "level_sensor", "parts_replaced": ["NOT_A_PART"]}, "부품"),
                             ({"cause_id": "level_sensor", "reproduced": "yes", "outcome": "done"}, "결과"),
                             ({"cause_id": "level_sensor", "reproduced": "yes", "outcome": "fixed", "note": "x" * 501}, "메모")]:
            with self.subTest(bad=bad):
                status, body = self.post(path, bad)
                self.assertEqual(status, 400)
                self.assertIn(message, body["error"])
        status, body = self.post(path, {"cause_id": "level_sensor", "parts_replaced": ["PRESSURE_SENSOR"],
                                        "reproduced": "yes", "outcome": "fixed", "note": "센서 값 튐 확인"})
        self.assertEqual(status, 200)
        self.assertEqual(body["visit"]["parts_replaced_names"], ["수위센서(압력센서)"])
        self.assertTrue((self.dir / "visits" / f"{first.case_id}.json").exists())
        _, page = self.get(f"/tech/{first.case_id}")
        self.assertIn("저장된 기록", page)

        # 같은 기기에서 2주 뒤 재발: 지난 방문 결과가 이력·원인 순위에 반영된다.
        created = (datetime.now(KST) + timedelta(days=14)).isoformat()
        second = self.case(browser_id=first.browser_id, device_id=first.device_id, created_at=created,
                           device_history=[{"case_id": first.case_id, "created_at": first.created_at, "error_code": "PE",
                                            "symptoms": first.symptoms, "status": "service_submitted"}])
        _, page = self.get(f"/tech/{second.case_id}")
        self.assertIn("수리 완료(수위센서(압력센서)) 후 재발", page)
        report = tech_report._report(self.store.load(second.case_id), self.dir)
        self.assertIn("에어호스", report["summary"]["top_cause"])

        k = tech_report.visit_kpis(self.dir)
        self.assertEqual((k["visits"], k["first_visit_fix_rate"], k["revisit_30d_rate"]), (1, 100.0, 100.0))
        status, page = self.get("/tech/kpi")
        self.assertEqual(status, 200)
        self.assertIn("100.0%", page)

    def test_sound_alert_booking_opens_uc2_report(self):
        # 소리 알림 챗봇의 방문 예약 요청이 상담 앱 A/S 접수로 들어오면 같은 /tech/ 주소에서 UC2 리포트가 열린다.
        sound_report, crosscheck = tech_report._uc2()
        import sound_service
        sessions, device = sound_report.SCENARIOS["unbalance"]()
        cross = crosscheck.check(sessions, device)
        ctx = {"entry": "sound_alert", "model": device["model"], "sound_session_ids": [s["session"]["id"] for s in sessions],
               "device_id": device["device_id"], "symptoms": ["자동 소리 감지: 쏠림 충격음 9회 (탈수 단계)"],
               "report_details": {"symptom_category": "소음·진동"}, "opening": "쏠림 충격음이 감지됐어요.",
               "triage": {"level": cross["level"], "reason": cross["reason"], "thinq": ["UE 에러"]}}
        visit_at = (datetime.now(KST) + timedelta(days=2)).strftime("%Y-%m-%dT14:00")
        case = sound_service.create_case(self.store, ctx, {"preferred_visit_at": visit_at, "callback_phone": "010-1234-5678"}, "unbalance")
        status, page = self.get(f"/tech/{case.case_id}")
        self.assertEqual(status, 200)
        for text in ("소리와 ThinQ 기록이 같은 증상을 가리킵니다.", "소리 감지 기록", "010-1234-5678", "id='visit'"):
            self.assertIn(text, page)
        status, body = self.post(f"/tech/{case.case_id}/result", {"cause_id": "damper", "parts_replaced": ["DAMPER"],
                                                                  "reproduced": "yes", "outcome": "fixed"})
        self.assertEqual(status, 200)
        with self.assertRaises(ValueError):
            sound_service.create_case(self.store, {**ctx, "entry": "chat"}, {"preferred_visit_at": visit_at}, "unbalance")

    def test_audio_analysis_survives_saved_case_without_thinq_device(self):
        analysis = {"model": "representative_joint_v1", "window_representatives": [
                    {"start_s": 0, "end_s": 10, "label": "coin_hits", "score": 0.9}],
                    "stages": [{"label": "wash"}], "decisions": [{"label": "coin_hits", "count": 3, "passed": True}]}
        sessions = [{"session": {"id": "live-audio-sim", "created_at": datetime.now(timezone.utc).isoformat()},
                     "_synthetic": True, "sound_analysis": analysis, "notifications": [], "customer_checks": [],
                     "support_summary": {"facts": {"groups": [{"label": "coin_hits", "repeat_count": 3,
                         "stages": [], "representative_clips": []}]}}}]
        case = self.case(sound_alert={"sessions": sessions, "device_id": None}, model=None)
        status, page = self.get(f"/tech/{case.case_id}")
        self.assertEqual(status, 200)
        self.assertIn("이상 소음 분석", page)
        self.assertIn("0~10초", page)
        self.assertNotIn("최대 회전", page)
        self.assertNotIn("주간 탈수 진동", page)

    def test_only_submitted_cases_and_valid_ids(self):
        draft = self.case(status="collecting_report")
        status, body = self.post(f"/tech/{draft.case_id}/result", {"cause_id": "other", "cause_text": "x",
                                                                   "reproduced": "na", "outcome": "no_fault"})
        self.assertEqual(status, 400)
        self.assertIn("A/S 접수된 상담만", body["error"])
        status, _ = self.post(f"/tech/{uuid4()}/result", {})
        self.assertEqual(status, 404)
        status, _ = self.post("/tech/../x/result", {})
        self.assertEqual(status, 404)


if __name__ == "__main__":
    unittest.main()
