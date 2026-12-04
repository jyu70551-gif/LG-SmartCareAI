"""UC1 고객 리포트 페이지 (customer_page.py, GET /api/cases/<id>/customer-page)."""
import html
import re
import threading
import unittest
from http.client import HTTPConnection
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import customer_page
from case_store import Case, JsonCaseStore
from reports import customer_report
from web_app import SmartCareServer

BANNED = ["쪽", "p.", "superseded", "skipped", "not_attempted", "미시도", "건너뜀", "증상 수정으로 중단", "[수정 전]",
          "부품", "재고", "견적", "pending_integration", "service_submitted", "display_code_status"]


def _case(status, browser="b"):
    case = Case(model="TR14WK1", category="washer", browser_id=browser, error_code="OE", status=status,
                service_detail="물이 안 빠져요", report_details={"cycle_stage": "탈수", "frequency": "사용할 때마다"})
    case.actions = [
        {"instruction": "배수 호스를 내리세요.", "result": "unresolved", "symptom_revision": 0},
        {"instruction": "예전 조치", "result": "resolved", "symptom_revision": -1},
        {"instruction": "건너뛴 조치", "result": "skipped", "symptom_revision": 0},
    ]
    if status == "service_submitted":
        case.service_request = {"preferred_visit_at": "2099-01-05T10:00:00+09:00", "submitted_at": "2099-01-01T09:00:00+09:00"}
    return case


def _text(page):
    return html.unescape(re.sub(r"<style.*?</style>|<[^>]+>", " ", page, flags=re.S))


class CustomerPageTest(unittest.TestCase):
    def test_plain_language_by_status(self):
        heads = {"resolved": "직접 해결하셨어요", "service_submitted": "기사 방문을 요청하셨어요", "service_declined": "상담을 마쳤어요"}
        for status, head in heads.items():
            case = _case(status)
            report = customer_report(case)
            report["manual_references"] = ["TR14WK1 36쪽"]  # 있어도 고객 페이지에는 나오지 않아야 함
            text = _text(customer_page.render(report))
            self.assertIn(head, text)
            self.assertIn("'OE' 표시", text)
            self.assertIn("물이 제대로 빠지지 않을 때 나타나요", text)
            self.assertIn("해결되지 않았어요", text)
            self.assertNotIn("예전 조치", text)
            self.assertNotIn("건너뛴 조치", text)
            self.assertNotIn(case.case_id, text)  # 긴 상담 번호(UUID)는 안 보임
            for word in BANNED:
                self.assertNotIn(word, text, f"{status}: {word}")
        booked = _text(customer_page.render(customer_report(_case("service_submitted"))))
        self.assertIn("1월 5일(월) 오전 10:00", booked)

    def test_page_is_owner_only_and_after_consultation(self):
        with TemporaryDirectory() as folder:
            store = JsonCaseStore(Path(folder))
            owner = str(uuid4())
            done, ongoing = _case("resolved", owner), _case("checking_condition", owner)
            store.save(done)
            store.save(ongoing)
            with SmartCareServer(("127.0.0.1", 0), store=store) as server:
                worker = threading.Thread(target=server.serve_forever)
                worker.start()
                try:
                    def get(case_id, browser):
                        conn = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
                        conn.request("GET", f"/api/cases/{case_id}/customer-page", headers={"X-SmartCare-Browser": browser})
                        response = conn.getresponse()
                        body = response.read().decode("utf-8")
                        conn.close()
                        return response.status, response.getheader("Content-Type"), body

                    status, kind, body = get(done.case_id, owner)
                    self.assertEqual(status, 200)
                    self.assertTrue(kind.startswith("text/html"))
                    self.assertIn("우리 집 세탁기 상담 리포트", body)
                    self.assertEqual(get(done.case_id, str(uuid4()))[0], 404)  # 다른 브라우저
                    self.assertEqual(get(ongoing.case_id, owner)[0], 404)  # 상담 중
                finally:
                    server.shutdown()
                    worker.join()


if __name__ == "__main__":
    unittest.main()
