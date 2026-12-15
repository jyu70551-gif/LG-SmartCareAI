"""Self-care must work without a local manual archive or a live OpenAI call."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from agent import SelfCareAgent
from reports import customer_report


class GuidedCheckTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.archive = Path(tmp.name) / "manuals" / "missing.zip"

    def start(self, kind=None, model=None, mode="hybrid"):
        agent = SelfCareAgent(self.archive, model=model, web=True)
        agent.case.washer_type = kind
        agent.case.guidance_mode = mode
        agent.start()
        return agent

    def symptoms(self, agent, detail, category="소음·진동", stage="탈수"):
        agent.handle("코드 없음")
        agent.case.service_detail = detail
        agent.case.report_details = {"symptom_category": category, "cycle_stage": stage}
        agent.report_saved()

    def test_no_code_spin_progress_and_resolve(self):
        agent = self.start(model="TR14WK1")
        self.symptoms(agent, "쿵쿵거려요")
        self.assertEqual(agent.selfcare_card()["index"], 1)
        self.assertIn("세탁물", agent.selfcare_card()["title"])
        agent.handle("네")
        self.assertEqual(agent.selfcare_card()["index"], 1)
        agent.handle("해봤지만 안 돼요")
        self.assertEqual(agent.selfcare_card()["index"], 2)
        agent.handle("네")
        agent.handle("해결됐어요")
        self.assertIsNone(agent.selfcare_card())
        self.assertEqual(agent.case.status, "resolved")
        self.assertIsNone(agent.case.error_code)
        self.assertIsNone(agent.case.service_request)
        self.assertEqual([a["result"] for a in customer_report(agent.case)["actions"]], ["unresolved", "resolved"])

    def test_direct_code_and_manual_only(self):
        for kind, code in [("front_loader", "IE"), ("top_loader", "UE"),
                           ("mini_washer", "OE"), ("wash_tower", "UE")]:
            with self.subTest(kind=kind):
                agent = self.start(kind)
                agent.handle(code)
                self.assertEqual(agent.case.status, "checking_condition")
                self.assertTrue(agent.selfcare_card()["source"]["source_url"].startswith("https://www.lge.co.kr/support/"))
                agent.handle("네")
                agent.handle("해결됐어요")
                self.assertEqual(agent.case.status, "resolved")
        agent = self.start("front_loader", mode="manual_only")
        self.symptoms(agent, "탈수 시 쿵쿵 소리가 나요")
        self.assertFalse(agent.more_checks())
        self.assertIsNone(agent.selfcare_card())

    def test_safety_bypasses_offline_and_topic_selection(self):
        during_action = self.start("top_loader")
        during_action.handle("OE")
        during_action.handle("네")
        self.assertIn("사용을 중지", during_action.handle("타는 냄새가 나요. 다시 알려주세요"))
        self.assertEqual(during_action.case.service_reason, "safety_concern")
        self.assertIsNone(during_action.selfcare_card())
        for detail, category in [("탄내와 소음", "소음·진동"), ("쿵쿵거려요", "누수"),
                                 ("물이 새요", "급수·배수 이상")]:
            agent = self.start("front_loader")
            self.symptoms(agent, detail, category)
            self.assertEqual(agent.case.service_reason, "safety_concern")
            self.assertFalse(agent.more_checks())
            self.assertIsNone(agent.selfcare_card())

    def test_match_by_customer_choice_and_finish_without_booking(self):
        agent = self.start("front_loader")
        self.symptoms(agent, "잘 모르겠어요", "", "모름")
        self.assertIn("OBJECT", agent.more_checks())
        agent.handle("달그락 소리")
        self.assertIn("동전", agent.selfcare_card()["question"])
        agent.handle("아니요")
        self.assertFalse(agent.case.actions)
        agent.handle("여기서 상담 끝내기")
        self.assertEqual(agent.case.status, "service_declined")
        self.assertIsNone(agent.case.service_consent_at)

    def test_no_cross_product_or_unrelated_code(self):
        for kind, code in [("unknown", "UE"), ("mini_washer", "UE"), ("front_loader", "FE")]:
            agent = self.start(kind)
            agent.handle(code)
            agent.case.service_detail = "쿵쿵거려요"
            agent.report_saved()
            self.assertIsNone(agent.selfcare_card())
            self.assertFalse(agent.more_checks())
