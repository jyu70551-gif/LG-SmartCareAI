import json
import os
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

from agent import SelfCareAgent, referenced_actions
from case_store import JsonCaseStore
from cli import DEFAULT_ARCHIVE, local_search, openai_demo, run_chat
from llm import DemoTurn, generate_answer, rank_public_support
from manual_search import MANUALS, MANUAL_ALERTS, reviewed_alert_steps
from support_knowledge import TOP_LOADER_DISPLAY_CODES, official_code_reference


class LocalAgentTests(unittest.TestCase):
    def setUp(self):
        self.agent = SelfCareAgent(DEFAULT_ARCHIVE)
        self.agent.start()

    def test_display_buttons_include_meaning_and_a_check_without_model(self):
        for washer_type in ("front_loader", "top_loader", "wash_tower", "mini_washer", "wash_combo"):
            codes = TOP_LOADER_DISPLAY_CODES if washer_type == "top_loader" else MANUAL_ALERTS
            for code in codes:
                with self.subTest(washer_type=washer_type, code=code):
                    agent = SelfCareAgent(Path("unavailable-manuals.zip"), web=True)
                    agent.case.category, agent.case.washer_type = "washer", washer_type
                    agent.start()
                    answer = agent.handle(code)
                    self.assertTrue(answer.casefold().startswith(f"{code.casefold()} · "), answer)
                    if agent.case.status == "checking_condition":
                        answer = agent.handle("네")
                    if agent.case.status == "awaiting_action_result":
                        self.assertIn("자가조치", answer)
                    else:
                        self.assertEqual(agent.case.status, "collecting_report")
                        self.assertIn("먼저 안전하게 확인해 주세요", answer)
        agent = SelfCareAgent(Path("unavailable-manuals.zip"), web=True)
        agent.case.category, agent.case.washer_type = "washer", "front_loader"
        agent.start()
        self.assertIn("뜻을 확인하지 못했어요", agent.handle("X99"))
        self.assertEqual(agent.case.status, "collecting_report")

    def test_official_support_adds_no_code_spin_guidance_only_in_hybrid_mode(self):
        public_url = "https://www.lge.co.kr/support/solutions-20150465968160"
        rows = {"solutions-20150465968160_main": {"source_url": public_url, "product_type": "top_loader",
                                                 "content": "선반이나 수납장이 세탁기에 부딪치는지 확인합니다."}}
        with (patch.dict(os.environ, {"OPENAI_API_KEY": ""}),
              patch("support_knowledge.v6_for", return_value={}),
              patch("support_knowledge.knowledge_for", return_value=rows)):
            for mode, status in [("manual_only", "checking_condition"), ("hybrid", "checking_condition")]:
                agent = SelfCareAgent(DEFAULT_ARCHIVE, model="TR14WK1", web=True)
                agent.case.guidance_mode = mode
                agent.start()
                agent.handle("코드 없음")
                agent.case.service_detail = "탈수할 때 쿵쿵 소리가 나요."
                message = agent.report_saved()
                self.assertEqual(agent.case.status, status)
                if mode == "manual_only":
                    # 공개 도움말은 쓰지 않고, 이 모델 사용설명서의 '고장 신고 전 확인하기' 표만 쓴다.
                    self.assertNotIn(public_url, message)
                    self.assertIn("고장 신고 전 확인하기", message)
                if mode == "hybrid":
                    self.assertIn(public_url, message)
                    # 같은 공식 글(검토 완료)의 '빨랫감 쏠림' 확인이 먼저, 그다음 '주변 선반·수납장' 확인이다.
                    self.assertIn("빨랫감이 한쪽에 몰려 있나요?", message)
                    self.assertIn("선반이나 수납장", agent.handle("아니요"))
                    self.assertIn("가벼운 물건을 치워", agent.handle("네"))

    def test_v6_zip_supplies_new_type_specific_guidance_and_code_reference(self):
        source = "solutions-1779828"
        url = f"https://www.lge.co.kr/support/{source}"
        row = {"source_id": source, "source_url": url, "products": ["드럼세탁기"],
               "title": "[LG 드럼세탁기] IE 에러가 떠요", "content_status": "text",
               "content": "수도꼭지가 제대로 열려 있는지 먼저 확인해 주세요."}
        with TemporaryDirectory() as directory, patch.dict(os.environ, {"OPENAI_API_KEY": ""}):
            root = Path(directory)
            with ZipFile(root / "lg_smartcare_v6_full_results (1).zip", "w") as bundle:
                bundle.writestr("knowledge.json", json.dumps([row]))
            archive = root / "manuals" / "manuals.zip"
            agent = SelfCareAgent(archive, web=True)
            agent.case.washer_type = "front_loader"
            agent.start()
            agent.handle("코드 없음")
            agent.case.service_detail = "물이 안 들어와요."
            self.assertIn(url, agent.report_saved())
            self.assertIn("수도꼭지를 부드럽게 열어", agent.handle("네"))
            self.assertEqual(agent.case.actions[-1]["source"]["knowledge_version"], "v6")
            self.assertEqual(official_code_reference(archive, None, "IE", "front_loader"), url)
            self.assertIsNone(official_code_reference(archive, None, "IE", "top_loader"))

    def test_support_ranking_never_sends_unknown_candidates_or_accepts_invented_ids(self):
        with patch("llm.OpenAI") as client:
            create = client.return_value.__enter__.return_value.responses.create
            create.return_value = SimpleNamespace(status="completed", output_text='{"order":["fabricated","top_spin_contact"]}')
            order = rank_public_support("SPIN_NOISE", ("top_spin_contact", "private entered text", "top_fill_supply"))
            self.assertEqual(order, ["top_spin_contact"])
            request = create.call_args.kwargs
            self.assertFalse(request["store"])
            self.assertNotIn("private entered text", request["input"])
            self.assertNotIn("top_fill_supply", request["input"])

    def test_registered_models_find_only_their_own_pages(self):
        expected = {
            "T25OZ0": ("MFL71831239", [45, 46]),
            "TR14WK1": ("MFL71831208", [36, 37]),
            "TR13ML2": ("MFL71831210", [39, 40]),
            "TR16DV6": ("MFL71831233", [35, 36]),
        }
        for model, (document, pages) in expected.items():
            with self.subTest(model=model):
                actions = referenced_actions(DEFAULT_ARCHIVE, model)
                self.assertEqual([a["source"]["pdf_page"] for a in actions], pages)
                self.assertTrue(all(a["source"]["document_id"] == document for a in actions))
        answer = self.agent.handle("tr14wk1에서 OE가 떠요")
        self.assertIn("PDF 36쪽", answer)
        self.assertNotIn("내려주세요", answer)
        answer = self.agent.handle("네")
        self.assertIn("참고 원문", answer)
        self.assertNotIn("PDF 37쪽", answer)

    def test_ask_for_missing_model_and_remember_oe(self):
        self.assertIn("제품 라벨", self.agent.handle("OE 에러가 떠요"))
        self.assertIn("PDF 36쪽", self.agent.handle("TR14WK1이에요"))
        self.assertEqual(self.agent.case.error_code, "OE")
        self.assertEqual(self.agent.case.symptoms, ["OE 에러가 떠요"])

    def test_customer_cannot_find_model(self):
        self.agent.handle("OE 에러가 떠요")
        self.assertIn("방문해서 제품을 점검", self.agent.handle("라벨을 확인하기 어려워요"))
        self.assertEqual(self.agent.case.service_reason, "model_unconfirmed")

    def test_unregistered_model(self):
        self.assertIn("방문해서 제품을 점검", self.agent.handle("F21VDSK에서 OE가 떠요"))
        self.assertEqual(self.agent.case.service_reason, "unregistered_model")
        self.assertFalse(self.agent.case.actions)

    def test_performed_then_resolved(self):
        self.agent.handle("TR14WK1 OE")
        self.agent.handle("네")
        self.assertIn("해결됐나요", self.agent.handle("해봤어요"))
        self.assertIn("상담을 마칠게요", self.agent.handle("네"))
        self.assertEqual(self.agent.case.status, "resolved")
        self.assertIs(self.agent.case.actions[0]["performed"], True)

    def test_unresolved_advances_and_offers_service_at_end(self):
        self.agent.handle("TR14WK1 OE")
        self.agent.handle("네")
        self.assertIn("PDF 37쪽", self.agent.handle("해봤는데 여전히 안 돼요"))
        self.agent.handle("네")
        self.assertIn("방문해서 제품을 점검", self.agent.handle("해봤는데 여전히 안 돼요"))
        self.assertEqual(self.agent.case.status, "service_offered")
        self.assertEqual([a["result"] for a in self.agent.case.actions], ["unresolved"] * 2)
        self.assertIn("요청을 기록", self.agent.handle("네"))
        self.assertEqual(self.agent.case.status, "service_requested")
        self.assertIsNotNone(self.agent.case.service_consent_at)

    def test_repeat_preserves_progress_and_skip_records_nonperformance(self):
        self.agent.handle("TR14WK1 OE")
        self.agent.handle("네")
        self.assertIn("직전 안내", self.agent.handle("다시 알려주세요"))
        self.assertEqual(len(self.agent.case.actions), 1)
        self.agent.handle("아직 안 했어요")
        self.assertEqual(self.agent.case.actions[0]["result"], "not_attempted")
        self.assertIn("방문해서 제품을 점검", self.agent.handle("건너뛸래요"))
        self.assertIs(self.agent.case.actions[0]["performed"], False)

    def test_unknown_symptom_gets_one_clarification(self):
        self.assertIn("에러코드", self.agent.handle("TR14WK1에서 이상한 소리가 나요"))
        self.assertIn("방문해서 제품을 점검", self.agent.handle("코드 없음"))
        self.assertFalse(self.agent.case.actions)

    def test_natural_language_with_matching_hose_observation(self):
        self.assertIn("PDF 37쪽", self.agent.handle("TR14WK1 배수 호스가 꺾였어요"))
        self.assertIsNone(self.agent.case.error_code)

    def test_web_no_code_report_can_continue_to_manual_check(self):
        agent = SelfCareAgent(DEFAULT_ARCHIVE, model="TR14WK1", web=True)
        agent.start()
        agent.handle("코드 없음")
        agent.case.service_detail = "탈수 전에 배수 호스가 꺾였어요."
        self.assertIn("PDF 37쪽", agent.report_saved())
        self.assertFalse(agent.case.actions)
        self.assertIn("참고 원문", agent.handle("네"))
        self.assertIsNone(agent.case.error_code)

    def test_each_reviewed_code_has_model_specific_manual_steps(self):
        expected_counts = {"UE": 3, "IE": 2, "DE": 1, "DL": 1, "LE1": 1, "CL": 1, "TCL": 1, "FF": 1}
        for model, (filename, _) in MANUALS.items():
            for code, count in expected_counts.items():
                with self.subTest(model=model, code=code):
                    steps = reviewed_alert_steps(DEFAULT_ARCHIVE, model, code)
                    self.assertEqual(len(steps), count)
                    self.assertTrue(all(step["source"]["filename"] == filename for step in steps))

    def test_expanded_pdf_and_html_manuals_keep_model_specific_sources(self):
        from manual_search import alerts_for, available_models

        models = available_models(DEFAULT_ARCHIVE)
        self.assertIn("F9WTBQ", models)
        self.assertIn("T19DX8", models)
        self.assertIn("T23PZ9", models)  # Cover-listed model sharing T22PZ9's manual.
        self.assertNotIn("F21VDSK", models)
        self.assertIn("배수 안 됨", alerts_for(DEFAULT_ARCHIVE, "T22PZ9"))
        examples = [("T22PZ9", "배수 안 됨", "PDF 52쪽"), ("F9WTBQ", "OE", "PDF 40쪽"),
                    ("T19DX8", "OE", "HTML 도움말 ko-kr/topics/topic_53.html")]
        for model, alert, source in examples:
            with self.subTest(model=model):
                agent = SelfCareAgent(DEFAULT_ARCHIVE, model=model, web=True)
                agent.start()
                self.assertIn(source, agent.handle(alert))
                self.assertIn(source, agent.handle("네"))
                self.assertEqual(agent.case.actions[0]["source"]["manual_name"], f"LG 세탁기 사용설명서 {model}")
                if alert == "배수 안 됨":
                    self.assertEqual(agent.case.display_label, alert)

    def test_web_no_code_fill_symptom_selects_inlet_checks_without_assigning_code(self):
        agent = SelfCareAgent(DEFAULT_ARCHIVE, model="TR14WK1", web=True)
        agent.start()
        agent.handle("코드 없음")
        agent.case.service_detail = "세탁통에 물이 안 들어와요."
        self.assertIn("수도꼭지가 잠겨 있나요?", agent.report_saved())
        self.assertIsNone(agent.case.error_code)

    def test_web_symptom_edit_switches_manual_check_and_preserves_previous_action(self):
        agent = SelfCareAgent(DEFAULT_ARCHIVE, model="TR14WK1", web=True)
        agent.start()
        agent.handle("코드 없음")
        agent.case.service_detail = "물이 안 들어와요."
        agent.report_saved()
        agent.handle("네")
        agent.case.service_detail = "물이 빠지지 않아요."
        self.assertIn("배수 호스가 올려져 있나요?", agent.reassess_report())
        self.assertEqual(agent.case.actions[0]["result"], "superseded")
        self.assertIn("자가조치 1단계", agent.handle("네"))
        self.assertEqual(agent.case.actions[1]["symptom_revision"], 1)

    def test_web_ue_tries_applicable_steps_before_report(self):
        agent = SelfCareAgent(DEFAULT_ARCHIVE, model="T25OZ0", web=True)
        agent.case.guidance_mode = "manual_only"
        agent.start()
        self.assertIn("세탁물이 한쪽으로 치우쳐 있나요?", agent.handle("UE"))
        self.assertIn("세탁물을 고르게 펴세요.", agent.handle("네"))
        self.assertIn("이불을 두 장 이상", agent.handle("해봤지만 안 돼요"))
        self.assertIn("세탁물이 뭉쳐 있나요?", agent.handle("아니요"))
        self.assertIn("증상을 아래에 기록", agent.handle("확인 어려워요"))
        self.assertEqual(agent.case.status, "collecting_report")
        agent.case.service_detail = "탈수 중 멈췄어요."
        self.assertIn("사진, 영상 또는 녹음", agent.report_saved())
        self.assertEqual(agent.case.status, "collecting_attachments")
        self.assertEqual(agent.case.actions[0]["result"], "unresolved")

    def test_web_service_only_code_requests_report_without_inventing_steps(self):
        agent = SelfCareAgent(DEFAULT_ARCHIVE, model="T25OZ0", web=True)
        agent.start()
        self.assertIn("개별 원인을 구분하지 않고", agent.handle("FE"))
        self.assertEqual(agent.case.status, "collecting_report")
        agent.case.service_detail = "세탁 도중 정지했어요."
        agent.report_saved()
        self.assertEqual(agent.case.status, "collecting_attachments")
        self.assertFalse(agent.case.actions)

    def test_safety_concern_during_a_step_stops_guidance(self):
        self.agent.handle("TR14WK1 OE")
        self.agent.handle("네")
        self.assertIn("사용을 중지", self.agent.handle("타는 냄새가 나요. 다시 알려주세요"))
        self.assertEqual(self.agent.case.service_reason, "safety_concern")

    def test_model_correction_stops_current_manual_guidance(self):
        self.agent.handle("TR14WK1 OE")
        self.agent.handle("네")
        self.assertIn("현재 안내를 중단", self.agent.handle("실제로는 T25OZ0이에요"))
        self.assertEqual(self.agent.case.service_reason, "model_changed")
        self.assertEqual(len(self.agent.case.actions), 1)

    def test_conditions_not_met_never_offer_a_step(self):
        self.agent.handle("TR14WK1 OE")
        self.assertIn("PDF 37쪽", self.agent.handle("아니요"))
        self.assertIn("방문해서 제품을 점검", self.agent.handle("아니요"))
        self.assertFalse(self.agent.case.actions)
        self.assertEqual([c["result"] for c in self.agent.case.checks], ["not_applicable"] * 2)
        self.agent.handle("아니요")
        self.assertEqual(self.agent.case.status, "service_declined")

    def test_condition_cannot_be_checked(self):
        self.agent.handle("TR14WK1 OE")
        self.assertIn("방문해서 제품을 점검", self.agent.handle("확인 어려워요"))
        self.assertFalse(self.agent.case.actions)
        self.assertEqual(self.agent.case.checks[0]["result"], "unconfirmed")

    def test_existing_local_command(self):
        args = SimpleNamespace(model="TR14WK1", error="OE", archive=DEFAULT_ARCHIVE)
        with patch("builtins.print") as output:
            self.assertEqual(local_search(args), 0)
        self.assertIn("PDF 36쪽", output.call_args_list[0].args[0])

    def test_cli_records_case_without_accessing_openai(self):
        with TemporaryDirectory() as directory:
            args = SimpleNamespace(archive=DEFAULT_ARCHIVE, case_dir=Path(directory))
            with (
                patch("builtins.input", side_effect=["TR14WK1 OE", "네", "해봤고 해결됐어요"]),
                patch("builtins.print"),
                patch("llm.OpenAI") as client,
            ):
                self.assertEqual(run_chat(args), 0)
                client.assert_not_called()
            records = list(Path(directory).glob("*.json"))
            self.assertEqual(len(records), 1)
            payload = json.loads(records[0].read_text(encoding="utf-8"))
            self.assertEqual(payload["status"], "resolved")
            self.assertEqual(payload["model"], "TR14WK1")
            self.assertEqual(payload["actions"][0]["source"]["pdf_page"], 36)
            self.assertEqual(len(payload["messages"]), 7)

    def test_case_snapshot_replaces_previous_state(self):
        with TemporaryDirectory() as directory:
            store = JsonCaseStore(Path(directory))
            path = store.save(self.agent.case)
            self.agent.handle("F21VDSK OE")
            self.assertEqual(path, store.save(self.agent.case))
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(payload["schema_version"], 1)
            self.assertEqual(payload["service_reason"], "unregistered_model")


class UnfamiliarCodeTests(unittest.TestCase):
    """처음 보는 표시창 코드: 헷갈리는 글자 보정, 다른 LG 사용설명서 원문 안내."""

    def ask(self, code, washer_type="front_loader", model=None, archive=DEFAULT_ARCHIVE):
        agent = SelfCareAgent(archive, model=model, web=True)
        agent.case.category, agent.case.washer_type = "washer", washer_type
        agent.start()
        return agent, agent.handle(code)

    def test_manual_headings_with_spaced_or_segment_letters(self):
        from manual_catalog import labels_for
        self.assertEqual(labels_for("P F"), ["PF"])
        self.assertEqual(labels_for("L E 7"), ["LE7"])
        self.assertEqual(labels_for("dE1 , dEz"), ["DE1", "DE2"])
        self.assertEqual(labels_for("LE FE tE AE FF E3"), ["LE", "FE", "TE", "AE", "FF", "E3"])
        self.assertEqual(labels_for("Hot"), ["HOT"])
        self.assertEqual(labels_for("세탁기 문이 열려요"), [])

    def test_report_after_general_check_without_document(self):
        # '세탁기 공통 점검'에는 문서 번호가 없다. 해결 후 고객 리포트를 만들 때 멈추면 안 된다.
        from reports import customer_report
        # 제품 유형별 단계 점검이 없는 경우(유형 모름)에만 공통 점검으로 간다.
        agent, answer = self.ask("CE", washer_type=None)
        agent.handle("OE")
        agent.handle("해결됐어요")
        self.assertEqual(agent.case.status, "resolved")
        self.assertTrue(agent.case.actions[-1]["source"].get("general"))
        self.assertEqual(customer_report(agent.case, agent.archive)["manual_references"], [])

    def test_excerpt_stops_before_next_display_row(self):
        from manual_search import manual_excerpt
        body = "서랍이 열리지 않습니다. 일정 시간이 지나면 서랍이 열리게 됩니다. UP 업그레이드 알림 새로운 기능이 생기면"
        self.assertEqual(manual_excerpt(body), "서랍이 열리지 않습니다. 일정 시간이 지나면 서랍이 열리게 됩니다.")

    def test_digit_lookalikes_are_read_as_known_codes(self):
        for typed, code in (("0E", "OE"), ("1E", "IE"), ("dEz", "DE2")):
            with self.subTest(typed=typed):
                agent, answer = self.ask(typed, archive=Path("unavailable-manuals.zip"))
                self.assertEqual(agent.case.error_code, code)
                self.assertIn("로 보고 안내할게요", answer.splitlines()[0])
        agent, answer = self.ask("에러 0E 떠요", archive=Path("unavailable-manuals.zip"))
        self.assertEqual(agent.case.error_code, "OE")

    def test_unknown_code_keeps_honest_answer_and_display_tip(self):
        agent, answer = self.ask("X99", archive=Path("unavailable-manuals.zip"))
        self.assertEqual(agent.case.error_code, "X99")
        self.assertIn("뜻을 확인하지 못했어요", answer)
        self.assertIn("헷갈리기 쉬운 글자", answer)

    def test_spaced_code_is_joined_only_when_known(self):
        agent, _ = self.ask("u e", archive=Path("unavailable-manuals.zip"))
        self.assertEqual(agent.case.error_code, "UE")
        agent, _ = self.ask("q z", archive=Path("unavailable-manuals.zip"))
        self.assertIsNone(agent.case.error_code)

    def test_unknown_code_offers_similar_codes_once(self):
        from agent import KEEP_CODE
        agent, answer = self.ask("CE", washer_type="top_loader", archive=Path("unavailable-manuals.zip"))
        self.assertEqual(agent.case.status, "collecting")
        self.assertIn("OE", agent.suggested_codes)
        self.assertIn("중 하나인가요", answer)
        answer = agent.handle("OE")
        self.assertEqual(agent.case.error_code, "OE")
        self.assertIn("배수 오류", answer)
        agent, _ = self.ask("3E", archive=Path("unavailable-manuals.zip"))
        self.assertEqual(agent.suggested_codes[0], "E3")  # 앞뒤가 바뀐 코드
        agent, _ = self.ask("HE", archive=Path("unavailable-manuals.zip"))
        answer = agent.handle(KEEP_CODE)
        self.assertEqual(agent.case.error_code, "HE")
        self.assertEqual(agent.suggested_codes, [])
        self.assertIn("뜻을 확인하지 못했어요", answer)
        self.assertNotIn(KEEP_CODE, agent.case.symptoms)

    def test_several_codes_ask_which_one_is_shown(self):
        agent, answer = self.ask("dE 랑 UE 번갈아 떠요", archive=Path("unavailable-manuals.zip"))
        self.assertEqual(agent.suggested_codes, ["dE", "UE"])
        self.assertEqual(agent.case.status, "collecting")
        agent.handle("UE")
        self.assertEqual(agent.case.error_code, "UE")
        self.assertIn("dE 랑 UE 번갈아 떠요", agent.case.symptoms)

    def test_told_symptom_without_code_goes_straight_to_checks(self):
        agent, answer = self.ask("탈수가 안 돼요", archive=Path("unavailable-manuals.zip"))
        self.assertIsNone(agent.case.error_code)
        # 단계별 자가점검(guided_checks)이 먼저 확인 질문을 한다.
        self.assertEqual(agent.case.status, "checking_condition")
        self.assertIn("말씀하신 증상으로 먼저 확인할게요", answer)
        agent, answer = self.ask("코드 없음", archive=Path("unavailable-manuals.zip"))
        answer = agent.handle("탈수가 안 돼요")
        self.assertEqual(agent.case.status, "checking_condition")
        # 근거가 없는 증상이나 위험 증상은 예전처럼 증상 기록으로 간다.
        for text in ("전원이 안 켜져요", "물이 새고 물이 안 빠져요"):
            agent, answer = self.ask(text, archive=Path("unavailable-manuals.zip"))
            self.assertNotIn(agent.case.status, {"checking_condition", "awaiting_action_result"})
            self.assertEqual(agent.case.actions, [])
            self.assertNotIn("말씀하신 증상으로", answer)

    def test_symptom_table_rows_keep_manual_wording_and_drop_unsafe_steps(self):
        from manual_symptoms import parse_rows, topic_of
        page = ("40\n고장 신고 전 확인하기\n전원이 들어오지 않아\n요.\n전원 플러그가 콘센트에서 빠져 있나요?\n"
                "• 전원 플러그를 콘센트에 바르게 끼우고 전원 버튼을 누르세요.\nUE\n세탁물이 한쪽으로 치우쳐 있나요?\n"
                "• 세탁물을 고르게 펴주세요.\n세탁물에 찌꺼기가 묻어 나\n와요.\n클린 필터가 찢어지거나 손상되지 않았나요?\n"
                "• LG전자 서비스 센터에서 구입하여 교체하세요.\n")
        rows = parse_rows(page)
        self.assertEqual([heading for heading, _ in rows], ["전원이 들어오지 않아요.", "세탁물에 찌꺼기가 묻어 나와요."])
        self.assertEqual(rows[0][1], [("전원 플러그가 콘센트에서 빠져 있나요?", ["전원 플러그를 콘센트에 바르게 끼우고 전원 버튼을 누르세요."])])
        self.assertEqual(topic_of("전원이 안 켜져요"), topic_of(rows[0][0]))
        self.assertIsNone(topic_of("전원이 꺼져 있는데도 세탁통을 돌리면 켜져요"))
        self.assertEqual(parse_rows("세탁 코스\n전원이 들어오지 않아요.\n"), [])  # 증상 표 쪽이 아니면 읽지 않는다

    @unittest.skipUnless(DEFAULT_ARCHIVE.is_file(), "LG 매뉴얼 ZIP 필요")
    def test_symptom_without_code_uses_manual_troubleshooting_table(self):
        agent, answer = self.ask("전원이 안 켜져요")
        self.assertEqual(agent.case.status, "checking_condition")
        self.assertIn("고장 신고 전 확인하기", answer)
        self.assertIn("전원 플러그가 콘센트에서 빠져 있나요?", answer)
        self.assertIn("PDF", answer)
        agent.handle("네")
        self.assertIn("콘센트에 바르게 끼우고", agent.case.actions[-1]["instruction"])
        agent, answer = self.ask("탈수할 때 덜덜 떨려요")
        self.assertNotIn("급수 중인가요", answer)
        for step in agent.pending:
            self.assertNotRegex(step["instruction"], "서비스\\s*센터|교체|고정\\s*볼트")

    def test_everyday_symptom_wording_maps_to_manual_topics(self):
        from manual_symptoms import topic_of
        for text, topic in [("세탁기가 안 켜져요", "power"), ("전원 버튼 눌러도 반응이 없어요", "power"),
                            ("시작 버튼을 눌러도 안 돌아가요", "not_start"), ("빨래에서 쉰내 나요", "smell"),
                            ("유연제가 그대로 있어요", "detergent"), ("탈수가 너무 오래 걸려요", "time"),
                            ("탈수 후에도 젖어있어요", "wet"), ("보풀이 많이 묻어요", "residue"),
                            ("세탁기가 중간에 멈춰요", "stops"), ("스마트폰 연결이 안 돼요", "wifi"),
                            ("세제 투입구 앞으로 물이 흘러 넘쳐요.", "overflow")]:
            with self.subTest(text=text):
                self.assertEqual(topic_of(text), topic)

    @unittest.skipUnless(DEFAULT_ARCHIVE.is_file(), "LG 매뉴얼 ZIP 필요")
    def test_manual_notice_rows_are_shown_as_information(self):
        agent, answer = self.ask("세탁기가 중간에 멈춰요", washer_type="top_loader")
        self.assertIn("배수 후 제품이 정지합니다", answer)
        answer = agent.handle("네")
        self.assertIn("사용설명서 안내예요", answer)
        self.assertIn("고장이 아닙니다", answer)
        self.assertNotIn("이 조치를 해보셨나요", answer)
        agent, answer = self.ask("잠금 표시가 떠서 버튼이 안 먹어요")
        self.assertIn("버튼 잠금", answer)

    def test_model_and_type_answers_in_everyday_words(self):
        def first(text, archive=DEFAULT_ARCHIVE):
            agent = SelfCareAgent(archive, web=True)
            agent.case.category = "washer"
            agent.start()
            return agent, agent.handle(text)

        no_zip = Path("unavailable-manuals.zip")
        for text, model in (("TR14 WK1", "TR14WK1"), ("T R 1 4 W K 1", "TR14WK1")):
            agent, answer = first(text, no_zip)
            self.assertEqual((agent.case.model, agent.case.error_code, agent.case.symptoms), (model, None, []))
            self.assertIn("에러코드가 있나요", answer)
        for text, kind in (("통돌이요", "top_loader"), ("트롬 세탁기요", "front_loader"), ("워시타워", "wash_tower")):
            agent, answer = first(text, no_zip)
            self.assertEqual((agent.case.washer_type, agent.case.symptoms), (kind, []))
        agent, answer = first("모르겠어요", no_zip)
        self.assertEqual(agent.case.status, "choosing_washer_type")
        agent, answer = first("드럼인데 물이 안 빠져요", no_zip)
        self.assertTrue(answer.startswith("말씀하신 증상은 기록해 두었어요."))
        self.assertEqual(agent.case.washer_type, "front_loader")

    @unittest.skipUnless(DEFAULT_ARCHIVE.is_file(), "LG 매뉴얼 ZIP 필요")
    def test_model_suffix_is_dropped_when_base_model_has_manual(self):
        agent = SelfCareAgent(DEFAULT_ARCHIVE, web=True)
        agent.case.category = "washer"
        agent.start()
        agent.handle("F21WDU-AA")
        self.assertEqual(agent.case.model, "F21WDU")

    @unittest.skipUnless(DEFAULT_ARCHIVE.is_file(), "LG 매뉴얼 ZIP 필요")
    def test_everyday_answers_to_checks_and_actions(self):
        def checking():
            agent = SelfCareAgent(DEFAULT_ARCHIVE, model="TR14WK1", web=True)
            agent.case.category = "washer"
            agent.start()
            agent.handle("OE")
            self.assertEqual(agent.case.status, "checking_condition")
            return agent

        for text in ("네 맞아요", "ㅇㅇ", "응 올려져 있어", "올려져 있는 것 같아요"):
            with self.subTest(yes=text):
                agent = checking()
                agent.handle(text)
                self.assertEqual(agent.case.checks[-1]["result"], "confirmed")
        for text in ("아뇨", "ㄴㄴ", "아닌데요", "없어요"):
            with self.subTest(no=text):
                agent = checking()
                agent.handle(text)
                self.assertEqual(agent.case.checks[-1]["result"], "not_applicable")
        agent = checking()
        self.assertIn("확인해 보시고", agent.handle("확인해볼게요"))
        self.assertEqual(agent.case.checks, [])
        agent.handle("배수 호스가 뭐예요?")
        self.assertEqual(agent.case.checks[-1]["result"], "unconfirmed")

        for text, result in (("됐어요!", "resolved"), ("이제 잘 돼요", "resolved"), ("물이 빠지네요", "resolved"),
                             ("똑같아요", "unresolved"), ("여전히 안 빠져요", "unresolved"), ("좀 무서워요", "skipped")):
            with self.subTest(result=text):
                agent = checking()
                agent.handle("네")
                agent.handle(text)
                self.assertEqual(agent.case.actions[0]["result"], result)
                self.assertEqual(agent.case.actions[0]["performed"], {"skipped": False}.get(result, agent.case.actions[0]["performed"]))
        agent = checking()
        agent.handle("네")
        self.assertIn("결과를 알려 주세요", agent.handle("지금 해볼게요"))
        self.assertIn("직전 안내", agent.handle("어떻게 하는 건데요?"))
        self.assertEqual(agent.case.actions[0]["result"], "pending")
        self.assertIn("직접 해보셨나요", agent.handle("해결 안 됐어요"))  # 해 봤는지 모르는 말은 다시 묻는다

    def test_resolved_during_condition_check_ends_case(self):
        agent, _ = self.ask("OE", archive=Path("unavailable-manuals.zip"))
        if agent.case.status != "checking_condition":
            self.skipTest("공식 도움말 점검 질문이 없는 환경")
        self.assertIn("해결된 것으로 기록", agent.handle("해결됐어요"))
        self.assertEqual(agent.case.status, "resolved")

    @unittest.skipUnless(DEFAULT_ARCHIVE.is_file(), "LG 매뉴얼 ZIP 필요")
    def test_code_missing_from_own_model_uses_other_lg_manual_quote(self):
        agent, answer = self.ask("dE4", washer_type="top_loader", model="TR14WK1")
        self.assertIn("이 모델의 매뉴얼에서는 이 표시를 찾지 못했어요", answer)
        self.assertIn("다른 LG 세탁기 사용설명서", answer)
        self.assertIn("세탁기 문을 완전히 닫으세요", answer)
        self.assertIn("모델마다 뜻이 다를 수 있어요", answer)
        agent, answer = self.ask("Cd")
        self.assertIn("구김 방지", answer)
        self.assertIn("MFL", answer)


class OpenAIDemoTests(unittest.TestCase):
    def test_demo_does_not_forward_free_text_or_load_manuals(self):
        with (
            patch.dict(os.environ, {"OPENAI_API_KEY": "test-key", "OPENAI_MODEL": "test-model"}),
            patch("builtins.input", side_effect=["PRIVATE CUSTOMER TEXT MFL71831208", "1", "2"]),
            patch("builtins.print"),
            patch("manual_search.search_oe") as search,
            patch("llm.OpenAI") as client,
        ):
            create = client.return_value.__enter__.return_value.responses.create
            create.return_value = SimpleNamespace(status="completed", output_text="가상 응답")
            self.assertEqual(openai_demo(SimpleNamespace(interactive=True)), 0)
            search.assert_not_called()
            self.assertEqual(create.call_count, 3)
            for call, turn in zip(create.call_args_list, [DemoTurn.START, DemoTurn.STEADY, DemoTurn.UNRESOLVED]):
                request = call.kwargs
                self.assertIs(request["store"], False)
                self.assertIn("DEMO-01", request["input"])
                self.assertIn(turn.value, request["input"])
                self.assertNotIn("PRIVATE CUSTOMER TEXT", request["input"])
                self.assertNotIn("MFL71831208", request["input"])
                self.assertNotIn("test-key", str(request))

    def test_api_boundary_rejects_arbitrary_text_before_client_creation(self):
        with patch("llm.OpenAI") as client:
            with self.assertRaises(ValueError):
                generate_answer(turn="actual manual text")
            client.assert_not_called()


if __name__ == "__main__":
    unittest.main()
