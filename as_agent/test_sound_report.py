"""UC2 소리 감지 → 기사 리포트·챗봇 문맥 테스트. 실행: python -m unittest test_sound_report"""
import re
import unittest

import agent
import sound_chat
import sound_report as sr


class SoundReportTest(unittest.TestCase):
    def test_real_coin_session_builds_same_schema(self):
        sessions, device = sr.SCENARIOS["coin"]()
        r = sr.build(sessions, device)
        self.assertEqual(r["schema"], "technician_previsit_report/3")
        self.assertEqual(r["source"], "uc2_sound")
        self.assertEqual(r["sound_groups"][0]["label"], "coin_hits")
        self.assertEqual(r["sound_groups"][0]["repeat_count"], 6)
        self.assertEqual(r["hypotheses"][0]["id"], "foreign_metal")
        self.assertEqual(r["sound_session_ids"], [sessions[0]["session"]["id"]])
        page = agent.to_html(r)
        for text in ("소리 감지 기록", "감지된 소리", "아직 연결되지 않음", "알림으로 안내함"):
            self.assertIn(text, page)

    def test_persisting_unbalance_points_to_damper(self):
        sessions, device = sr.SCENARIOS["unbalance"]()
        r = sr.build(sessions, device)
        self.assertEqual(r["hypotheses"][0]["id"], "damper")
        self.assertIn("DAMPER", [p["code"] for p in r["parts_to_bring"]])
        self.assertIn("합성 시연 데이터", r["data_note"])

    def test_no_abnormal_sound_is_rejected(self):
        empty = {"session": {"id": "x", "created_at": "2026-12-01T00:00:00"}, "support_summary": {"facts": {"groups": []}}}
        with self.assertRaises(ValueError):
            sr.build([empty], sr.DEVICE)

    def test_uc1_report_unchanged_without_sound_groups(self):
        sessions, device = sr.SCENARIOS["coin"]()
        r = sr.build(sessions, device)
        r.pop("sound_groups")
        r["source"] = None
        self.assertNotIn("감지된 소리", agent.to_html(r))


class SoundChatTest(unittest.TestCase):
    def test_context_prefills_symptom_form_and_questions(self):
        sessions, device = sr.SCENARIOS["coin"]()
        ctx = sound_chat.chat_context(sessions, device)
        self.assertEqual(ctx["entry"], "sound_alert")
        self.assertEqual(ctx["report_details"]["symptom_category"], "소음·진동")
        self.assertEqual(ctx["report_details"]["cycle_stage"], "세탁")
        self.assertEqual(ctx["report_details"]["frequency"], "한 번")
        self.assertIn("수 있어요", ctx["opening"])  # 원인은 가능성으로만 말한다 (고장 단정 금지)
        self.assertNotIn("고장입니다", ctx["opening"])
        self.assertIn("16:27", ctx["opening"])  # UTC 07:27 → 한국 시각
        self.assertEqual([q["intent"] for q in ctx["suggested_questions"]][-2:], ["persists", "service"])

    def test_repeated_sessions_mark_frequency(self):
        sessions, device = sr.SCENARIOS["bearing"]()
        ctx = sound_chat.chat_context(sessions, device)
        self.assertEqual(ctx["report_details"]["frequency"], "사용할 때마다")
        self.assertEqual(ctx["report_details"]["cycle_stage"], "탈수")

    def test_answer_falls_back_without_key_and_validates(self):
        import os
        from unittest import mock
        sessions, device = sr.SCENARIOS["coin"]()
        ctx = sound_chat.chat_context(sessions, device)
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": ""}):
            first = ctx["suggested_questions"][0]
            out = sound_chat.answer(ctx, first["q"])
            self.assertEqual((out["source"], out["answer"]), ("rule", first["answer"]))
            self.assertIn("점검", sound_chat.answer(ctx, "냄새도 나요")["answer"])
            for question in ("dL 에러코드가 떠요", "DL 에러코드가 뜬다고요", "dl"):
                self.assertTrue(sound_chat.answer(ctx, question)["answer"].startswith("dL · 문 잠금 오류"))
            self.assertIn("배수 오류", sound_chat.answer(ctx, "OE 에러가 나왔어요")["answer"])
            self.assertIn("모델명", sound_chat.answer(ctx, "X99 에러코드가 떠요")["answer"])
        for bad in ("", "   ", "가" * 301, None):
            with self.assertRaises(ValueError):
                sound_chat.answer(ctx, bad)

    def test_history_is_validated_and_trimmed(self):
        self.assertEqual(sound_chat._history(None), [])
        h = [{"q": f"질문{i}", "a": "답" * 900} for i in range(5)]
        out = sound_chat._history(h)
        self.assertEqual(len(out), sound_chat.MAX_HISTORY)
        self.assertEqual(out[-1]["고객"], "질문4")
        self.assertEqual(len(out[0]["상담"]), 600)
        for bad in ("문자열", [1], [{"q": "x"}]):
            with self.assertRaises(ValueError):
                sound_chat._history(bad)

    def test_answer_falls_back_when_openai_fails(self):
        import os
        from unittest import mock
        import openai
        sessions, device = sr.SCENARIOS["coin"]()
        ctx = sound_chat.chat_context(sessions, device)
        failing = mock.patch("openai.OpenAI", side_effect=openai.APIConnectionError(request=mock.MagicMock()))
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "test"}), failing:
            out = sound_chat.answer(ctx, "지금 세탁을 멈춰야 하나요?")
        self.assertEqual(out["source"], "rule")
        self.assertEqual(out["reason"], "APIConnectionError")


class CrossCheckTest(unittest.TestCase):
    def run_sc(self, sc):
        import crosscheck
        sessions, device = sr.SCENARIOS[sc]()
        return sessions, device, crosscheck.check(sessions, device)

    def test_levels_by_scenario(self):
        expect = {"coin": "sound_only", "bearing": "corroborated", "unbalance": "corroborated",
                  "inlet": "corroborated", "unbalance_once": "sound_only", "anomaly_repeat": "persists"}
        for sc, level in expect.items():
            self.assertEqual(self.run_sc(sc)[2]["level"], level, sc)

    def test_sound_only_reasons(self):
        self.assertIn("확인할 수 없는 소리", self.run_sc("coin")[2]["reason"])
        self.assertIn("정상 범위", self.run_sc("unbalance_once")[2]["reason"])
        import crosscheck
        sessions, device = sr.SCENARIOS["unbalance"]()
        no_key = crosscheck.check(sessions, {**device, "device_id": None})
        self.assertEqual((no_key["level"], no_key["action"]), ("persists", "booking_suggest"))

    def test_corroborated_report_uses_thinq(self):
        sessions, device, cross = self.run_sc("inlet")
        r = sr.build(sessions, device, cross=cross)
        self.assertEqual(r["summary"]["error_code_thinq"], "IE")
        self.assertEqual(r["triage"]["level"], "corroborated")
        self.assertIsNotNone(r["thinq"]["max_rpm"])
        pressure = next(h for h in r["hypotheses"] if h["id"] == "pressure")
        self.assertTrue(any("ThinQ" in a["text"] for a in pressure["against"]))
        self.assertNotEqual(r["hypotheses"][0]["id"], "pressure")
        self.assertIn("소리와 ThinQ 기록이 같은 증상을 가리킵니다.", agent.to_html(r))
        self.assertEqual(r["triage"]["basis"], "manual")
        self.assertIn("매뉴얼 에러코드 표", agent.to_html(r))

    def test_rules_file_marks_basis(self):
        import crosscheck
        rules = crosscheck.RULES
        for item in [*rules["thresholds"].values(), *rules["error_tags"].values(), *rules["corroborate"]]:
            self.assertIn(item["basis"], crosscheck.BASIS_KO)
        self.assertTrue(all(v["basis"] == "assumption" for v in rules["thresholds"].values()))
        self.assertEqual(crosscheck.VIB_LIMIT, rules["thresholds"]["spin_vibration_g"]["value"])
        self.assertEqual(self.run_sc("bearing")[2]["basis"], "assumption")
        self.assertIsNone(self.run_sc("coin")[2]["basis"])

    def test_chat_offers_booking_first_when_corroborated(self):
        sessions, device, cross = self.run_sc("unbalance")
        ctx = sound_chat.chat_context(sessions, device, cross)
        self.assertEqual(ctx["suggested_questions"][0]["intent"], "service")
        self.assertIn("(UE)", ctx["opening"])  # 세탁기 기록의 이상을 함께 알린다
        self.assertIn("점검을 권해요", ctx["opening"])
        self.assertEqual(ctx["triage"]["notify"]["title"], "세탁기 점검을 권해요")
        sessions, device, cross = self.run_sc("unbalance_once")
        ctx = sound_chat.chat_context(sessions, device, cross)
        self.assertEqual([q["intent"] for q in ctx["suggested_questions"]][-2:], ["persists", "service"])
        self.assertIsNone(ctx["triage"]["notify"])


class AnomalyTest(unittest.TestCase):
    """smartcare_server 정상 범위 이탈 판정(k-NN) 기록 처리."""

    def check(self, sessions, device_id):
        import crosscheck
        return crosscheck.check(sessions, sr._device(device_id))

    def test_repeat_becomes_persists(self):
        import crosscheck
        sessions, device = sr.SCENARIOS["anomaly_repeat"]()
        cross = crosscheck.check(sessions, device)
        self.assertEqual((cross["level"], cross["action"], cross["persists_by"]), ("persists", "booking_suggest", "repeat"))
        ctx = sound_chat.chat_context(sessions, device, cross)
        self.assertEqual(ctx["label"], sr.KNN)
        self.assertIn("반복", ctx["opening"])
        self.assertIn("단계 구분 없음", ctx["symptoms"][0])
        r = sr.build(sessions, device, cross=cross)
        self.assertIn(r["hypotheses"][0]["id"], ("damper", "bearing"))
        self.assertTrue(any("서비스센터 점검 권장" in t["instruction"] for t in r["self_fix_tried"]))
        agent.to_html(r)

    def test_single_wash_is_sound_only(self):
        cross = self.check([sr._synthetic_knn("00000009-knn", "2026-12-02T01:00:00+00:00", 2)], "thinq-wm-0005")
        self.assertEqual(cross["level"], "sound_only")
        self.assertIn("정상 범위", cross["reason"])

    def test_thinq_unbalance_corroborates(self):
        cross = self.check([sr._synthetic_knn("00000009-knn", "2026-12-02T11:00:00+00:00", 2)], "thinq-wm-0003")
        self.assertEqual((cross["level"], cross["basis"]), ("corroborated", "assumption"))

    def test_named_sound_comes_first(self):
        s = sr._synthetic("00000009-cmb", "2026-12-02T01:00:00+00:00", "unbalance_knock", "spin", 2)
        s["support_summary"]["facts"]["anomaly"] = {"level": "평소와 다름 (이번 세탁)", "alarm_count": 4}
        gs = sr.groups([s], sr.DEVICE)
        self.assertEqual([g["label"] for g in gs], ["unbalance_knock", sr.KNN])

    def test_reads_session_summary_and_ignores_normal(self):
        s = sr._synthetic_knn("00000009-raw", "2026-12-02T01:00:00+00:00", 1)
        del s["support_summary"]
        s["notifications"] = []
        self.assertEqual(sr.groups([s], sr.DEVICE)[0]["label"], sr.KNN)
        s["session"]["anomaly_summary"] = {"level": "정상 범위", "alarms": []}
        self.assertEqual(sr.groups([s], sr.DEVICE), [])


class SimulatorLiveTest(unittest.TestCase):
    """시뮬레이터 실시간 진단 결과(모델 출력 형식) → 상담·예약·고객 확인서. 모델은 부르지 않는다."""
    DIAG = {"groups": [{"label": "unbalance_knock", "count": 4, "max_score": 0.97, "first_s": 1.2, "last_s": 9.5}]}

    def test_selected_model_report_uses_audio_windows_without_dummy_thinq(self):
        import crosscheck
        analysis = {"model": "representative_joint_v1", "input_duration_s": 50,
                    "window_representatives": [{"start_s": 0, "end_s": 10, "label": "unbalance_knock", "score": 0.8}],
                    "stages": [{"label": "spin"}], "decisions": [{"label": "unbalance_knock", "count": 4, "passed": True}]}
        sessions, device = sound_chat.live_sessions({**self.DIAG, "analysis": analysis}, "live-audio", "live-audio")
        cross = crosscheck.check(sessions, device)
        report = sr.build(sessions, device, cross=cross)
        page = agent.to_html(report)
        self.assertEqual(cross["level"], "sound_only")
        self.assertIsNone(device["device_id"])
        self.assertIsNone(report["thinq"]["max_rpm"])
        self.assertIn("이상 소음 분석", page)
        self.assertIn("0~10초", page)
        self.assertIn("음원 구간별 세탁 단계 추정", page)
        self.assertIn("10초 구간별 모델 점수 그래프", page)
        self.assertIn("고장 확률이 아닙니다", page)
        self.assertIn("탈수 치우침", page)
        self.assertNotIn("1,193rpm", page)
        self.assertNotIn("주간 탈수 진동", page)

    def test_live_sessions_replace_last_wash(self):
        import crosscheck
        sessions, device = sound_chat.live_sessions(self.DIAG, "live-t", "live-t")
        self.assertEqual(device["device_id"], "thinq-wm-0003")
        self.assertEqual(len(sessions), 2)
        self.assertTrue(sessions[-1]["_live"])
        g = sessions[-1]["support_summary"]["facts"]["groups"][0]
        self.assertEqual((g["label"], g["repeat_count"]), ("unbalance_knock", 4))
        self.assertEqual(crosscheck.check(sessions, device)["level"], "corroborated")

    def test_unknown_label_uses_fallback_device(self):
        diag = {"groups": [{"label": "rattle_buzz", "count": 1, "max_score": 0.8, "first_s": 0, "last_s": 1}]}
        self.assertEqual(sound_chat.live_sessions(diag, "live-u", "live-u")[1]["device_id"], "thinq-wm-0005")

    def test_book_live_keeps_sessions_and_writes_customer_report(self):
        import json, tempfile
        from pathlib import Path
        from datetime import datetime
        import crosscheck
        sessions, device = sound_chat.live_sessions(self.DIAG, "live-t", "live-t")
        ctx = sound_chat.chat_context(sessions, device, crosscheck.check(sessions, device))
        with tempfile.TemporaryDirectory() as d:
            res = sound_chat.book("live-t", ctx, {"preferred_visit_at": "2099-01-05T10:00", "callback_phone": "010-1234-5678"},
                                  now=datetime(2099, 1, 1), case_dir=d, sessions=sessions, out_dir=d)
            case = json.loads(Path(d, res["case_id"] + ".json").read_text(encoding="utf-8"))
            self.assertEqual(case["sound_alert"]["sessions"][-1]["session"]["id"], "live-t-sim")
            page = Path(d, res["customer_report"]).read_text(encoding="utf-8")
            self.assertIn("방문 예약 요청이 접수됐어요", page)
            self.assertIn("010-****-5678", page)
            self.assertNotIn("010-1234-5678", page)


class CustomerReportTest(unittest.TestCase):
    """고객 리포트는 쉬운 말만: 부품·코드·재고·수치·내부 용어가 없어야 한다."""
    BANNED = ["ThinQ", "thinq", "댐퍼", "베어링", "부품", "재고", "DAMPER", "BEARING", "INLET", "견적", "확신", "점수",
              "corroborated", "sound_only", "device", "세션", "CRNN", "모델 판정", "g (", "%", "이물"]

    def test_plain_language_for_every_scenario(self):
        import crosscheck
        for sc in sr.SCENARIOS:
            sessions, device = sr.SCENARIOS[sc]()
            ctx = sound_chat.chat_context(sessions, device, crosscheck.check(sessions, device))
            page = sound_chat.customer_report_html(ctx)
            page = page.replace("<div class='brand'>LG ThinQ</div>", "")  # 앱 이름(브랜드)은 허용, 본문에 데이터 용어로 나오면 안 됨
            text = re.sub(r"<style.*?</style>|<[^>]+>", " ", page, flags=re.S)
            for word in self.BANNED:
                self.assertNotIn(word, text, f"{sc}: {word}")
            self.assertIn("어떤 소리가 들렸나요", text)
            self.assertIn("방문 점검이 필요하면", text)

    def test_verdict_follows_triage(self):
        import crosscheck
        heads = {"unbalance": "점검을 받아 보시길 권해요", "coin": "먼저 간단히 확인해 보세요", "anomaly_repeat": "반복"}
        for sc, want in heads.items():
            sessions, device = sr.SCENARIOS[sc]()
            ctx = sound_chat.chat_context(sessions, device, crosscheck.check(sessions, device))
            self.assertIn(want, sound_chat.customer_report_html(ctx), sc)

    def test_chat_shows_self_check_before_booking(self):
        import crosscheck
        sessions, device = sr.SCENARIOS["coin"]()
        ctx = sound_chat.chat_context(sessions, device, crosscheck.check(sessions, device))
        page = sound_chat.preview_html(ctx, sessions[-1], "coin")
        initial_markup = page.split("<script type='application/json'", 1)[0]
        self.assertIn("이렇게 해 보세요", initial_markup)
        self.assertIn("guides/washer-pause.jpg", initial_markup)
        self.assertIn("guides/washer-drum-check.jpg", initial_markup)
        self.assertNotIn("내 리포트 보기", initial_markup)
        self.assertNotIn("기사님용 리포트", initial_markup)
        sessions, device = sr.SCENARIOS["unbalance"]()
        ctx = sound_chat.chat_context(sessions, device, crosscheck.check(sessions, device))
        video_page = sound_chat.preview_html(ctx, sessions[-1], "unbalance")
        self.assertIn("youtube-nocookie.com/embed/", video_page)
        self.assertNotIn("<ol class='self-check-steps'>", video_page)


class BookingTest(unittest.TestCase):
    NOW = __import__("datetime").datetime(2026, 12, 3, 10, 0)

    def test_validates_request(self):
        ok = sound_chat.booking_request("2026-12-05T14:00", "01012345678", self.NOW)
        self.assertEqual(ok, {"preferred_visit_at": "2026-12-05T14:00", "callback_phone": "010-1234-5678"})
        bad = [("2026-12-05T14:00", "12345"), ("", "010-1234-5678"), ("2026-12-03T10:30", "010-1234-5678"),
               ("2027-02-01T14:00", "010-1234-5678"), ("2026-12-05T20:00", "010-1234-5678"), ("2026-12-05T14:00", None)]
        for at, phone in bad:
            with self.assertRaises(ValueError, msg=(at, phone)):
                sound_chat.booking_request(at, phone, self.NOW)

    def test_visit_hours_include_exact_endpoints(self):
        for time in ("09:00", "17:59", "18:00"):
            self.assertTrue(sound_chat.booking_request(f"2026-12-05T{time}", "01012345678", self.NOW))
        for time in ("08:59", "18:01", "23:00"):
            with self.assertRaises(ValueError):
                sound_chat.booking_request(f"2026-12-05T{time}", "01012345678", self.NOW)

    def test_book_creates_consultation_case(self):
        import json
        import os
        import tempfile
        import crosscheck
        sessions, device = sr.SCENARIOS["inlet"]()
        ctx = sound_chat.chat_context(sessions, device, crosscheck.check(sessions, device))
        with tempfile.TemporaryDirectory() as tmp:
            rec = sound_chat.book("inlet", ctx, {"preferred_visit_at": "2099-01-05T14:00", "callback_phone": "010-1234-5678"},
                                  now=__import__("datetime").datetime(2099, 1, 3, 10, 0), case_dir=tmp)
            self.assertEqual(rec["status"], "service_submitted")
            self.assertTrue(rec["report"].endswith(f"/tech/{rec['case_id']}"))
            with open(os.path.join(tmp, rec["case_id"] + ".json"), encoding="utf-8") as f:
                case = json.load(f)
        self.assertEqual(case["service_request"]["preferred_visit_at"], "2099-01-05T14:00+09:00")
        self.assertEqual(case["service_request"]["callback_phone"], "010-1234-5678")
        self.assertEqual(case["sound_alert"]["level"], "corroborated")
        self.assertEqual(case["sound_alert"]["device_id"], "thinq-wm-0004")
        self.assertEqual(case["report_details"]["symptom_category"], "소음·진동")

if __name__ == "__main__":
    unittest.main()
