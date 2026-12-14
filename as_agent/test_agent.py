"""기사 방문 전 리포트 에이전트 테스트 (시나리오 + 변형).

실행: ../crawling/.venv/Scripts/python.exe -m unittest test_agent -v
유사 사례 검색(모델 로딩)은 끄고 돌린다.
"""
import copy
import unittest
from datetime import date

import service_info
from agent import run, to_html
from demo import CASES


def make(sc, **over):
    c = copy.deepcopy(CASES[sc])
    c.update({"_demo_scenario": sc, "recording_consent": True}, **over)
    return c


class Scenarios(unittest.TestCase):
    EXPECT = {  # 시나리오: (1순위 원인에 들어갈 말, 긴급도, 지참 부품 코드)
        "OE_drain": ("배수필터", "높음", {"DRAIN_FILTER"}),
        "UE_unbalance": ("댐퍼", "보통", {"DAMPER"}),
        "IE_intake": ("급수밸브", "높음", {"INLET_VALVE"}),
        "LE_motor": ("회전 구속", "높음", set()),
        "bearing_noise": ("베어링", "보통", {"BEARING_KIT", "OIL_SEAL"}),
        "normal": ("정상", "낮음", set()),
    }

    @classmethod
    def setUpClass(cls):
        cls.rep = {sc: run(make(sc), with_cases=False) for sc in cls.EXPECT}

    def test_top_cause_urgency_parts(self):
        for sc, (cause, urg, parts) in self.EXPECT.items():
            with self.subTest(sc):
                r = self.rep[sc]
                self.assertIn(cause, r["summary"]["top_cause"])
                self.assertEqual(r["summary"]["urgency"], urg)
                self.assertTrue(parts <= {p["code"] for p in r["parts_to_bring"]})

    def test_every_hypothesis_has_evidence(self):
        for sc, r in self.rep.items():
            for h in r["hypotheses"]:
                with self.subTest(sc=sc, cause=h["cause"]):
                    self.assertTrue(h["evidence"])

    def test_brief_three_lines(self):
        for sc, r in self.rep.items():
            with self.subTest(sc):
                self.assertEqual(len(r["brief"]), 3)
                self.assertTrue(r["brief"][0].startswith(f"[{r['summary']['urgency']}]"))

    def test_low_stock_flagged(self):
        r = self.rep["UE_unbalance"]
        self.assertFalse(next(p for p in r["parts_to_bring"] if p["code"] == "DAMPER")["stock_ok"])
        self.assertIn("사전 발주", r["brief"][1])

    def test_already_tried_self_fix_reported(self):
        r = self.rep["OE_drain"]
        self.assertEqual(len(r["self_fix_tried"]), 2)
        self.assertTrue(any("이미" in x for x in r["hypotheses"][0]["evidence"]))

    def test_revisit_after_not_found_visit(self):
        r = self.rep["bearing_noise"]
        self.assertTrue(any("재현" in f for f in r["revisit"]["flags"]))
        self.assertTrue(r["reproduce"])

    def test_sound_clips_on_error(self):
        r = self.rep["OE_drain"]
        self.assertIn("에러코드 발생", [c["reason"] for c in r["sound_clips"]])

    def test_motor_stop_shows_stage_mismatch(self):
        self.assertTrue(any(c["stage_match"] is False for c in self.rep["LE_motor"]["sound_clips"]))

    def test_html_renders(self):
        for sc, r in self.rep.items():
            with self.subTest(sc):
                h = to_html(r)
                for part in ("한 줄 브리핑", "의심되는 원인", "보증·예상 비용", "현장 점검 순서", "ThinQ 로그"):
                    self.assertIn(part, h)


class Variants(unittest.TestCase):
    def test_no_consent_no_recording_but_still_diagnoses(self):
        r = run(make("OE_drain", recording_consent=False), with_cases=False)
        self.assertEqual(r["sound_clips"], [])
        self.assertIn("배수", r["summary"]["top_cause"])

    def test_customer_code_differs_from_log(self):
        r = run(make("OE_drain", error_code="UE"), with_cases=False)
        self.assertEqual(r["summary"]["error_code_thinq"], "OE")
        self.assertTrue(any("다름" in x for x in r["hypotheses"][0]["evidence"]))

    def test_hazard_words_make_it_urgent(self):
        c = make("UE_unbalance")
        c["symptoms"] = c["symptoms"] + ["탄 냄새도 나요"]
        self.assertEqual(run(c, with_cases=False)["summary"]["urgency"], "긴급")

    def test_top_loader_parts(self):
        r = run(make("LE_motor", model="T25OZ0"), with_cases=False)
        self.assertIn("클러치", " ".join(h["cause"] for h in r["hypotheses"]))
        r = run(make("UE_unbalance", model="T25OZ0"), with_cases=False)
        self.assertIn("SPRING", {p["code"] for p in r["parts_to_bring"]})

    def test_unbalance_without_self_fix_suggests_laundry_first(self):
        r = run(make("UE_unbalance", actions=[]), with_cases=False)
        self.assertTrue(r["summary"]["top_cause"].startswith("세탁물 쏠림"))


OFFICIAL_OE = {  # 상담 앱이 매뉴얼에서 꺼내 주는 형식 (테스트용 고정값)
    "code": "OE", "document": "LG 세탁기 사용설명서 F21WDU", "ref": "TEST PDF 40쪽", "meaning": "OE · 배수 오류",
    "items": [
        {"question": "배수 호스가 올려져 있나요?", "instruction": "배수 호스를 내려주세요.", "ref": "TEST PDF 40쪽"},
        {"question": "배수 펌프 속에 동전, 핀 등 금속류 이물질이 걸려 있어 펌프가 멈추었나요?",
         "instruction": "배수 펌프 마개를 돌려서 빼낸 후 이물질을 제거하세요.", "ref": "TEST PDF 41쪽"},
    ],
}


class Advanced(unittest.TestCase):
    def test_official_manual_links_hypothesis_and_customer_state(self):
        r = run(make("OE_drain", official=OFFICIAL_OE), with_cases=False)
        top = r["hypotheses"][0]
        self.assertEqual(top["basis"], "공식 매뉴얼")
        self.assertEqual(top["official_refs"], ["TEST PDF 41쪽"])
        states = {i["question"]: i["state"] for i in r["official"]["items"]}
        self.assertEqual(states["배수 호스가 올려져 있나요?"], "tried_failed")  # '내리세요'와 '내려주세요'를 같은 조치로 봄
        self.assertEqual(r["tree"][0]["official"], "TEST PDF 41쪽")  # 안 해본 공식 점검이 먼저
        self.assertIn("1개", r["tree"][0]["check"])

    def test_without_manual_internal_parts_are_assumptions(self):
        r = run(make("UE_unbalance"), with_cases=False)
        self.assertEqual(r["hypotheses"][0]["basis"], "정비 지식(가정)")
        self.assertFalse(r["official"]["items"])

    def test_tree_has_branches(self):
        r = run(make("OE_drain"), with_cases=False)
        step = next(t for t in r["tree"] if t["hyp"] == "drain_filter")
        self.assertTrue(step["found"] and step["then"] and step["else"])
        self.assertEqual(step["rank"], 0)

    def test_new_codes(self):
        fe = run(make("FE_overflow"), with_cases=False)
        self.assertIn("급수밸브", fe["summary"]["top_cause"])
        self.assertEqual(fe["summary"]["urgency"], "높음")
        pe = run(make("PE_sensor", device_history=[]), with_cases=False)
        self.assertIn("수위센서", pe["summary"]["top_cause"])

    def test_previous_visit_shifts_cause_and_warns(self):
        before = run(make("PE_sensor", device_history=[]), with_cases=False)
        after = run(make("PE_sensor"), with_cases=False)  # 지난 방문에서 수위센서 교체 후 재발
        self.assertTrue(before["summary"]["top_cause"].startswith("수위센서(압력센서)"))
        self.assertIn("에어호스", after["summary"]["top_cause"])
        self.assertTrue(any("수리 완료" in f and "재발" in f for f in after["revisit"]["flags"]))
        self.assertTrue(any(a["src"] == "이력" for h in after["hypotheses"] for a in h["against"]))

    def test_unknown_code_falls_back_to_manual(self):
        official = {"code": "TE", "ref": "TEST PDF 41쪽", "items": [
            {"question": "온도 이상이 있나요?", "instruction": "서비스센터에 문의하세요.", "ref": "TEST PDF 41쪽"}]}
        r = run(make("normal", error_code="tE", _noise_complaint=None, official=official), with_cases=False)
        self.assertEqual(r["hypotheses"][0]["id"], "manual_only")
        self.assertEqual(r["hypotheses"][0]["basis"], "공식 매뉴얼")

    def test_visit_form_only_when_requested(self):
        r = run(make("OE_drain"), with_cases=False)
        self.assertNotIn("id='visit'", to_html(r))
        r = run(make("OE_drain", _visit_form={"endpoint": "/tech/x/result", "saved": None}), with_cases=False)
        h = to_html(r)
        self.assertIn("id='visit'", h)
        self.assertIn("value='drain_filter'", h)
        self.assertIn("value='DRAIN_FILTER'", h)


class Warranty(unittest.TestCase):
    def test_status(self):
        t = date(2026, 11, 25)
        self.assertEqual(service_info.warranty("2026-06-01", t)["status"], "무상")
        self.assertTrue(service_info.warranty("2024-01-15", t)["status"].startswith("유상 ("))
        self.assertEqual(service_info.warranty("2014-01-15", t)["status"], "유상")
        self.assertEqual(service_info.warranty(None, t)["status"], "확인 필요")

    def test_free_means_zero_cost(self):
        hyps = [{"cause": "x", "confidence": "높음", "parts": [{"code": "DRAIN_PUMP", "qty": 1}]}]
        est = service_info.estimate(hyps, {"status": "무상"})
        self.assertEqual(est["range"], (0, 0))

    def test_core_part_free_after_one_year(self):
        hyps = [{"cause": "x", "confidence": "높음", "parts": [{"code": "MOTOR_STATOR", "qty": 1}]}]
        est = service_info.estimate(hyps, {"status": "유상 (핵심부품만 무상)"})
        self.assertEqual(est["rows"][0]["parts"], 0)
        self.assertGreater(est["rows"][0]["labor"], 0)


if __name__ == "__main__":
    unittest.main()
