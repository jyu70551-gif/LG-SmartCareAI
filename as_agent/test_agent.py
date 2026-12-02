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
                for part in ("한 줄 브리핑", "추정 원인", "보증·예상 비용", "현장 점검 순서", "ThinQ 로그"):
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
