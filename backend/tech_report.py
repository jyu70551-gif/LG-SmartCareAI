"""기사 방문 전 리포트 — 로컬 확인용 연결.

A/S 접수까지 간 상담(Case)을 as_agent(기사 리포트 에이전트) 입력 형식으로 바꿔 리포트를 만든다.
as_agent 폴더 위치는 SMARTCARE_AS_AGENT 환경변수로 바꿀 수 있다 (기본: 저장소의 as_agent/).

실제 기기 로그(ThinQ)가 아직 없어서, 에러코드·증상으로 시연용 가짜 로그 시나리오를 고른다.
"""

import importlib.util
import os
import re
import sys
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

from case_store import Case

ROOT = Path(__file__).resolve().parents[1]
AS_AGENT = Path(os.environ.get("SMARTCARE_AS_AGENT") or ROOT / "as_agent")
CLIPS = AS_AGENT / "out" / "clips"
CODE_SCENARIO = {"OE": "OE_drain", "E3": "OE_drain", "UE": "UE_unbalance", "IE": "IE_intake",
                 "LE": "LE_motor", "LE1": "LE_motor", "AE": "LE_motor"}
NOISE = re.compile(r"소음|소리|진동|덜컹|쿵|웅")
STAGES = ("급수", "세탁", "헹굼", "배수", "탈수")


def available() -> bool:
    return (AS_AGENT / "agent.py").exists()


@lru_cache(maxsize=1)
def _agent():
    # as_agent/agent.py는 팀 backend/agent.py와 파일 이름이 같아서 다른 모듈 이름으로 불러온다.
    if str(AS_AGENT) not in sys.path:
        sys.path.append(str(AS_AGENT))
    spec = importlib.util.spec_from_file_location("as_agent_report", AS_AGENT / "agent.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def to_agent_case(case: Case) -> dict:
    details = case.report_details or {}
    code = (case.error_code or "").upper() or None
    # 상담 중 버튼으로 고른 코드("OE")는 증상 문장이 아니라서 뺀다.
    symptoms = [s for s in [*case.symptoms, case.service_detail]
                if s and s.strip().upper() not in {code, "코드 없음", "코드 확인 어려움"}]
    text = " ".join([*symptoms, details.get("symptom_category", "")])
    scenario = CODE_SCENARIO.get(code or "")
    complaint = None
    if not scenario:
        noisy = details.get("symptom_category") == "소음·진동" or NOISE.search(text)
        scenario = "bearing_noise" if noisy else "normal"
        stage = details.get("cycle_stage")
        complaint = {"stage": stage if stage in STAGES else "탈수"}
    purchase = details.get("purchase_period", "")
    request = dict(case.service_request or {})
    if request.get("preferred_visit_at"):  # 2026-12-02T14:00+09:00 → 2026-12-02 14:00
        request["preferred_visit_at"] = request["preferred_visit_at"][:16].replace("T", " ")
    return {
        **{k: v for k, v in asdict(case).items() if k in (
            "case_id", "model", "category", "device_history", "service_reason", "status")},
        "service_request": request,
        "error_code": code,
        "symptoms": symptoms,
        "actions": [{"instruction": a.get("instruction", ""), "result": a.get("result")} for a in case.actions],
        "purchase_date": purchase if re.fullmatch(r"\d{4}-\d{2}-\d{2}", purchase) else None,
        "_demo_scenario": scenario,
        "_noise_complaint": complaint,
        "recording_consent": True,
    }


def technician_html(case: Case) -> str:
    agent = _agent()
    data = to_agent_case(case)
    try:
        report = agent.run(data, with_cases=True)
    except Exception:  # 유사 사례 데이터·모델이 없으면 그 부분만 빼고 만든다
        report = agent.run(data, with_cases=False)
    report["data_note"] = (f"로컬 확인용. ThinQ 로그는 에러코드·증상으로 고른 시연용 가짜 로그(시나리오 {data['_demo_scenario']}), "
                           "녹음 클립은 데모 클립, 부품 재고·가격·보증 규칙은 가정값. " + report["data_note"])
    return agent.to_html(report)


def clip_bytes(name: str) -> bytes | None:
    if not re.fullmatch(r"[\w-]{1,80}\.mp3", name):
        return None
    path = (CLIPS / name).resolve()
    if path.parent != CLIPS.resolve() or not path.exists():
        return None
    return path.read_bytes()
