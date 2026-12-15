"""기사 방문 전 리포트 — 로컬 확인용 연결.

A/S 접수까지 간 상담(Case)을 as_agent(기사 리포트 에이전트) 입력 형식으로 바꿔 리포트를 만든다.
as_agent 폴더 위치는 SMARTCARE_AS_AGENT 환경변수로 바꿀 수 있다 (기본: 저장소의 as_agent/).

- 실제 기기 로그(ThinQ)가 아직 없어서, 에러코드·증상으로 시연용 가짜 로그 시나리오를 고른다.
- 공식 근거: 상담 앱이 쓰는 모델별 사용설명서(manuals.zip)에서 해당 코드 항목을 꺼내 리포트에 붙인다.
- 방문 결과: 기사가 리포트 페이지에서 남긴 결과를 <상담 저장 폴더>/visits/<상담번호>.json에 저장한다.
  상담 기록(Case) 구조는 바꾸지 않고, 같은 기기의 다음 리포트를 만들 때 이력에 붙인다.
"""

import html
import importlib.util
import json
import os
import re
import sys
from dataclasses import asdict
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

from case_store import Case, now

ROOT = Path(__file__).resolve().parents[1]
AS_AGENT = Path(os.environ.get("SMARTCARE_AS_AGENT") or ROOT / "as_agent")
CLIPS = AS_AGENT / "out" / "clips"
CODE_SCENARIO = {"OE": "OE_drain", "E3": "OE_drain", "UE": "UE_unbalance", "IE": "IE_intake",
                 "LE": "LE_motor", "LE1": "LE_motor", "FE": "FE_overflow", "PE": "PE_sensor"}
NOISE = re.compile(r"소음|소리|진동|덜컹|쿵|웅")
STAGES = ("급수", "세탁", "헹굼", "배수", "탈수")
OUTCOMES = {"fixed", "parts_pending", "not_fixed", "no_fault"}
REPRODUCED = {"yes", "no", "na"}
NEXT_CODE_ROW = re.compile(r"^[A-Za-z]{1,3}[0-9A-Za-z]{0,3}(?:,\s*[A-Za-z]{1,3}[0-9A-Za-z]{0,3})*\s")
CASE_ID = re.compile(r"[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}")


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


@lru_cache(maxsize=1)
def _uc2():
    """as_agent의 소리 감지 리포트 모듈(sound_report, crosscheck).
    두 모듈은 `agent`라는 이름으로 as_agent/agent.py를 불러오므로, 불러오는 동안만 그 이름을 as_agent 쪽으로 돌려 둔다."""
    agent = _agent()
    saved = sys.modules.get("agent")
    sys.modules["agent"] = agent
    try:
        import crosscheck
        import sound_report
    finally:
        if saved is not None:
            sys.modules["agent"] = saved
        else:
            sys.modules.pop("agent", None)
    return sound_report, crosscheck


# ---------------------------------------------------------------- 공식 매뉴얼 근거

def _items(text: str, ref: str) -> list[dict]:
    """'질문? • 조치. 질문2? • 조치2.' 형식의 매뉴얼 행을 (질문, 조치) 목록으로."""
    sentences = re.split(r"(?<=[.?])\s+", " ".join(text.replace("•", " ").split()))
    items = []
    for sentence in sentences:
        if NEXT_CODE_ROW.match(sentence):
            break  # 다음 코드의 행(예: "dE1, dEz 세탁기 문을…")이 이어 붙은 경우
        if sentence.endswith("?"):
            items.append({"question": sentence, "instruction": "", "ref": ref})
        elif items and sentence:
            items[-1]["instruction"] = (items[-1]["instruction"] + " " + sentence).strip()
    return [i for i in items if i["instruction"]]


def _manual_rows(archive: Path, model: str, code: str):
    """모델 매뉴얼에서 코드 항목 행: [(위치, 본문)]. 위치는 PDF 쪽 번호(int) 또는 HTML 토픽."""
    from manual_catalog import catalog_for, catalog_rows
    from manual_search import ALERT_PAGES, ALERT_SUMMARIES, MANUALS, ROW_ALIASES, ROW_MARKER

    entry = catalog_for(archive).get(model)
    if entry:
        rows = [(loc, body) for loc, _, body in catalog_rows(archive, entry, code)]
        return entry[1], rows
    if model not in MANUALS or code not in ALERT_SUMMARIES:
        return None, []
    from zipfile import ZipFile
    import pymupdf
    filename, document_id = MANUALS[model]
    page = ALERT_PAGES[model][ALERT_SUMMARIES[code][1]]
    with ZipFile(archive) as manuals:
        pdf = manuals.read(filename)
    with pymupdf.open(stream=pdf, filetype="pdf") as document:
        text = "\n".join(line.strip() for line in document[page - 1].get_text().splitlines())
    markers = list(ROW_MARKER.finditer(text))
    for index, marker in enumerate(markers):
        label = marker.group()
        if ROW_ALIASES.get(label, label.upper()) == code or code in label.upper().split():
            end = markers[index + 1].start() if index + 1 < len(markers) else len(text)
            return document_id, [(page, text[marker.end():end])]
    return document_id, []


def official_for(model: str | None, code: str | None, archive: Path | None = None) -> dict | None:
    """해당 모델·코드의 공식 매뉴얼 점검 항목. 매뉴얼이 없거나 항목을 못 찾으면 None."""
    if not model or not code:
        return None
    from cli import DEFAULT_ARCHIVE
    from manual_search import explain_alert
    archive = archive or DEFAULT_ARCHIVE
    if not Path(archive).exists():
        return None
    code = code.upper()
    try:
        document_id, rows = _manual_rows(archive, model, code)
        meaning = explain_alert(model, code, archive)
    except Exception:  # 매뉴얼 파일 손상·형식 차이: 공식 근거 없이 리포트를 만든다
        return None
    items = []
    for location, body in rows:
        ref = f"{document_id} PDF {location}쪽" if isinstance(location, int) else f"{document_id} HTML 도움말 {location}"
        items += _items(body, ref)
    if not items and not meaning:
        return None
    refs = list(dict.fromkeys(i["ref"] for i in items))
    return {"code": code, "document": f"LG 세탁기 사용설명서 {model}", "ref": ", ".join(refs), "meaning": meaning, "items": items}


# ---------------------------------------------------------------- 방문 결과

def _visit_path(store_dir: Path, case_id: str) -> Path:
    if not CASE_ID.fullmatch(case_id):
        raise ValueError("상담 번호가 올바르지 않아요.")
    return Path(store_dir) / "visits" / f"{case_id}.json"


def load_visit(store_dir: Path, case_id: str) -> dict | None:
    try:
        return json.loads(_visit_path(store_dir, case_id).read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return None


def save_visit(store_dir: Path, case: Case, payload: dict) -> dict:
    """기사 입력을 검증해 저장한다. 잘못된 입력은 ValueError(사용자 안내 문구)."""
    if case.status != "service_submitted":
        raise ValueError("A/S 접수된 상담만 방문 결과를 기록할 수 있어요.")
    report = _report(case, store_dir)
    causes = {h["id"]: h["cause"] for h in report["hypotheses"]}
    parts = {p["code"]: p["name"] for h in report["hypotheses"] for p in h["parts"]}
    cause_id, cause_text = payload.get("cause_id"), payload.get("cause_text") or ""
    if not isinstance(cause_text, str) or len(cause_text.strip()) > 100:
        raise ValueError("기타 원인은 100자까지 입력할 수 있어요.")
    if cause_id == "other":
        if not cause_text.strip():
            raise ValueError("기타를 골랐다면 확인한 원인을 적어 주세요.")
        cause = cause_text.strip()
    elif cause_id in causes:
        cause = causes[cause_id]
    else:
        raise ValueError("확인한 원인을 골라 주세요.")
    replaced = payload.get("parts_replaced") or []
    if not isinstance(replaced, list) or len(replaced) > 10 or any(p not in parts for p in replaced):
        raise ValueError("교체한 부품을 목록에서 다시 골라 주세요.")
    if payload.get("reproduced") not in REPRODUCED:
        raise ValueError("현장 재현 여부를 골라 주세요.")
    if payload.get("outcome") not in OUTCOMES:
        raise ValueError("방문 결과를 골라 주세요.")
    note = payload.get("note") or ""
    if not isinstance(note, str) or len(note) > 500:
        raise ValueError("메모는 500자까지 입력할 수 있어요.")
    visit ={"case_id": case.case_id, "cause_id": cause_id, "cause": cause,
             "parts_replaced": list(dict.fromkeys(replaced)), "parts_replaced_names": [parts[p] for p in dict.fromkeys(replaced)],
             "reproduced": payload["reproduced"], "outcome": payload["outcome"], "note": note.strip(),
             "recorded_at": now()}
    path = _visit_path(store_dir, case.case_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as temporary:
        temp = Path(temporary.name)
    try:
        temp.write_text(json.dumps(visit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    return visit


# ---------------------------------------------------------------- 리포트

def to_agent_case(case: Case, store_dir: Path | None = None) -> dict:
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
        scenario = "bearing_noise" if noisy and not code else "normal"
        stage = details.get("cycle_stage")
        complaint = {"stage": stage if stage in STAGES else "탈수"} if not code else None
    purchase = details.get("purchase_period", "")
    request = dict(case.service_request or {})
    if request.get("preferred_visit_at"):  # 2026-12-02T14:00+09:00 → 2026-12-02 14:00
        request["preferred_visit_at"] = request["preferred_visit_at"][:16].replace("T", " ")
    history = []
    for h in case.device_history or []:
        visit = load_visit(store_dir, h.get("case_id", "")) if store_dir and h.get("case_id") else None
        history.append({**h, "visit": visit} if visit else h)
    return {
        **{k: v for k, v in asdict(case).items() if k in ("case_id", "model", "category", "service_reason", "status")},
        "device_history": history,
        "service_request": request,
        "error_code": code,
        "symptoms": symptoms,
        "actions": [{"instruction": a.get("instruction", ""), "result": a.get("result")} for a in case.actions],
        "purchase_date": purchase if re.fullmatch(r"\d{4}-\d{2}-\d{2}", purchase) else None,
        "official": official_for(case.model, code),
        "_demo_scenario": scenario,
        "_noise_complaint": complaint,
        "recording_consent": True,
    }


def _sound_report(case: Case, store_dir: Path | None = None) -> dict:
    """소리 감지 알림 → 챗봇 → 방문 예약 요청으로 접수된 상담 (backend/sound_service.py)."""
    sound_report, crosscheck = _uc2()
    sa = case.sound_alert or {}
    scenario = sa.get("demo_scenario")
    # 시연: 시나리오로 소리 기록을 다시 읽는다(시뮬레이터 실시간 진단은 상담 기록에 남긴 sessions).
    # 실서비스는 smartcare_server API로 sa["session_ids"]를 조회한다.
    if sa.get("sessions"):
        sessions = sa["sessions"]
        device = sound_report._device(sa["device_id"]) if sa.get("device_id") else {"device_id": None, "model": case.model, "purchase_date": None}
    elif scenario in sound_report.SCENARIOS:
        sessions, device = sound_report.SCENARIOS[scenario]()
    else:
        raise ValueError("소리 감지 기록을 찾을 수 없어요.")
    cross = crosscheck.check(sessions, device)
    req = case.service_request or {}
    report = sound_report.build(sessions, device, cross=cross, request={
        "preferred_visit_at": (req.get("preferred_visit_at") or "")[:16].replace("T", " ") or None,
        "callback_phone": req.get("callback_phone")})
    report["case_id"] = f"상담 {case.case_id[:8]} · 소리 알림 예약"
    if store_dir:
        report["visit_form"] = {"endpoint": f"/tech/{case.case_id}/result", "saved": load_visit(store_dir, case.case_id)}
    return report


def _report(case: Case, store_dir: Path | None = None) -> dict:
    if case.sound_alert:
        return _sound_report(case, store_dir)
    agent = _agent()
    data = to_agent_case(case, store_dir)
    if store_dir:
        data["_visit_form"] = {"endpoint": f"/tech/{case.case_id}/result", "saved": load_visit(store_dir, case.case_id)}
    try:
        report = agent.run(data, with_cases=True)
    except Exception:  # 유사 사례 데이터·모델이 없으면 그 부분만 빼고 만든다
        report = agent.run(data, with_cases=False)
    report["data_note"] = (f"로컬 확인용. ThinQ 로그는 에러코드·증상으로 고른 시연용 가짜 로그(시나리오 {data['_demo_scenario']}), "
                           "녹음 클립은 데모 클립, 부품 재고·가격·보증 규칙은 가정값. " + report["data_note"])
    return report


def technician_html(case: Case, store_dir: Path | None = None) -> str:
    return _agent().to_html(_report(case, store_dir))


def clip_bytes(name: str) -> bytes | None:
    if not re.fullmatch(r"[\w-]{1,80}\.(?:mp3|wav)", name):
        return None
    path = (CLIPS / name).resolve()
    if path.parent != CLIPS.resolve() or not path.exists():
        return None
    return path.read_bytes()


# ---------------------------------------------------------------- 방문 KPI (팀 PRD KPI-07·08)

def _time(value: str | None):
    try:
        return datetime.fromisoformat(value) if value else None
    except ValueError:
        return None


def visit_kpis(store_dir: Path) -> dict:
    """이 PC에 기록된 방문 결과 기준 첫 방문 수리 완료율과 30일 내 재방문율.

    - 첫 방문 수리 완료율: 방문 결과가 있는 상담 중 '수리 완료'의 비율.
    - 30일 내 재방문율: '수리 완료' 상담 중, 같은 기기 상담이 30일 안에 다시 A/S 접수된 비율.
    """
    store_dir = Path(store_dir)
    visits = {}
    for path in (store_dir / "visits").glob("*.json"):
        try:
            v = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        visits[v.get("case_id")] = v
    later = {}
    for path in store_dir.glob("*.json"):
        try:
            c = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if c.get("status") != "service_submitted":
            continue
        for h in c.get("device_history") or []:
            later.setdefault(h.get("case_id"), []).append(_time(c.get("created_at")))
    fixed = [v for v in visits.values() if v.get("outcome") == "fixed"]
    revisit = []
    for v in fixed:
        done = _time(v.get("recorded_at"))
        if done and any(t and 0 <= (t - done).days <= 30 for t in later.get(v["case_id"], [])):
            revisit.append(v)
    rate = lambda a, b: round(len(a) / len(b) * 100, 1) if b else None
    return {"visits": len(visits), "fixed": len(fixed), "first_visit_fix_rate": rate(fixed, list(visits.values())),
            "revisit_30d": len(revisit), "revisit_30d_rate": rate(revisit, fixed),
            "by_outcome": {o: sum(v.get("outcome") == o for v in visits.values()) for o in sorted(OUTCOMES)}}


def kpi_html(store_dir: Path) -> str:
    k = visit_kpis(store_dir)
    css = getattr(_agent(), "CSS", "")
    pct = lambda x: "-" if x is None else f"{x}%"
    label = {"fixed": "수리 완료", "parts_pending": "부품 대기", "not_fixed": "수리 못 함", "no_fault": "이상 없음"}
    rows = "".join(f"<tr><td>{label[o]}</td><td class='num'>{n}</td></tr>" for o, n in k["by_outcome"].items())
    return ("<!doctype html><html lang='ko'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>방문 결과 KPI</title><style>{css}</style></head><body><main>"
            "<div class='top'><strong>방문 결과 KPI</strong><span>이 PC에 기록된 방문 결과 기준 · 시연용</span></div>"
            "<h1>첫 방문 수리 완료율 · 30일 내 재방문율</h1>"
            "<div class='stats' style='margin-top:18px'>"
            f"<div>기록된 방문<b>{k['visits']}건</b></div>"
            f"<div>첫 방문 수리 완료율 (KPI-07)<b>{pct(k['first_visit_fix_rate'])}</b></div>"
            f"<div>30일 내 재방문율 (KPI-08)<b>{pct(k['revisit_30d_rate'])}</b></div></div>"
            f"<table style='max-width:420px'><tr><th>방문 결과</th><th class='num'>건수</th></tr>{rows}</table>"
            "<p class='muted' style='margin-top:18px'>첫 방문 수리 완료율 = 수리 완료 ÷ 기록된 방문. "
            "30일 내 재방문율 = 수리 완료 후 30일 안에 같은 기기로 다시 A/S 접수된 비율. "
            f"{html.escape('실제 서비스 데이터가 아니라 이 PC의 시연 기록만 셉니다.')}</p></main></body></html>")
