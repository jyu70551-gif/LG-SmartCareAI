"""ThinQ 로그 + 소리 분석 + 고객 상담 + 공식 매뉴얼 + 이전 방문 결과를 대조해
원인 후보, 지참 부품, 긴급도, 현장 진단 분기를 낸다.

규칙 기반이다(rules.py). 근거(evidence)를 출처와 함께 모두 남겨서 기사가 판단을 검증할 수 있게 한다.
부품·재고는 더미 카탈로그.
"""
import signals
from rules import RULES, pick

PARTS = {  # 코드: (이름, 더미 재고 — 담당 센터 기준)
    "DRAIN_FILTER": ("배수필터(잔수 필터)", 12),
    "DRAIN_PUMP": ("배수펌프", 3),
    "DRAIN_HOSE": ("배수호스", 8),
    "DAMPER": ("댐퍼(쇼크업소버)", 0),
    "SPRING": ("서스펜션 스프링", 6),
    "INLET_VALVE": ("급수밸브", 4),
    "INLET_HOSE": ("급수호스", 7),
    "HALL_SENSOR": ("홀센서", 5),
    "MOTOR_STATOR": ("모터 고정자(DD모터)", 1),
    "CLUTCH": ("클러치(통돌이)", 2),
    "BEARING_KIT": ("베어링 세트(앞·뒤)", 2),
    "OIL_SEAL": ("오일씰", 2),
    "PRESSURE_SENSOR": ("수위센서(압력센서)", 3),
    "AIR_HOSE": ("수위센서 에어호스", 5),
    "MAIN_PCB": ("메인 PCB", 1),
}
HAZARD_WORDS = ("타는", "탄 냄새", "연기", "불꽃", "스파크", "감전", "누전", "누수", "물이 새")
OFFICIAL = "공식 매뉴얼"
KNOWLEDGE = "정비 지식(가정)"


def _part(code, why, qty=1):
    name, stock = PARTS[code]
    return {"code": code, "name": name, "qty": qty, "why": why, "stock": stock, "stock_ok": stock >= qty}


def _val(x, s):
    return x(s) if callable(x) else x


def _official_match(rule, items):
    """원인 후보와 같은 내용을 다루는 공식 매뉴얼 항목."""
    kws = rule["official_kw"]
    # 조치 문장까지 보면 "이물질로 인해서 배수가…" 같은 곁말에 걸리므로 질문 문장만 본다.
    return [i for i in items if kws and any(k in i.get("question", "") for k in kws)]


def _hypothesis(rule, s, common):
    score, ev, against = rule["prior"], [], []
    for cond, w, text, src in rule["evidence"]:
        if not cond(s):
            continue
        item = {"src": src, "text": _val(text, s), "w": w}
        (against if w < 0 else ev).append(item)
        score += w
    score = round(min(max(score, 0.02), 0.95), 2)
    official = _official_match(rule, s["official"])
    for o in official:
        ev.append({"src": "매뉴얼", "text": f"{o['question']} → {o['instruction']} ({o['ref']})", "w": 0})
    parts = [_part(*p) for p in _val(rule["parts"], s)]
    return {
        "id": rule["id"], "cause": _val(rule["cause"], s), "score": score,
        "basis": OFFICIAL if official else KNOWLEDGE,
        "official_refs": sorted({o["ref"] for o in official}),
        # 예전 리포트·테스트 호환: evidence는 문장 목록
        "evidence": common + [e["text"] if e["src"] in ("로그", "정비") else f"{e['src']}: {e['text']}" for e in ev]
                    + [f"반대 근거({e['src']}): {e['text']}" for e in against],
        "evidence_detail": [{"src": "로그", "text": c, "w": 0} for c in common] + ev,
        "against": against,
        "parts": parts,
    }


def _unknown_code(s):
    """규칙 표에 없는 코드: 공식 매뉴얼 안내만으로 리포트를 만든다."""
    refs = sorted({i["ref"] for i in s["official"]})
    ev = [{"src": "매뉴얼", "text": f"{i['question']} → {i['instruction']} ({i['ref']})", "w": 0} for i in s["official"]]
    return [{"id": "manual_only", "cause": f"{s['code']} 코드 — 진단 규칙 미등록", "score": 0.3,
             "basis": OFFICIAL if refs else KNOWLEDGE, "official_refs": refs,
             "evidence": [e["text"] for e in ev] or ["이 코드의 진단 규칙과 공식 매뉴얼 항목이 아직 없음 — 현장 점검으로 판단"],
             "evidence_detail": ev or [{"src": "정비", "text": "진단 규칙 미등록", "w": 0}],
             "against": [], "parts": []}]


def _tree(key, s, hyps):
    """현장 진단 분기: 고객이 아직 안 해본 공식 점검을 먼저, 그다음 규칙 표의 분기."""
    steps = []
    todo = [o for o in s["official"] if o["state"] in ("not_offered", "not_done")]
    if todo:
        refs = ", ".join(sorted({o["ref"] for o in todo}))
        steps.append({"check": f"고객이 아직 안 해본 공식 점검 {len(todo)}개 먼저 확인 (공식 매뉴얼 점검 항목 표)",
                      "found": "해당 항목 있음", "then": "매뉴얼 조치로 해결되는지 확인 → 해결되면 고객에게 같은 상황의 자가조치를 안내하고 종료",
                      "else": "다음 단계", "hyp": None, "official": refs,
                      "why": " / ".join(o["question"] for o in todo[:4]) + (" 외" if len(todo) > 4 else "")})
    rank = {h["id"]: i for i, h in enumerate(hyps)}
    for t in (RULES[key]["tree"] if key else []):
        steps.append({**t, "official": None, "why": None,
                      "cause": next((h["cause"] for h in hyps if h["id"] == t["hyp"]), None),
                      "rank": rank.get(t["hyp"])})
    return steps


def diagnose(case, log, sound, hist):
    s = signals.extract(case, log, sound, hist)
    common = []
    code, lc = s["customer_code"], s["log_code"]
    if code and lc and code != lc:
        common.append(f"고객이 말한 코드 {code}와 ThinQ 로그 코드 {lc}가 다름 → 표시창 오독 가능성, 로그 코드 기준으로 판단")
    if code and not lc:
        common.append(f"고객은 {code}를 봤다고 했으나 최근 로그에는 에러 기록 없음 → 간헐 발생 가능성")

    key = pick(s)
    hyps = [_hypothesis(r, s, common) for r in RULES[key]["hypotheses"]] if key else _unknown_code(s)
    hyps.sort(key=lambda h: -h["score"])
    for h in hyps:
        h["confidence"] = "높음" if h["score"] >= 0.65 else "중간" if h["score"] >= 0.4 else "낮음"

    c = s["code"]
    hazard = any(w in s["symptom"] for w in HAZARD_WORDS) or case.get("service_reason") == "safety_concern"
    water_left = c in ("OE", "E3", "FE") or (not log.empty and log.iloc[-1].water_level > 30 and log.iloc[-1].error_code)
    if hazard:
        urgency, why = "긴급", "안전 위험 표현이 있음 — 사용 중지 안내 완료 후 우선 배정"
    elif water_left or c in ("LE", "LE1"):
        urgency, why = "높음", "코스가 멈춰 세탁물이 젖은 채 통에 남아 있음"
    elif hyps[0]["id"] == "normal":
        urgency, why = "낮음", "이상 근거 부족 — 방문 전 영상 상담 먼저"
    else:
        urgency, why = "보통", "사용은 가능하나 증상이 진행 중"

    parts = {}
    for h in hyps:
        if h["confidence"] == "낮음":
            continue
        for p in h["parts"]:
            parts.setdefault(p["code"], {**p, "for": h["cause"], "basis": h["basis"]})
    tree = _tree(key, s, hyps)
    repro = []
    if key == "NOISE":
        repro = [f"무부하·저속에서는 재현이 안 될 수 있음 → 세탁물 2kg 이상 넣고 탈수 단독 코스로 {int(s['max_rpm'] * 0.8)}rpm 이상에서 확인",
                 "현장에서 재현 안 되면 첨부된 녹음 클립(아래)과 진동 추세로 판단"]
    return {"code_used": c, "rule": key, "rule_title": RULES[key]["title"] if key else "규칙 미등록 코드",
            "hypotheses": hyps, "urgency": urgency, "urgency_reason": why,
            "parts_to_bring": list(parts.values()),
            "onsite_checks": [t["check"] for t in tree], "tree": tree, "reproduce": repro,
            "official": s["official"], "visits": s["visits"]}
