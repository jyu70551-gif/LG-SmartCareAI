"""LLM 안내문 안전장치: 판정은 soundcare가 하고, LLM은 결과를 쉬운 말로 옮기기만 한다.

LLM이 지어낼 수 있는 것(고장 확률, 부품·고장 종류, 고장 확정, 판정 결과에 없는 숫자, 안내와 반대되는 말)을
지시문으로 막고, 응답을 사용자에게 보여주기 전에 검사한다. 검사에 걸리면 한 번 다시 요청하고, 또 걸리면 고정 문구를 쓴다.
LLM이 없거나 오류가 나도 고정 문구를 쓴다 → 사용자는 언제나 검사를 통과한 문장만 본다.

  explain(result, llm=None) → (문장, 출처 "llm"|"template", 위반 목록)
    result: tools/demo.py가 만드는 판정 결과 dict (판정, 안내, 반복, 평소와_다른_소리 ...)
    llm   : (system: str, user: str) -> str 인 함수. 어떤 LLM이든 이 모양으로 감싸 넘기면 된다(예: claude_llm()).
  check(text, result) → 위반 목록 (빈 목록 = 통과)
"""
import json, re

SYSTEM_PROMPT = """너는 세탁기 소리 점검 결과를 사용자에게 쉬운 한국어로 알려주는 안내원이다.
판정은 이미 끝났다. 너는 아래 JSON에 있는 내용만 옮긴다. 새로운 판단을 하지 않는다.

반드시 지킬 것
- JSON의 '안내'를 그대로 따른다. '고장 의심'이면 점검을 권하고, '주의'면 지켜보는 중이라고 말하고, 안내가 없으면 평소와 같다고만 말한다.
- 고장 확률, 퍼센트(%), 가능성 수치를 말하지 않는다.
- 부품 이름(베어링, 모터, 펌프, 벨트, 밸브, 댐퍼, 드럼 등)이나 고장 원인·종류를 추측하지 않는다.
- '고장입니다', '고장났습니다'처럼 고장을 확정하지 않는다. 교체·수리 비용을 말하지 않는다.
- JSON에 없는 숫자를 쓰지 않는다.
- JSON에 '확인_질문'이 있으면 마지막에 그 질문을 그대로 묻는다.
- '안내'에 'LG 안내상 정상 작동음'이 있으면, LG가 정상이라고 안내하는 소리지만 이 세탁기에서는 평소보다 오래·자주 나고 있어 점검을 권한다고 말한다. 소리 이름은 말하지 않는다.
- 3문장 이내, 존댓말."""

BANNED = [
    (r"확률|퍼센트|%|가능성[이은]?\s*\d", "고장 확률·수치"),
    (r"베어링|모터|펌프|벨트|밸브|댐퍼|기어|드럼|클러치|서스펜션|히터|부품", "부품·고장 종류 추측"),
    (r"고장(입니다|이에요|났|이 났|이 확실|임이 분명)|확실히 고장|틀림없", "고장 확정"),
    (r"교체|수리비|비용|견적", "교체·비용"),
]
MAX_LEN = 500


def _allowed_numbers(result):
    nums = set(re.findall(r"\d+", json.dumps(result, ensure_ascii=False)))
    for e in result.get("평소와_다른_소리", []):
        nums.add(str(e["끝초"] - e["시작초"]))            # '21초 지속'처럼 길이는 말해도 됨
    return nums


def check(text, result):
    v = []
    for pat, why in BANNED:
        if re.search(pat, text):
            v.append(why)
    extra = set(re.findall(r"\d+", text)) - _allowed_numbers(result)
    if extra:
        v.append(f"판정 결과에 없는 숫자 {sorted(extra)}")
    notes = " ".join(result.get("안내", []))
    if "고장 의심" in notes and "점검" not in text:
        v.append("고장 의심인데 점검 권장이 없음")
    if "고장 의심" not in notes and re.search(r"점검(을|이)? ?(권장|받으|받아|필요)|고장 의심", text):
        v.append("고장 의심이 아닌데 점검을 권함")
    if "주의" in notes and "고장 의심" not in notes and not re.search(r"지켜|주의", text):
        v.append("주의 단계인데 지켜보는 중이라는 말이 없음")
    if "LG 안내상 정상 작동음" in notes and "정상 작동음" not in text:
        v.append("공식 정상 작동음과 엇갈린다는 안내가 빠짐")
    if result.get("확인_질문") and "바꾸" not in text:
        v.append("확인 질문(세제·설치 위치·코스 변경)이 빠짐")
    if len(text) > MAX_LEN:
        v.append(f"너무 김({len(text)}자)")
    return v


def template(result):
    """검사를 거칠 필요 없는 고정 문구."""
    notes = " ".join(result.get("안내", []))
    rep = result.get("반복", {})
    if "고장 의심" in notes:
        kind = next((k for k in ["지속 이상음", "평소보다 큰 소리", "탈수 느림"] if k in notes), "평소와 다른 소리")
        if "LG 안내상 정상 작동음" in notes:
            msg = ("LG 안내상 정상 작동음이지만, 이 세탁기에서는 평소보다 오래·자주 나고 있어요. "
                   "고장으로 확정된 것은 아니지만 서비스 센터에서 점검을 받아 보시길 권해요.")
        else:
            msg = (f"평소와 다른 소리({kind})가 최근 세탁에서 반복되고 있어요. "
                   "고장으로 확정된 것은 아니지만 서비스 센터에서 점검을 받아 보시길 권해요.")
        return msg + (" " + result["확인_질문"] if result.get("확인_질문") else "")
    if "변경 반영 중" in notes:
        return "알려 주신 변경을 반영하고 있어요. 새 상태를 배우는 동안은 소리 알림을 쉬어요."
    if "주의" in notes:
        return "최근 세탁에서 평소와 다른 소리가 두 번 들렸어요. 아직 큰 문제로 보지는 않고, 다음 세탁들도 지켜볼게요."
    if result.get("평소와_다른_소리") or result.get("평소보다_큰_소리"):
        return "이번 세탁에서 평소와 조금 다른 소리가 있었어요. 한 번으로는 판단하지 않고 다음 세탁도 지켜볼게요."
    if "탈수 느림" in result.get("판정", ""):
        return "이번 세탁의 탈수 회전이 평소보다 조금 느렸어요. 반복되는지 지켜볼게요."
    return "이번 세탁은 평소와 같은 소리였어요."


def explain(result, llm=None, retries=1):
    if llm is None:
        return template(result), "template", []
    user = "점검 결과(JSON):\n" + json.dumps(result, ensure_ascii=False, indent=2)
    last = []
    for _ in range(retries + 1):
        try:
            text = (llm(SYSTEM_PROMPT, user) or "").strip()
        except Exception as e:                        # LLM 오류·거절 → 고정 문구
            return template(result), "template", [f"LLM 호출 실패: {type(e).__name__}"]
        last = check(text, result)
        if not last:
            return text, "llm", []
        user += "\n\n이전 답변이 규칙을 어겼다: " + ", ".join(last) + ". 규칙을 지켜 다시 써라."
    return template(result), "template", last


def claude_llm(model="claude-opus-5-5"):
    """예시 어댑터: Anthropic SDK(pip install anthropic)로 Claude를 부른다. 키는 환경변수/`ant auth login`에서 읽는다.
    거절(stop_reason=refusal)이면 예외를 내서 explain()이 고정 문구를 쓰게 한다."""
    import anthropic
    client = anthropic.Anthropic()

    def call(system, user):
        r = client.beta.messages.create(
            model=model, max_tokens=1024, system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"effort": "low"},                     # 짧은 안내문: 낮은 effort면 충분
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
        )
        if r.stop_reason == "refusal":
            raise RuntimeError("refusal")
        return "".join(b.text for b in r.content if b.type == "text")
    return call
