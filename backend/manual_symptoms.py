"""사용설명서 '고장 신고 전 확인하기'의 증상 표 (에러코드가 없는 증상).

표는 '증상 → 확인 질문(…나요?) → 조치(• …)' 순서다. 질문과 조치는 원문 그대로 쓰고,
고객이 할 수 없거나 위험한 조치(서비스센터·분해·공구·교체·전기 작업)는 빼서 점검 요청으로 넘긴다.
"""
import re
from functools import lru_cache
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import pymupdf

from manual_catalog import _fingerprint, documents_for, labels_for

TROUBLE_PAGE = re.compile(r"고장\s*신고\s*전\s*확인")
NOISE_LINES = re.compile(
    r"^(?:\d{1,3}|증상|원인 및 해결책|원인|해결책|고장\s*신고\s*전\s*확인(?:하기|\s*사항)?|문제 해결하기|사용 관련|"
    r"에러 메시지|와이파이|Wi-?Fi|알아두기|주의|경고|표시부 알림|Max\..*|\*.*|.*다를 수 있습니다\.|제품 사용 중 .*확인(?:해 주|하)세요\.)$"
)
SENTENCE_END = re.compile(r"(?:[.?!)]|요|다)$")
IMPERATIVE = re.compile(r"(?:세요|십시오|주세요)\.?$|(?:세요|십시오)\.\s")
ANSWER_TAIL = re.compile(r"정상|필요하지\s*않|(?:하|주|으)세요\.$|십시오\.$")
# 고객이 직접 하면 안 되는 조치: 이런 문장이 있는 조치는 안내하지 않는다.
UNSAFE = re.compile(r"서비스\s*센터|서비스센터|분해|펜치|공구|드라이버|교체|구입|전기\s*공사|배선|수리\s*업체|"
                    r"시청|군청|플러그를\s*뺀|감전|화재|고정\s*볼트")
# 고객 말과 표의 증상 제목을 같은 주제로 묶는다. 주제가 같을 때만 그 행을 쓴다.
# 여러 주제에 걸리면 앞의 주제를 쓴다 (예: '전원 버튼 눌러도 반응이 없어요'는 버튼보다 전원).
TOPICS = (
    ("power", re.compile(r"(?:전원|세탁기|제품).{0,10}(?:안\s*(?:켜|들어|들와)|켜지지|들어오지|반응이?\s*없)")),
    ("not_start", re.compile(r"(?:작동|동작|시작).{0,6}(?:안\s*(?:돼|되|해)|않|하지\s*않)|안\s*돌아|돌지\s*않|"
                             r"안\s*움직|움직이지\s*않")),
    ("noise", re.compile(r"소음|진동|소리|쿵|덜덜|흔들|쾅|덜컹|끼익|삐걱|윙")),
    ("stops", re.compile(r"멈춰|멈춤|멈추|멈췄|정지(?:해|합|돼|됐|하고)|서\s*버려")),
    ("overflow", re.compile(r"넘쳐|넘치|흘러\s*넘")),
    ("steam", re.compile(r"증기|김이|수증기")),
    ("smell", re.compile(r"냄새|악취|쉰내|퀴퀴|비린내|곰팡")),
    ("suds", re.compile(r"거품|헹굼이\s*안")),
    ("detergent", re.compile(r"(?:세제|유연제).{0,10}(?:남|안\s*(?:들어|녹|투입|줄)|녹지|그대로|투입)|섬유\s*유연제")),
    ("wet", re.compile(r"축축|물기|젖어|젖은|탈수가\s*덜|덜\s*짜")),
    ("time", re.compile(r"시간.{0,8}(?:길|늘|변경|바뀌|달라)|남은\s*시간|오래\s*걸|길어져")),
    ("hot_water", re.compile(r"온수|따뜻한\s*물")),
    ("residue", re.compile(r"찌꺼기|보풀|먼지|이물|가루|묻어\s*나")),
    ("rinse_once", re.compile(r"헹굼이?\s*(?:한\s*번|1회)")),
    ("wifi", re.compile(r"와이파이|wi-?fi|씽큐|thinq|(?:앱|스마트폰|폰).{0,10}연결", re.I)),
    ("button", re.compile(r"(?:버튼|터치).{0,10}(?:안|않|인식|작동하지|먹)")),
)


# 어미·조사처럼 어느 문장에나 나오는 두 글자는 겹침 점수에서 뺀다.
COMMON_BIGRAMS = {"나요", "해요", "어요", "아요", "돼요", "에요", "이에", "가요", "있어", "있나", "리가", "기가", "세탁",
                  "소리", "에서", "는데", "하는", "습니", "니다", "않아", "지않", "되어"}


def _bigrams(text: str) -> set[str]:
    words = re.findall(r"[가-힣]+", text)
    return {word[i:i + 2] for word in words for i in range(len(word) - 1)} - COMMON_BIGRAMS


def topic_of(text: str) -> str | None:
    return next((name for name, pattern in TOPICS if pattern.search(text)), None)


def _blocks(lines):
    """줄바꿈으로 끊긴 문장을 다시 붙인다. 코드 제목(UE, dE 등)은 따로 둔다."""
    current = ""
    for line in lines:
        if not line or NOISE_LINES.match(line):
            continue
        if labels_for(line):
            if current:
                yield current
            current = ""
            yield ("CODE", line)
            continue
        if line.startswith("•") and current:
            yield current
            current = ""
        joined = f"{current}{line}" if current and not current.endswith(" ") else f"{current}{line}"
        # PDF는 단어 중간에서 줄을 바꾸므로 공백 없이 잇되, 원래 띄어 쓴 줄 끝은 유지된다.
        current = joined if not current or re.search(r"[가-힣]$", current) else f"{current} {line}"
        if SENTENCE_END.search(current) and not current.startswith("•"):
            yield current
            current = ""
        elif current.startswith("•") and re.search(r"[.?!)]$", current):
            yield current
            current = ""
    if current:
        yield current


def parse_rows(text: str):
    """한 쪽의 증상 행: (증상 제목, [(질문 또는 None, [조치…])…])."""
    lines = [line.strip() for line in text.splitlines()]
    if not any(TROUBLE_PAGE.search(line) for line in lines[:6]):
        return []
    blocks = [block for block in _blocks(lines)]
    rows, heading, pairs = [], None, []

    def close():
        if heading and pairs:
            rows.append((heading, [pair for pair in pairs if pair[1]]))

    for index, block in enumerate(blocks):
        if isinstance(block, tuple):  # 코드 행은 증상 표가 아니다
            close()
            heading, pairs = None, []
            continue
        nxt = blocks[index + 1] if index + 1 < len(blocks) else None
        nxt_text = nxt if isinstance(nxt, str) else ""
        if block.startswith("•"):
            if pairs:
                pairs[-1][1].append(block.lstrip("• ").strip())
        elif block.endswith("?"):
            if heading:
                pairs.append((block, []))
        elif pairs and pairs[-1][1] and ANSWER_TAIL.search(block):
            pairs[-1][1].append(block)  # '정상이므로 별도 조치가 필요하지 않습니다.'처럼 글머리표 없이 이어진 조치 문장
        elif nxt_text.endswith("?") or (nxt_text and not nxt_text.startswith("•")):
            close()  # 다음이 질문이거나 설명 문장이면 지금 문장은 증상 제목
            heading, pairs = block, []
        elif heading and not pairs:
            pairs.append((None, [block]))  # 질문 없이 '고장이 아닙니다' 같은 설명만 있는 행
    close()
    return rows


@lru_cache(maxsize=4)
def symptom_table(archive: Path, fingerprint) -> dict:
    """문서 ID별 증상 표: {문서 ID: (파일명, 적용 모델, [(쪽, 제목, 행)…])}."""
    tables = {}
    if not archive.is_file():
        return tables
    with ZipFile(archive) as source:
        for filename, document, models, _ in documents_for(archive):
            if not filename.lower().endswith(".pdf") or document in tables:
                continue
            try:
                with pymupdf.open(stream=source.read(filename), filetype="pdf") as pdf:
                    rows = []
                    for page in pdf:
                        for heading, pairs in parse_rows(page.get_text()):
                            if rows and rows[-1][1] == heading:  # 다음 쪽으로 이어진 같은 증상 행은 하나로 합친다
                                rows[-1] = (rows[-1][0], heading, rows[-1][2] + pairs)
                            else:
                                rows.append((page.number + 1, heading, pairs))
            except (BadZipFile, OSError, pymupdf.FileDataError):
                continue
            if rows:
                tables[document] = (filename, models, rows)
    return tables


def tables_for(archive: Path) -> dict:
    archive, fingerprint = _fingerprint(archive)
    return symptom_table(archive, fingerprint)


# 모델을 모를 때 쓰는 제품 유형별 대표 사용설명서 (증상 표가 가장 온전한 최신 문서)
REPRESENTATIVE = {"top_loader": "MFL71831208", "front_loader": "MFL71792833"}


def _type_of(filename: str) -> str | None:
    """파일명 모델 첫 글자로 본 제품 유형 (T: 통돌이, F: 드럼). 미니워시·워시콤보 등은 None."""
    return {"T": "top_loader", "F": "front_loader"}.get(filename[:1])


def _steps_from(document, table, topic, detail, limit, shown_model):
    filename, _, rows = table
    said = _bigrams(detail)
    matching = [row for row in rows if topic_of(row[1]) == topic]
    # 고객 말과 겹치는 낱말이 많은 증상 행부터 (예: '탈수할 때 덜덜' → '탈수 시 쿵쾅…' 행이 '급수 중 쇳소리' 행보다 먼저)
    # 겹침이 같으면 점검 항목이 많은(대표적인) 행부터
    matching.sort(key=lambda row: (-len(said & (_bigrams(row[1]) | _bigrams(" ".join(q or "" for q, _ in row[2])))),
                                   -len(row[2])))
    steps, seen = [], set()
    for page, heading, pairs in matching:
        for question, answers in pairs:
            # 질문이 섞여 들어간 문장(표가 깨져 읽힌 경우)과 고객이 하면 안 되는 조치는 뺀다.
            safe = [answer for answer in answers if not UNSAFE.search(answer) and "?" not in answer]
            # 질문 없이 설명만 있는 행('배수 후 제품이 정지합니다' → 고장이 아닙니다)은 증상 제목으로 확인한다.
            condition = question or f"‘{heading}’ 이런 경우인가요?"
            if not safe or condition in seen or len(steps) >= limit:
                continue
            seen.add(condition)
            steps.append({
                "action_id": f"manual_{topic}_{len(steps) + 1}", "condition": condition, "instruction": " ".join(safe),
                # 할 일 없이 '고장이 아닙니다/정상'만 알려 주는 행은 조치가 아니라 안내로 보여 준다.
                "info": not any(IMPERATIVE.search(answer) for answer in safe),
                "source": {"manual_name": f"LG 세탁기 사용설명서 {shown_model}", "filename": filename,
                           "document_id": document, "pdf_page": page,
                           "excerpt": "\n".join([heading, *([question] if question else []),
                                                 *(f"• {answer}" for answer in answers)])},
            })
    return steps


def symptom_steps(archive: Path, topic: str, model: str | None, washer_type: str | None,
                  limit: int = 4, detail: str = "") -> tuple[list[dict], str | None]:
    """주제가 같은 증상 행의 (확인 질문, 조치)를 점검 항목으로 만든다. (항목, 쓴 문서의 모델) 또는 ([], None).

    내 모델 문서 → (모델을 모르거나 내 모델 문서에 그 증상이 없으면) 같은 제품 유형의 대표 문서 → 같은 유형의 다른 문서 순서.
    내 모델이 아닌 문서를 쓰면 쓴 문서의 모델명을 돌려준다.
    """
    try:
        tables = tables_for(archive)
    except (OSError, BadZipFile):
        return [], None
    own = next((doc for doc, (_, models, _) in tables.items() if model and model in models), None)
    if own:
        steps = _steps_from(own, tables[own], topic, detail, limit, model)
        if steps:
            return steps, model
    kind = washer_type or (_type_of(model) if model else None)
    others = sorted((doc for doc, table in tables.items() if doc != own and _type_of(table[0]) == kind),
                    key=lambda doc: (doc != REPRESENTATIVE.get(kind or ""), -len(tables[doc][2]), doc))
    for document in others:
        shown = tables[document][0].split("_", 1)[0]
        steps = _steps_from(document, tables[document], topic, detail, limit, shown)
        if steps:
            return steps, shown
    return [], None
