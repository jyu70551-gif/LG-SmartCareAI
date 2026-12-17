import re
from pathlib import Path
from zipfile import BadZipFile

from pymupdf import FileDataError

from case_store import Case, now
from guided_checks import GUIDES, TOPICS, checks_for, symptom_topic
from manual_catalog import ERROR_CODES, LABEL_CODES
from manual_symptoms import symptom_steps, topic_of
from manual_search import (MANUAL_ALERTS, MANUALS, display_code, explain_alert, has_manual, known_code,
                           other_manual_alert, reviewed_alert_steps, search_oe, source_location)
from support_knowledge import (TOP_LOADER_DISPLAY_CODES, appliance_type, official_code_reference,
                               official_support_steps)
from washer_guidance import GUIDANCE, basic_guidance


MODEL_LABEL = "제품 라벨에서 ‘모델명’으로 표시된 값을 확인해 알려주시겠어요?"
WASHER_TYPE_CHOICES = {"front_loader": "LG 드럼 세탁기", "top_loader": "LG 통돌이 세탁기",
                       "wash_tower": "LG 워시타워", "mini_washer": "LG 미니세탁기",
                       "unknown": "유형도 확인 어려움"}
WASHER_TYPES = {**WASHER_TYPE_CHOICES, "wash_combo": "LG 워시콤보"}
DISPLAY_ILLUSTRATIONS = {
    "top_loader": "washer-error-display",
    "front_loader": "washer-error-display-front",
    "wash_tower": "washer-error-display-tower",
    "mini_washer": "washer-error-display-mini",
    "wash_combo": "washer-error-display-combo",
}
TOP_LOADER_ACTION_ILLUSTRATIONS = {
    "lower_hose": "drain-hose-down",
    "straighten_hose": "drain-hose-straight",
    "balance_load": "balance-laundry",
    "spread_tangled_load": "balance-laundry",
    "close_door": "washer-door",
    "reclose_door": "washer-door",
    "open_tap": "inlet-tap",
}
ACTION_ILLUSTRATIONS = {
    "lower_hose": "drain-hose-down",
    "straighten_hose": "drain-hose-straight",
    "balance_load": "balance-laundry",
    "spread_tangled_load": "balance-laundry",
    "separate_bedding": "washer-load",
    "reduce_load": "washer-load",
    "close_door": "washer-stopped",
    "reclose_door": "washer-stopped",
    "open_tap": "inlet-tap",
    "straighten_inlet": "inlet-hose",
    "unlock_controls": "washer-controls",
    "clean_tub": "washer-clean-tub",
    "warm_drain_hose": "washer-frozen-hose",
    "top_drain_position": "drain-hose-straight",
    "top_fill_supply": "inlet-tap",
    "top_fill_sensing": "washer-stopped",
    "top_spin_load": "balance-laundry",
    "top_spin_contact": "washer-clear-space",
    "top_spin_net": "balance-laundry",
    "front_drain_position": "drain-hose-straight",
    "front_fill_tap": "inlet-tap",
    "front_fill_hose": "inlet-hose",
    "tower_spin_load": "balance-laundry",
    "tower_spin_amount": "washer-load",
    "tower_drain_hose": "drain-hose-straight",
    "mini_drain_hose": "drain-hose-straight",
    "mini_door_cooldown": "washer-stopped",
}
WASHER_TYPE_PROMPT = "모델명을 몰라도 괜찮아요. 사용 중인 세탁기 유형을 골라 주세요."
# 모델명 대신 말한 제품 유형 (워시타워·워시콤보는 드럼보다 먼저 본다)
WASHER_TYPE_WORDS = (
    ("wash_tower", re.compile(r"워시\s*타워")),
    ("mini_washer", re.compile(r"미니\s*(?:워시|세탁기)|꼬마\s*세탁기")),
    ("front_loader", re.compile(r"드럼|트롬|앞으로\s*여는|앞문")),
    ("top_loader", re.compile(r"통돌이|일반\s*세탁기|위로\s*여는|뚜껑\s*(?:있는|달린)")),
)
MODEL_UNKNOWN = re.compile(r"모르|몰라|모름|못\s*찾|안\s*보|확인.{0,4}(?:어려|힘들|못|안\s*돼)|없어요|지워져")
VISIT_PROMPT = "기사님이 방문해서 제품을 점검하도록 신청할까요? ‘네’ 또는 ‘아니요’로 알려주세요."
CODE_PROMPT = "세탁기 조작부의 디지털 표시창에 에러코드가 있나요? 없으면 ‘코드 없음’이라고 답해 주세요."
OUTCOME_PROMPT = (
    "이 조치를 해보셨나요? ‘해결됐어요’, ‘해봤지만 안 돼요’, "
    "‘아직 안 했어요’, ‘건너뛸래요’ 중 하나로 알려주세요."
)
TERMINAL_STATES = {"resolved", "service_requested", "service_submitted", "service_declined"}
MODEL_PATTERN = re.compile(r"(?<![A-Z0-9])[A-Z]{1,3}[0-9][A-Z0-9-]{3,}(?![A-Z0-9])", re.I | re.ASCII)
CODE_PATTERN = re.compile(
    r"(?<![A-Z0-9])(?:[A-Z]E|[0-9]E|DL|CL|\[L|FF|PF|VS|US|TC[L]?|[A-Z]{1,2}[0-9]{1,2})(?![A-Z0-9])",
    re.I | re.ASCII,
)
# 표시창의 7세그먼트 글자를 옮겨 적을 때 자주 헷갈리는 짝 (숫자 → 영문)
LOOKALIKE = str.maketrans({"0": "O", "1": "I", "5": "S", "Z": "2"})
# 7세그먼트에서 모양이 비슷해 서로 잘못 읽기 쉬운 글자 묶음 (비슷한 코드 후보 순서에만 쓴다)
SEGMENT_GROUPS = ("CGO0D", "EF", "I1L", "S5", "Z2", "B8", "UV", "T7", "HN", "PR")
KEEP_CODE = "표시 그대로예요"
SPACED_CODE = re.compile(r"(?<![A-Z0-9])([A-Z0-9])\s([A-Z0-9])(?:\s([A-Z0-9]))?(?![A-Z0-9])", re.I | re.ASCII)


def code_distance(typed: str, known: str) -> tuple[int, int] | None:
    """한 글자 바뀜·앞뒤 바뀜만 '비슷한 코드'로 본다. (모양 비슷함 우선, 순서) 또는 None."""
    if len(typed) == len(known):
        diff = [i for i, (a, b) in enumerate(zip(typed, known)) if a != b]
        if len(diff) == 1:
            a, b = typed[diff[0]], known[diff[0]]
            return (0 if any(a in g and b in g for g in SEGMENT_GROUPS) else 2, diff[0])
        if len(diff) == 2 and diff[1] == diff[0] + 1 and typed[diff[0]] == known[diff[1]] and typed[diff[1]] == known[diff[0]]:
            return (1, 0)
    return None
HAZARD = re.compile(
    r"타는\s*냄새|탄\s*냄새|연기|불꽃|스파크|감전|누전|전기\s*작업|"
    r"배선|분해|누수|물(?:이|은)?\s*(?:새[요고는어면지]|샙|샌|샐|샜)|물이\s*새|화재|과열|탄내|타는\s*듯"
)
REPEAT = re.compile(r"다시\s*(?:알려|보여|말해|설명)|(?:이전|지난|직전|방금)\s*(?:안내|조치|단계)|"
                    r"어떻게\s*(?:하|해)|방법을?\s*(?:모르|알려)|무슨\s*(?:말|뜻)|뭘\s*(?:하|해)")
NOT_DONE = re.compile(r"아직\s*안|안\s*(?:했|해봤|해\s*봤)|못\s*(?:했|해봤|해\s*봤)|시도\s*전|^아직(?:이요|요)?[.!~ ]*$|"
                      r"이따|나중에")
# 지금 해 보겠다는 말: 기록하지 않고 결과를 기다린다.
LATER = re.compile(r"(?:해|확인해|봐|찾아)\s*볼게|해볼게|잠깐|잠시만|기다려")
SKIPPED = re.compile(r"건너뛰|건너뛸|어려워|어렵|못\s*하겠|시도\s*불가|무서|겁나|위험해\s*보|자신\s*없")
UNRESOLVED = re.compile(r"미해결|안\s*(?:돼|되|됐|해결|빠|들어|돌|켜|멈|열|꺼)|해결\s*(?:안|되지)|여전히|그대로|실패|똑같|"
                        r"아직도|계속\s*(?:떠|나|그래|안)")
# '여전히·그대로·똑같아요'는 해 본 뒤의 말이라 수행한 것으로 본다. ('해결 안 됐어요'만으로는 해 봤는지 다시 묻는다)
AFTER_TRY = re.compile(r"여전히|그대로|똑같|아직도|계속\s*(?:떠|나|그래|안)")
RESOLVED = re.compile(r"해결\s*(?:됐|되었|됨)|이제\s*(?:잘\s*)?(?:돼|되)|잘\s*(?:돼|되|작동)|정상\s*(?:이에요|입니다|작동|으로)|"
                      r"고쳐졌|괜찮아졌|됐(?:어|어요|습니다|네요)?[.!~ ]*$|(?:빠지|들어오|돌아가|켜지)네|(?:빠|들어와|돌아가|켜)져요|"
                      r"사라졌|안\s*(?:떠|나)요")
# 점검 질문에 대한 짧은 대답 (아니요 → 해당 없음, 네 → 해당, 모름 → 확인 어려움)
ANSWER_NO = re.compile(r"^(?:아뇨|아니|ㄴㄴ|노|nope|no)\b|^(?:아뇨|아니|ㄴㄴ)|아닌데|아니에요|아닙니다|안\s*그래|(?:없|않)(?:어요|습니다|아요)|"
                       r"안\s*(?:되어|돼)\s*있", re.I)
ANSWER_YES = re.compile(r"^(?:네|넵|넹|예|응|웅|어|ㅇㅇ|ㅇㅋ|yes|맞|그래|그렇)|맞아|맞습니다|그래요|그런\s*것\s*같|것\s*같아요|"
                        r"있어요|있습니다|있네|돼\s*있|되어\s*있|아마", re.I)
UNSURE = re.compile(r"모르|몰라|확인\s*(?:못|안|이\s*안|하기\s*어려)|어디\s*(?:있|에)|뭐(?:예요|에요|죠|지)|뭔(?:가요|지)|무슨")
TRIED = re.compile(r"해\s*봤|했어|했습|했는데|해\s*보았|시도했|수행했|조치했")

# Match only reviewed customer-facing instructions in the retrieved OE row.
# New or changed manual wording stays out of the dialogue until reviewed.
REVIEWED_ACTIONS = {
    "배수 호스를 내리세요.": ("lower_hose", "배수 호스가 올려져 있나요?"),
    "배수 호스를 내려주세요.": ("lower_hose", "배수 호스가 올려져 있나요?"),
    "배수 호스가 꺾여 굴곡이 생기면 이물질로 인해서 배수가 되지 않으므로 바닥이 고른 장소에 바르게 놓으세요.": (
        "straighten_hose", "배수 호스가 꺾여 있거나 문턱이 높아 내부가 막혀 있나요?"
    ),
}
HOSE_SYMPTOMS = {
    "lower_hose": re.compile(r"호스.{0,16}(?:올려|올라|높게|위에)"),
    "straighten_hose": re.compile(r"호스.{0,16}(?:꺾|접혀|접혔|구부러)"),
}
SYMPTOM_MANUAL_SECTIONS = (
    ("OE", re.compile(r"배수.{0,12}(?:안\s*돼|안\s*되|멈|못)|물이\s*(?:안\s*빠|빠지지)")),
    ("IE", re.compile(r"급수.{0,12}(?:안\s*돼|안\s*되|멈|못)|물이\s*(?:안\s*들어|들어오지)")),
    ("DE", re.compile(r"(?:문|뚜껑).{0,10}(?:안\s*닫|닫히지)")),
    ("DOOR_LOCKED", re.compile(r"(?:문|도어|서랍|뚜껑).{0,10}(?:안\s*열|열리지)")),
    ("UE", re.compile(r"세탁물.{0,12}(?:한쪽.{0,8}치우|뭉쳤|뭉쳐)|"
                       # '탈수가 안 돼요'처럼 탈수 자체가 안 될 때만 (‘탈수 중 배수가 멈췄어요’는 배수 증상)
                       r"탈수(?:가|는|이)?\s*(?:안\s*(?:돼|되|됨)|되지\s*않|못\s*해|잘\s*안)")),
    ("CL", re.compile(r"잠금\s*표시|자물쇠\s*표시|버튼.{0,8}잠(?:금|겨)|잠금.{0,8}버튼|버튼\s*잠금")),
)
SPIN_NOISE = re.compile(r"탈수.{0,20}(?:소음|쿵|덜덜|부딪|진동)|(?:소음|쿵|덜덜|부딪|진동).{0,20}탈수")


def observed_hose_conditions(text: str) -> set[str]:
    if re.search(r"없|않|안\s*(?:올|꺾|접)|모르", text):
        return set()
    return {key for key, pattern in HOSE_SYMPTOMS.items() if pattern.search(text)}


def referenced_actions(archive: Path, model: str) -> list[dict]:
    if model not in MANUALS:
        return reviewed_alert_steps(archive, model, "OE")
    document_id, rows = search_oe(archive, model)
    actions = {}
    for page, excerpt in rows:
        for match in re.finditer(r"^•\s*(.+?(?:\n[^•\n][^\n]*)*?)\.", excerpt, re.MULTILINE):
            # PDF extraction can wrap the middle of the word '장소'.
            instruction = " ".join(match.group(1).split()).replace("장 소", "장소") + "."
            reviewed = REVIEWED_ACTIONS.get(instruction)
            if reviewed and reviewed[1] in " ".join(excerpt[:match.start()].split()):
                action_id, condition = reviewed
                start = excerpt.rfind(condition, 0, match.start())
                actions.setdefault(action_id, {
                    "action_id": action_id,
                    "condition": condition,
                    "instruction": instruction,
                    "source": {
                        "manual_name": f"LG 세탁기 사용설명서 {model}",
                        "filename": MANUALS[model][0],
                        "document_id": document_id,
                        "pdf_page": page,
                        "excerpt": excerpt[start:match.end()] if start >= 0 else match.group(),
                    },
                })
    return list(actions.values())


class SelfCareAgent:
    def __init__(self, archive: Path, model: str | None = None, *, web: bool = False):
        self.case = Case(model=model)
        self.archive = archive
        self.pending = []
        self.condition = None
        self.asked_model = False
        self.asked_code = False
        self.results_only = False
        self.no_displayed_code = False
        self.check_total = 0
        self.suggested_codes = []
        self.web = web

    def start(self) -> str:
        if self.web:
            if self.case.category != "washer" and self.case.model:
                self.case.status = "collecting_report"
                return self.reply(f"{self.case.model}의 증상을 기록해 주세요. 이 제품 유형의 자가조치 매뉴얼은 아직 등록되지 않았어요.")
            if self.case.washer_type and not self.case.model:
                self.asked_code = True
                return self.reply(f"등록한 제품 유형은 {WASHER_TYPES[self.case.washer_type]}예요. " + CODE_PROMPT)
            if not self.case.model:
                self.asked_model = True
                return self.reply(MODEL_LABEL)
            self.asked_code = True
            return self.reply(f"저장된 {self.case.model} 세탁기로 상담을 시작합니다. " + CODE_PROMPT)
        if self.case.model:
            return self.reply(f"등록된 {self.case.model} 세탁기로 상담을 시작합니다. 증상이나 화면의 에러코드를 알려주세요.")
        return self.reply("세탁기에 어떤 문제가 있나요? 증상이나 화면의 에러코드를 알려주세요.")

    def image_washer_type(self) -> str | None:
        if self.case.washer_type:
            return self.case.washer_type
        if self.case.model in MANUALS:
            return "top_loader"
        if self.case.model and self.archive.is_file():
            return appliance_type(self.archive, self.case.model, self.archive.stat().st_mtime_ns)
        return None

    def reply(self, message: str) -> str:
        self.case.add_message("agent", message)
        if self.web and self.case.category == "washer":
            illustration = None
            if message == MODEL_LABEL and self.case.status == "collecting":
                illustration = "washer-model-label"
            elif CODE_PROMPT in message and self.case.status == "collecting":
                illustration = DISPLAY_ILLUSTRATIONS.get(self.image_washer_type())
            elif self.case.status == "awaiting_action_result" and self.case.actions:
                action = self.case.actions[-1]
                # Attach a photo only to the actual instruction, not to later result prompts.
                if action["instruction"] in message:
                    action_id = action["action_id"]
                    illustration = ACTION_ILLUSTRATIONS.get(action_id)
                    if self.image_washer_type() == "top_loader":
                        illustration = TOP_LOADER_ACTION_ILLUSTRATIONS.get(action_id, illustration)
            if illustration:
                self.case.messages[-1]["illustration"] = illustration
        return message

    def handle(self, text: str) -> str:
        self.case.add_message("customer", text)
        if self.case.status in {"collecting_attachments", "service_offered"} and self.web:
            if HAZARD.search(text):
                return self.reply(self.offer_service("safety_concern", "안전 점검이 필요한 증상입니다. 사용을 중지해 주세요."))
            if text == "여기서 상담 끝내기":
                self.case.status = "service_declined"
                return self.reply("방문 신청 없이 상담을 마쳤어요.")
            for topic, label in self.more_checks().items():
                if text == label:
                    self.pending = checks_for(self.image_washer_type(), topic)
                    self.case.service_reason = None
                    self.case.guidance_match = "reviewed"
                    self.check_total = len(self.pending)
                    return self.reply(self.next_action())
            if self.case.status == "collecting_attachments":
                raise ValueError("가능한 점검 항목을 선택해 주세요.")
        if self.case.status in TERMINAL_STATES:
            return self.reply("이 상담은 종료되었습니다.")
        if self.case.status == "collecting_report":
            if (self.web and not self.case.actions and not self.case.service_reason
                    and self.can_guide(text) and not HAZARD.search(text)):
                # 양식 대신 채팅으로 증상을 말해도, 점검할 수 있는 증상이면 바로 안내한다.
                self.case.symptoms.append(text)
                guided = self.symptom_guidance(self.told_symptoms())
                if guided:
                    return self.reply("말씀하신 증상으로 먼저 확인할게요.\n" + guided)
            return self.reply("아래 양식에 상세 증상을 기록해 주세요.")
        if self.case.status == "choosing_washer_type":
            for kind, name in WASHER_TYPE_CHOICES.items():
                if text == name:
                    self.case.washer_type = kind
                    self.case.status = "collecting"
                    self.asked_code = True
                    return self.reply(CODE_PROMPT)
            return self.reply(WASHER_TYPE_PROMPT)
        if self.case.status == "service_offered":
            answer = text.strip(" .!?")
            if answer in {"네", "예", "응", "웅", "연결해 주세요", "연결해주세요"}:
                self.case.status = "service_requested"
                self.case.service_consent_at = now()
                if self.web:
                    return self.reply("기사 방문을 희망하는 날짜와 시간을 선택해 주세요.")
                return self.reply("A/S 연결 요청을 기록했어요. 실제 접수는 아직 진행되지 않았어요.")
            if answer in {"아니", "아니요", "괜찮아요"}:
                self.case.status = "service_declined"
                return self.reply("A/S 연결 없이 상담을 마칠게요.")
            return self.reply(VISIT_PROMPT)
        if HAZARD.search(text):
            self.case.symptoms.append(text)
            return self.reply(self.offer_service(
                "safety_concern", "안전 점검이 필요한 증상입니다. 사용을 중지해 주세요."
            ))
        if self.case.status in {"checking_condition", "awaiting_action_result"}:
            models = {model.upper() for model in MODEL_PATTERN.findall(text)}
            if models - {self.case.model}:
                return self.reply(self.offer_service(
                    "model_changed",
                    "다른 모델명이 확인되어 현재 안내를 중단했어요. 정확한 모델명으로 새 상담을 시작해 주세요.",
                ))
        if REPEAT.search(text) and self.case.status == "awaiting_action_result":
            return self.reply(self.describe(self.case.actions[-1], repeat=True))
        if self.case.status == "checking_condition":
            return self.reply(self.check_condition(text))
        if self.case.status == "awaiting_action_result":
            return self.reply(self.record_result(text))
        return self.reply(self.collect(text))

    def collect(self, text: str) -> str:
        case = self.case
        models = {model.upper() for model in MODEL_PATTERN.findall(text)}
        if case.device_id and models - {case.model}:
            return "현재 상담은 선택한 기기로 진행 중이에요. 다른 기기라면 새 상담에서 선택해 주세요."
        only_model = only_type = False  # 모델명·제품 유형만 답한 입력은 코드나 증상으로 기록하지 않는다
        if not models and self.web and not case.model and not self.asked_code:
            # 'TR14 WK1', 'T R 1 4 W K 1'처럼 띄어 쓴 모델명은 붙여서 본다 (영문·숫자만 있는 입력일 때만).
            joined = re.sub(r"\s+", "", text).upper()
            if re.fullmatch(r"[A-Z0-9 ]{4,40}", text.strip(), re.I | re.ASCII) and MODEL_PATTERN.fullmatch(joined):
                models, only_model = {joined}, True
        if len(models) == 1:
            case.model = models.pop()
        elif self.web and not case.model and not self.asked_code and re.fullmatch(r"[A-Z0-9.-]{2,40}", text, re.I | re.ASCII):
            case.model = text.upper()
        if self.web and case.model and not case.device_id and not has_manual(self.archive, case.model):
            # 'F21WDU-AA', 'F21WDU.AKOR'처럼 뒤에 붙은 세부 표기는 떼고 등록된 매뉴얼 모델로 본다.
            base = re.split(r"[-.]", case.model, maxsplit=1)[0]
            if base != case.model and has_manual(self.archive, base):
                case.model = base
        if self.web and not case.model and not case.washer_type and case.category == "washer":
            kind = next((kind for kind, pattern in WASHER_TYPE_WORDS if pattern.search(text)), None)
            if kind:
                # '통돌이요', '트롬 세탁기' → 모델명 없이 제품 유형으로 진행한다.
                case.washer_type = kind
                only_type = not self.can_guide(text)
            elif MODEL_UNKNOWN.search(text) and not MODEL_PATTERN.search(text):
                case.status = "choosing_washer_type"
                return WASHER_TYPE_PROMPT
        offered, self.suggested_codes = bool(self.suggested_codes), []
        # 비슷한 코드 후보를 보고도 처음 입력한 코드가 맞다고 한 경우: 그 코드로 계속 진행한다.
        keep = offered and text == KEEP_CODE
        codes = set() if keep or only_model else {code.upper() for code in CODE_PATTERN.findall(text)}
        if not codes and self.web and self.asked_code:
            # 'u e'처럼 글자 사이를 띄어 쓴 코드: 붙였을 때 알려진 코드일 때만 받아들인다.
            spaced = {"".join(group).upper() for group in SPACED_CODE.findall(text)}
            codes = {code for code in spaced if self.code_known(code)}
        if self.web and self.asked_code and text in LABEL_CODES:
            codes = {LABEL_CODES[text]}
        if (len(codes) > 1 and self.web and not offered and not case.error_code
                and (self.asked_code or case.model or case.washer_type)):
            # 'dE랑 UE 번갈아 떠요': 한 번에 하나씩 안내하므로 지금 보이는 코드를 고르게 한다 (나머지는 증상 기록에 남는다).
            case.symptoms.append(text)
            self.suggested_codes = [display_code("CL" if code.upper() == "[L" else code.upper())
                                    for code in dict.fromkeys(CODE_PATTERN.findall(text))][:4]
            return ("코드가 여러 개 보이는군요. 말씀하신 내용은 기록해 둘게요.\n"
                    "한 번에 하나씩 확인할게요. 지금 표시창에 보이는 코드(또는 가장 자주 보이는 코드)를 골라 주세요.")
        if len(codes) == 1:
            detected = codes.pop()
            case.error_code = "CL" if detected == "[L" else detected
            case.display_label = text if self.web and text in LABEL_CODES and re.search(r"[가-힣]", text) else None
            case.display_code_status = "reported"
        elif not keep and self.web and self.asked_code and re.fullmatch(r"[A-Z0-9-]{2,12}", text, re.I | re.ASCII):
            case.error_code = text.upper()
            case.display_label = None
            case.display_code_status = "reported"
        read_as = None
        if self.web and case.error_code and not self.code_known(case.error_code):
            alternative = case.error_code.translate(LOOKALIKE)
            if alternative != case.error_code and self.code_known(alternative):
                read_as = f"‘{case.error_code}’는 표시창의 ‘{display_code(alternative)}’로 보고 안내할게요. 다르면 다시 알려 주세요."
                case.error_code = alternative
        if re.search(r"코드\s*(?:는\s*)?(?:없|안\s*보)", text) or text == "코드 확인 어려움":
            self.no_displayed_code = True
            case.error_code = None
            case.display_label = None
            case.display_code_status = "unconfirmed" if text == "코드 확인 어려움" else "not_displayed"
        symptom = "" if keep or only_model or only_type else MODEL_PATTERN.sub("", text).strip()
        if symptom and not re.fullmatch(r"(?:모델(?:명)?\s*(?:은|이)?\s*)?(?:이에요|예요|입니다)?[.! ]*", symptom):
            case.symptoms.append(text)
        if not case.model and not case.washer_type:
            if self.web and text == "모델명 확인 어려움":
                if case.category == "washer":
                    case.status = "choosing_washer_type"
                    return WASHER_TYPE_PROMPT
                if self.no_displayed_code:
                    case.status = "collecting_report"
                    return "에러코드 없이 증상을 판단할게요. 모델명은 미확인으로 두고 상세 증상을 기록해 주세요."
                case.status = "collecting_report"
                return "모델명은 미확인으로 두고 서비스센터가 확인할 증상을 기록해 주세요."
            if self.web:
                return MODEL_LABEL
            if self.asked_model:
                return self.offer_service(
                    "model_unconfirmed", "모델을 확인해야 올바른 매뉴얼을 찾을 수 있어요."
                )
            self.asked_model = True
            return MODEL_LABEL
        if self.web and case.category != "washer":
            case.status = "collecting_report"
            return "이 제품 유형의 자가조치 매뉴얼은 아직 등록되지 않았어요. 서비스센터가 확인할 증상을 기록해 주세요."
        if self.web and (self.no_displayed_code or (self.asked_code and case.error_code is None)):
            case.display_code_status = case.display_code_status or "unconfirmed"
            told = self.told_symptoms()
            if told and self.can_guide(told) and not HAZARD.search(told):
                # '물이 안 빠져요'처럼 이미 증상을 말했으면 다시 적게 하지 않고 바로 해당 점검으로 이어간다.
                guided = self.symptom_guidance(told)
                if guided:
                    return "말씀하신 증상으로 먼저 확인할게요. 표시창 코드는 없는 것으로 기록했어요.\n" + guided
            case.status = "collecting_report"
            return (
                "에러코드 없이 증상을 판단할게요. 문제가 나타난 상황을 적어주시면 "
                "매뉴얼에서 적용할 수 있는 자가조치를 확인할게요."
            )
        if self.web and case.error_code is None and not self.asked_code:
            self.asked_code = True
            told = self.told_symptoms()
            if told and self.can_guide(told):
                # 모델명과 함께 증상을 말했으면 증상을 받아 두었다고 알리고 코드만 묻는다 ('코드 없음'이면 바로 그 증상으로 점검).
                return "말씀하신 증상은 기록해 두었어요. " + CODE_PROMPT
            return CODE_PROMPT
        explanation = None
        guidance = None
        if self.web and case.error_code:
            explanation = explain_alert(case.model, case.error_code, self.archive) if case.model else None
            guidance = basic_guidance(case.error_code)
            if guidance:
                label, meaning, _, service = guidance
                heading = f"{label} · {meaning}"
                if not explanation:
                    explanation = heading
                    if case.model:
                        explanation += "\n이 모델의 매뉴얼에서는 이 표시를 확인하지 못했어요."
                elif case.model not in MANUALS or service:
                    explanation = f"{heading}\n{explanation.partition(' · ')[2]}"
            if not explanation:
                explanation = self.other_manual_explanation(case.error_code)
            if not explanation and not offered:
                similar = self.similar_codes(case.error_code)
                if similar:  # 상태는 'collecting' 그대로: 후보 버튼을 누르거나 다시 입력하면 그 코드로 안내한다.
                    self.suggested_codes = similar
                    listed = ", ".join(f"‘{code}’" for code in similar)
                    question = f"혹시 {listed}인가요?" if len(similar) == 1 else f"혹시 {listed} 중 하나인가요?"
                    return (f"‘{display_code(case.error_code)}’ 코드는 등록된 안내에서 찾지 못했어요. "
                            f"표시창에서 비슷하게 보이는 다른 코드일 수 있어요.\n{question} "
                            f"맞는 코드를 누르거나, 표시가 정확하면 ‘{KEEP_CODE}’를 눌러 주세요.")
            if explanation and read_as:
                explanation = f"{read_as}\n{explanation}"
        if (self.web and case.model and not has_manual(self.archive, case.model)
                and not (guidance and case.guidance_mode == "hybrid")):
            case.status = "collecting_report"
            prompt = f"{case.model} 모델의 매뉴얼은 아직 등록되지 않았어요. 서비스센터가 확인할 증상을 기록해 주세요."
            return f"{explanation}\n\n{prompt}" if explanation else prompt
        if self.web and case.error_code:
            if explanation is None:
                explanation = (f"{case.error_code} · 이 모델의 매뉴얼에서 코드의 의미를 확인하지 못했어요."
                               if case.model else f"{case.error_code} · 등록된 안내에서 뜻을 확인하지 못했어요. 표시가 정확한지 확인해 주세요.")
                explanation += ("\n숫자 0과 영문 O, 1과 I처럼 표시창에서 헷갈리기 쉬운 글자인지 한 번 더 봐 주세요. "
                                "코드가 계속 보이면 전원을 끄기 전에 표시창 사진을 남겨 두면 점검에 도움이 돼요.")
            return explanation + "\n\n" + self.manual_guidance(" ".join(case.symptoms))
        if case.model not in MANUALS:
            return self.offer_service("unregistered_model", f"{case.model} 모델의 매뉴얼은 아직 등록되지 않았어요.")

        symptoms = " ".join(case.symptoms)
        observed = observed_hose_conditions(symptoms)
        if case.error_code != "OE" and not (case.error_code is None and observed):
            if not self.asked_code and not self.no_displayed_code:
                self.asked_code = True
                return CODE_PROMPT if case.error_code is None else (
                    f"말씀하신 {case.error_code}의 조치 근거를 확인하기 어려워요. "
                    "화면에 표시된 코드를 한 번 확인해 주시겠어요?"
                )
            return self.offer_service("no_matching_evidence", "확인한 증상에 맞는 자가조치 근거를 찾지 못했어요.")
        try:
            candidates = referenced_actions(self.archive, case.model)
        except (OSError, KeyError, BadZipFile, FileDataError):
            return self.offer_service("manual_unavailable", "현재 해당 모델의 매뉴얼을 확인할 수 없어요.")
        self.pending = [
            action for action in candidates if case.error_code == "OE" or action["action_id"] in observed
        ]
        if not self.pending and not self.asked_code:
            self.asked_code = True
            return "관련 조치를 확인할 수 없어요. 문제가 발생한 시점이 세탁, 헹굼, 탈수 중 언제였나요?"
        return self.next_action(observed)

    def check_condition(self, text: str) -> str:
        action = self.condition
        answer = text.strip(" .!?")
        if LATER.search(text) and not (ANSWER_YES.search(text) or ANSWER_NO.search(text)):
            return "네, 확인해 보시고 알려 주세요. " + action["condition"]
        if SKIPPED.search(text) or UNSURE.search(text):
            self.record_check(action, "unconfirmed", text)
            if self.web and self.pending:
                return "확인하기 어려운 항목은 넘기고 다음 항목을 확인할게요.\n" + self.next_action()
            return self.request_report_or_service("condition_unconfirmed", "매뉴얼의 점검 조건을 확인하기 어려워요.")
        hose_pattern = HOSE_SYMPTOMS.get(action["action_id"])
        if answer in {"아니", "아니요"} or (hose_pattern and re.search(r"없|안\s*(?:올|꺾|접)|않", text)) or ANSWER_NO.search(text):
            self.record_check(action, "not_applicable", text)
            return self.next_action()
        if (answer in {"네", "예", "응", "웅", "맞아요"} or (hose_pattern and hose_pattern.search(text))
                or (ANSWER_YES.search(text) and not RESOLVED.search(text))):
            self.record_check(action, "confirmed", text)
            return self.offer_action(action)
        if RESOLVED.search(text) and not UNRESOLVED.search(text):
            # 점검 질문 중에 이미 해결됐다고 하면 같은 질문을 되풀이하지 않고 해결로 마친다.
            self.record_check(action, "resolved_before_check", text)
            self.condition = None
            self.case.status = "resolved"
            return "문제가 해결된 것으로 기록했어요. 상담을 마칠게요."
        return action["condition"] + " ‘네’, ‘아니요’, ‘확인 어려워요’ 중 하나로 알려주세요."

    def record_check(self, action: dict, result: str, response: str) -> None:
        self.case.checks.append({
            "action_id": action["action_id"],
            "question": action["condition"],
            "source": action["source"],
            "result": result,
            "customer_response": response,
            "at": now(),
            "symptom_revision": self.case.symptom_revision,
        })

    def record_result(self, text: str) -> str:
        action = self.case.actions[-1]
        short_answer = text.strip(" .!?")
        result = None
        if self.results_only and short_answer in {"네", "예", "응", "웅", "아니", "아니요"}:
            result = "unresolved" if short_answer.startswith("아니") else "resolved"
            performed = True
        elif REPEAT.search(text):
            return self.describe(action, repeat=True)
        elif SKIPPED.search(text):
            result, performed = "skipped", False
        elif LATER.search(text) and not (UNRESOLVED.search(text) or RESOLVED.search(text)):
            return "네, 해 보시고 결과를 알려 주세요. ‘해결됐어요’ 또는 ‘해봤지만 안 돼요’라고 답해 주시면 돼요."
        elif NOT_DONE.search(text):
            action.update(performed=False, result="not_attempted", customer_response=text, responded_at=now())
            self.results_only = False
            return "아직 수행하지 않은 것으로 기록했어요. " + OUTCOME_PROMPT
        elif (UNRESOLVED.search(text) and not TRIED.search(text) and not AFTER_TRY.search(text)
              and action["performed"] is not True):
            self.results_only = False
            return "현재 안내한 조치를 직접 해보셨나요? ‘네’ 또는 ‘아니요’로 알려주세요."
        elif UNRESOLVED.search(text):
            result, performed = "unresolved", True
        elif RESOLVED.search(text):
            result = "resolved"
            performed = True if TRIED.search(text) else action["performed"]
        elif TRIED.search(text) or short_answer in {"네", "예", "응", "웅", "ㅇㅇ", "넵", "넹"}:
            if self.results_only:
                return "문제가 해결됐다면 ‘해결됐어요’, 계속되면 ‘해봤지만 안 돼요’라고 알려주세요."
            action.update(performed=True, customer_response=text, responded_at=now())
            self.results_only = True
            return "수행한 것으로 기록했어요. 이제 문제가 해결됐나요?"
        elif short_answer in {"아니", "아니요"}:
            action.update(performed=False, result="not_attempted", customer_response=text, responded_at=now())
            return "아직 수행하지 않은 것으로 기록했어요. " + OUTCOME_PROMPT
        if result is None:
            return OUTCOME_PROMPT
        action.update(performed=performed, result=result, customer_response=text, responded_at=now())
        self.results_only = False
        if result == "resolved":
            self.case.status = "resolved"
            return "문제가 해결된 것으로 기록했어요. 상담을 마칠게요."
        if result == "skipped":
            detail = "자가조치를 수행하기 어려운 것으로 기록했어요."
            if self.web and self.pending:
                return detail + "\n" + self.next_action()
            return self.request_report_or_service("action_difficult", detail)
        confirmation = "조치를 수행했지만 문제가 계속되는 것으로 기록했어요."
        return confirmation + "\n" + self.next_action()

    def next_action(self, observed=()) -> str:
        if not self.pending:
            has_current_actions = any(item.get("symptom_revision", 0) == self.case.symptom_revision
                                      for item in self.case.actions)
            reason = "actions_exhausted" if has_current_actions else "no_matching_evidence"
            return self.request_report_or_service(reason, "추가로 안내할 수 있는 자가조치 근거가 없어요.")
        action = self.pending.pop(0)
        if action["action_id"] in observed:
            self.record_check(action, "already_reported", "\n".join(self.case.symptoms))
            return self.offer_action(action)
        self.condition = action
        self.case.status = "checking_condition"
        source = action["source"]
        introduction = "LG전자 공식 도움말을 바탕으로 확인할게요." if source.get("source_url") else "매뉴얼에 따라 먼저 확인할게요."
        return (
            f"{introduction} {action['condition']}\n"
            f"출처: {source['manual_name']} ({source['document_id']}), {source_location(source)}\n"
            "‘네’, ‘아니요’, ‘확인 어려워요’ 중 하나로 알려주세요."
        )

    def offer_action(self, action: dict) -> str:
        self.condition = None
        action.update(performed=None, result="pending", offered_at=now(), symptom_revision=self.case.symptom_revision)
        self.case.actions.append(action)
        self.case.status = "awaiting_action_result"
        return self.describe(action)

    def offer_service(self, reason: str, detail: str) -> str:
        self.case.status = "service_offered"
        self.case.service_reason = reason
        return f"{detail} {VISIT_PROMPT}"

    def request_report_or_service(self, reason: str, detail: str) -> str:
        if self.web and not self.case.media_collected_at and not self.case.attachments:
            self.case.service_reason = reason
            if not self.case.service_detail:
                self.case.status = "collecting_report"
                return detail + "\n증상을 아래에 기록해 주세요."
            self.case.status = "collecting_attachments"
            return detail + "\n기사님이 확인할 사진, 영상 또는 녹음이 있으면 첨부해 주세요."
        return self.offer_service(reason, detail)

    def reassess_report(self) -> str:
        case = self.case
        # Preserve earlier attempts while restarting the checks for the corrected symptoms.
        for action in case.actions:
            if action["result"] in {"pending", "not_attempted"}:
                action["result"] = "superseded"
        case.symptom_revision += 1
        case.service_reason = None
        case.service_consent_at = None
        case.media_collected_at = None
        self.condition = None
        self.pending = []
        self.results_only = False
        return self.report_saved("수정한 증상으로 다시 확인할게요.\n")

    def report_saved(self, prefix: str = "") -> str:
        detail = self.case.service_detail or ""
        if HAZARD.search(" ".join([detail, *self.case.report_details.values()])):
            return self.reply(prefix + self.request_report_or_service("safety_concern", "안전 점검이 필요한 증상입니다. 사용을 중지해 주세요."))
        if self.case.service_reason:
            return self.reply(prefix + self.request_report_or_service(
                self.case.service_reason, "추가 점검에 필요한 상세 증상을 기록했어요."
            ))
        return self.reply(prefix + self.manual_guidance(detail))

    def more_checks(self):
        """Offer only applicable, explicitly chosen checks after automatic matching."""
        case = self.case
        if (not self.web or case.category != "washer" or case.guidance_mode != "hybrid" or case.media_collected_at
                or case.status not in {"collecting_attachments", "service_offered"}
                or case.service_reason in {"safety_concern", "model_changed"}
                or HAZARD.search(" ".join([case.service_detail or "", *case.report_details.values()]))):
            return {}
        guides = GUIDES.get(self.image_washer_type(), {})
        return {key: label for key, label in TOPICS.items()
                if key in guides and (not case.error_code or case.error_code == key)}

    def selfcare_card(self):
        if self.case.status == "checking_condition":
            step = self.condition
        elif self.case.status == "awaiting_action_result" and self.case.actions:
            step = self.case.actions[-1]
        else:
            return None
        if not step or "condition" not in step:
            # 확인 질문이 없는 조치(main의 '세탁기 공통 점검' 등)는 카드 대신 일반 답변으로 보여준다.
            return None
        remaining = len(self.pending)
        total = max(self.check_total, remaining + 1)
        return {"title": step.get("title", "제품 상태 확인"), "question": step["condition"],
                "instruction": step["instruction"], "source": step["source"],
                "supplement": step.get("supplement"), "index": total - remaining, "total": total}

    def code_known(self, code: str) -> bool:
        return bool(basic_guidance(code)) or code in LABEL_CODES.values() or known_code(self.archive, code)

    def symptom_guidance(self, told: str) -> str | None:
        """증상만으로 안내할 점검이 있으면 그 안내, 없으면 None (상태를 되돌려 기존처럼 증상 기록을 받는다)."""
        answer = self.manual_guidance(told)
        if self.case.status in {"checking_condition", "awaiting_action_result"}:
            return answer
        self.pending, self.case.service_reason = [], None
        self.case.status = "collecting_report"
        return None

    def told_symptoms(self) -> str:
        """채팅으로 말한 증상 (코드 버튼 문구는 뺀다)."""
        buttons = {"코드 없음", "코드 확인 어려움", "모델명 확인 어려움", KEEP_CODE}
        return " ".join(text for text in self.case.symptoms if text not in buttons)

    def can_guide(self, text: str) -> bool:
        """증상만으로 점검을 시작할 수 있는지: 표시 코드에 해당하는 증상이거나 사용설명서 증상 표의 주제."""
        return bool(self.symptom_section(text) or topic_of(text))

    @staticmethod
    def symptom_section(text: str) -> str | None:
        matches = [section for section, pattern in SYMPTOM_MANUAL_SECTIONS if pattern.search(text)]
        if len(matches) == 1:
            return matches[0]
        return "SPIN_NOISE" if not matches and SPIN_NOISE.search(text) else None

    def similar_codes(self, code: str, limit: int = 4) -> list[str]:
        """처음 보는 코드와 한 글자만 다르거나 앞뒤가 바뀐 등록 코드 (모양이 비슷한 글자, 내 제품 유형 버튼 우선)."""
        buttons = {item.upper() for item in (TOP_LOADER_DISPLAY_CODES if self.case.washer_type == "top_loader" else MANUAL_ALERTS)}
        ranked = []
        for known in sorted(set(GUIDANCE) | ERROR_CODES):
            distance = code_distance(code, known)
            if distance and self.code_known(known):
                ranked.append(((distance[0], known not in buttons, distance[1], known), display_code(known)))
        return [shown for _, shown in sorted(ranked)[:limit]]

    def other_manual_explanation(self, code: str) -> str | None:
        """내 모델 안내에 없는 표시를 다른 LG 세탁기 사용설명서에서 찾아 원문 그대로 보여준다."""
        found = other_manual_alert(self.archive, code, self.case.washer_type, exclude=self.case.model)
        if not found:
            return None
        model, document, location, excerpt = found
        reference = f"PDF {location}쪽" if isinstance(location, int) else f"HTML 도움말 {location}"
        lead = "이 모델의 매뉴얼에서는 이 표시를 찾지 못했어요. " if self.case.model else ""
        return (f"{display_code(code)} · {lead}다른 LG 세탁기 사용설명서({model})에는 이렇게 적혀 있어요.\n"
                f"“{excerpt}” ({document} {reference})\n"
                "모델마다 뜻이 다를 수 있어요. 같은 표시가 계속되면 서비스센터에서 확인해 주세요.")

    def manual_guidance(self, detail: str) -> str:
        self.pending = []
        self.check_total = 0
        observed = observed_hose_conditions(detail)
        code = self.case.error_code
        # A symptom may suggest a manual section without being a reported code.
        matches = [section for section, pattern in SYMPTOM_MANUAL_SECTIONS if pattern.search(detail)]
        section = code or (matches[0] if len(matches) == 1 else None)
        if self.case.category == "washer" and (section or observed) and has_manual(self.archive, self.case.model):
            try:
                if section in {None, "OE"}:
                    self.pending = [action for action in referenced_actions(self.archive, self.case.model)
                                    if section == "OE" or action["action_id"] in observed]
                else:
                    self.pending = reviewed_alert_steps(self.archive, self.case.model, section)
            except (OSError, KeyError, BadZipFile, FileDataError, IndexError):
                self.pending = []
        if self.web and self.case.category == "washer" and self.case.guidance_mode == "hybrid":
            if not section and not observed and not matches:
                section = symptom_topic(detail, self.case.report_details)
            support, match = official_support_steps(
                self.archive, self.case.model, section or ("OE" if observed else None), detail,
                washer_type=self.image_washer_type(),
            )
            # 매뉴얼 묶음 없이도 쓰는 검토 요약이 양쪽에 있다: main의 REVIEWED_ARTICLES(1단계)와 guided_checks(단계별).
            # 같은 주제면 제목·단계가 있는 guided_checks를 쓰고, 그 주제가 없을 때만 main의 검토 규칙을 쓴다.
            guided = [] if self.pending else checks_for(self.image_washer_type(), section or ("OE" if observed else None))
            if guided and all(item["source"].get("knowledge_version") == "reviewed" for item in support):
                support, match = guided, "reviewed"
            self.case.guidance_match = match
            for extra in support:
                if extra["action_id"] in {"top_drain_position", "front_drain_position"}:
                    existing = next((item for item in self.pending if item["action_id"] == "straighten_hose"), None)
                    if existing:
                        existing["supplement"] = extra
                        continue
                self.pending.append(extra)
            if support:
                self.check_total = len(self.pending)
                return self.next_action()
        if (not self.pending and not code and section not in GUIDANCE
                and self.web and self.case.category == "washer"):
            # 코드 없는 증상: 사용설명서 '고장 신고 전 확인하기' 증상 표의 같은 주제 행을 원문 그대로 점검한다.
            topic = topic_of(detail)
            steps, shown = (symptom_steps(self.archive, topic, self.case.model, self.case.washer_type, detail=detail)
                             if topic else ([], None))
            if steps:
                self.pending = steps
                self.check_total = len(self.pending)
                if shown == self.case.model:
                    note = ""
                elif self.case.model:
                    note = (f" {self.case.model} 사용설명서에는 이 증상이 없어 같은 제품 유형의 {shown} 사용설명서 기준이에요. "
                            "모델마다 조금 다를 수 있어요.")
                else:
                    note = f" 모델을 몰라 같은 제품 유형의 {shown} 사용설명서 기준이에요. 모델마다 조금 다를 수 있어요."
                return f"사용설명서의 ‘고장 신고 전 확인하기’ 표에서 같은 증상을 찾았어요.{note}\n" + self.next_action()
        if self.pending:
            self.check_total = len(self.pending)
            return "매뉴얼에 나온 점검 항목을 하나씩 확인할게요.\n" + self.next_action()
        guidance = "적용할 수 있는 자가조치 근거를 찾지 못했어요."
        # 코드가 없어도 증상이 한 가지 표시(OE·IE·dE·UE)에 해당하면 그 공통 점검을 쓴다.
        basic_key = code or (section if section in GUIDANCE else None)
        if self.web and self.case.category == "washer" and self.case.guidance_mode == "hybrid" and basic_key:
            basic = basic_guidance(basic_key)
            if basic:
                _, _, instruction, service = basic
                if not service:
                    return self.offer_action({
                        "action_id": f"basic_{basic_key.lower()}", "instruction": instruction,
                        "source": {"manual_name": "세탁기 공통 점검", "general": True},
                    })
                return self.request_report_or_service(
                    "inspection_required", f"먼저 안전하게 확인해 주세요. {instruction}"
                )
        if self.web and self.case.category == "washer" and self.case.guidance_mode == "hybrid" and code:
            link = official_code_reference(self.archive, self.case.model, code, self.case.washer_type)
            if link:
                guidance += f"\n같은 제품 유형과 표시 코드를 다루는 공식 도움말도 확인할 수 있어요. {link}"
        return self.request_report_or_service(
            "no_matching_evidence", guidance
        )

    def describe(self, action: dict, *, repeat: bool = False) -> str:
        source = action["source"]
        step = sum(item.get("symptom_revision", 0) == self.case.symptom_revision for item in self.case.actions)
        label = "직전 안내" if repeat else f"자가조치 {step}단계"
        if source.get("general"):
            return f"{label}. 세탁기 공통 점검이에요. {action['instruction']}\n{OUTCOME_PROMPT}"
        if action.get("info"):
            return (f"사용설명서 안내예요. {action['instruction']}\n"
                    f"출처: {source['manual_name']} ({source['document_id']}), {source_location(source)}\n"
                    "이 안내로 해결됐나요? ‘해결됐어요’ 또는 ‘해봤지만 안 돼요’로 알려주세요.")
        supplement = action.get("supplement")
        extra = (f"\nLG전자 공식 도움말 보충 안내: {supplement['instruction']}\n"
                 f"출처: {supplement['source']['source_url']}" if supplement else "")
        return (
            f"{label}. {action['instruction']}\n"
            f"출처: {source['manual_name']} ({source['document_id']}), {source_location(source)}\n"
            f"{'안내 근거' if source.get('source_url') else '참고 원문'}:\n{source['excerpt']}{extra}\n{OUTCOME_PROMPT}"
        )
