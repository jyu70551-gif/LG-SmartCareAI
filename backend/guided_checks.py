"""Short, product-specific checks for the web app when local source bundles are absent."""

import re

from support_knowledge import (
    FRONT_DRAIN, FRONT_FILL, MINI_DOOR, MINI_DRAIN, RULES, TOP_CODES, TOP_NOISE,
    TOWER_BALANCE, TOWER_DRAIN,
)

FRONT_NOISE = "solutions-20151499687605"
FRONT_WASH = "solutions-1001279"
FRONT_CODES = "solutions-1001261"

# These are reviewed summaries of the linked LG articles. Only the named product
# types use them. Keep model-dependent button sequences in the manual path.
BALANCE = ("balance_load", "세탁물 쏠림", "빨랫감이 한쪽에 뭉쳐 있나요?",
           "일시정지하고 통이 멈춘 뒤 문 잠금이 풀릴 때까지 기다려 주세요. "
           "뭉친 옷을 풀어 고르게 펼친 뒤 문을 닫고 다시 탈수해 보세요.")
NET = ("laundry_net", "세탁망 사용", "세탁망 하나만 넣었나요?",
       "통이 멈추고 잠금이 풀리면 세탁망 안을 3분의 2 이하로 채워 주세요. "
       "함께 세탁할 수 있는 일반 옷과 고르게 섞어 주세요.")
OBJECT = ("loose_object", "주머니와 세탁통", "주머니나 통 안에 동전 같은 물건이 보이나요?",
          "전원을 끄고 통이 멈춘 뒤 잠금이 풀리면 주머니와 통 안을 살펴보세요. "
          "쉽게 집을 수 있는 물건만 꺼내세요. 틈에 끼어 있으면 억지로 빼지 마세요.")
CONTACT = ("nearby_items", "주변 물건", "세탁기가 주변 물건에 부딪히나요?",
           "작동을 멈추고 가까이 있는 가벼운 물건을 치워 주세요. 세탁기나 고정된 가구는 옮기지 마세요.")
TAP = ("open_tap", "수도꼭지", "급수 호스가 연결된 수도꼭지가 잠겨 있나요?",
       "수도꼭지를 열고 물이 들어오는지 확인해 주세요. 잘 돌아가지 않으면 무리하게 돌리지 마세요.")
HOSE = ("straighten_inlet", "급수 호스", "급수 호스가 눌리거나 꺾여 있나요?",
        "작동을 멈춘 뒤 손이 닿는 곳의 꺾인 부분만 펴 주세요. 호스를 빼거나 기기를 움직이지 마세요.")
DRAIN = ("straighten_hose", "배수 호스", "보이는 배수 호스가 눌리거나 꺾여 있나요?",
         "작동을 멈춘 뒤 손이 닿는 곳의 꺾인 부분만 펴 주세요. 호스를 빼거나 기기를 움직이지 마세요.")
DOOR = ("close_door", "문 닫힘", "문이 덜 닫혔거나 옷이 걸려 있나요?",
        "통이 멈추고 잠금이 풀리면 문에 걸린 옷을 안으로 넣고 다시 닫아 주세요. 문이 걸리면 힘을 주지 마세요.")


def reviewed(key, title):
    """Reuse the existing approved wording for this specific LG product."""
    _, _, _, _, _, condition, instruction = RULES[key]
    return key, title, condition, instruction


TOWER_STEPS = (reviewed("tower_spin_load", "세탁물 쏠림"), reviewed("tower_spin_amount", "세탁물 양"))
TOPICS = {
    "SPIN_NOISE": "탈수 소음·진동", "OBJECT": "달그락 소리", "UE": "탈수 불균형",
    "IE": "물이 안 들어와요", "OE": "물이 안 빠져요", "DE": "문이 안 닫혀요",
    "DOOR_LOCKED": "문이 안 열려요",
}
GUIDES = {
    "top_loader": {
        "SPIN_NOISE": (TOP_NOISE, (BALANCE, CONTACT, OBJECT)),
        "OBJECT": (TOP_NOISE, (OBJECT, CONTACT)),
        "UE": (TOP_CODES, (BALANCE, NET)),
        "IE": (TOP_CODES, (TAP, HOSE)),
        "OE": (TOP_CODES, (DRAIN,)),
        "DE": (TOP_CODES, (DOOR,)),
    },
    "front_loader": {
        "SPIN_NOISE": (FRONT_NOISE, (BALANCE, CONTACT, OBJECT)),
        "OBJECT": (FRONT_WASH, (OBJECT,)),
        "UE": (FRONT_CODES, (BALANCE, NET)),
        "IE": (FRONT_FILL, (TAP, HOSE)),
        "OE": (FRONT_DRAIN, (DRAIN,)),
        "DE": (FRONT_CODES, (DOOR,)),
    },
    "wash_tower": {
        "UE": (TOWER_BALANCE, TOWER_STEPS),
        "OE": (TOWER_DRAIN, (reviewed("tower_drain_hose", "배수 호스"),)),
    },
    "mini_washer": {
        "OE": (MINI_DRAIN, (reviewed("mini_drain_hose", "배수 호스"),)),
        "DOOR_LOCKED": (MINI_DOOR, (reviewed("mini_door_cooldown", "문 잠금"),)),
    },
}


def symptom_topic(detail, fields):
    stage = fields.get("cycle_stage", "")
    category = fields.get("symptom_category", "")
    text = re.sub(r"\s+", "", detail)
    if re.search("동전|달[그각]락|딸그락|달그닥|금속음", text):
        return "OBJECT"
    if re.search("물(?:이|을)?(?:안빠|안나가|빠지지|그대로|고여)|배수(?:가)?안", text):
        return "OE"
    if re.search("물(?:이)?(?:안들어|안받아|들어오지)|급수(?:가)?안", text):
        return "IE"
    if re.search("불균형|한쪽.{0,6}(?:쏠|몰|치우)|탈수(?:가)?안", text):
        return "UE"
    if ("탈수" in text or stage == "탈수") and (
            category == "소음·진동" or re.search("쿵|진동|소리|소음|덜덜|텅텅|흔들|덜컹", text)):
        return "SPIN_NOISE"
    if category == "급수·배수 이상":
        return {"급수": "IE", "배수": "OE"}.get(stage)
    return None


def checks_for(product, topic):
    spec = GUIDES.get(product, {}).get(topic)
    if not spec:
        return []
    source_id, steps = spec
    return [
        {"action_id": key, "title": title, "condition": question, "instruction": instruction,
         "source": {"manual_name": "LG전자 스스로 해결", "document_id": source_id,
                    "source_url": "https://www.lge.co.kr/support/" + source_id,
                    "knowledge_version": "reviewed", "excerpt": TOPICS[topic] + " · " + title}}
        for key, title, question, instruction in steps
    ]
