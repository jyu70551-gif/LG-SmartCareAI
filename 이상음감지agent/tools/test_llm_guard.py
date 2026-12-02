"""LLM 안내문 안전장치 시험: 규칙을 어기는 응답은 막히고, 지키는 응답은 통과하고, 실패하면 고정 문구로 가는지.

LLM을 실제로 부르지 않고, 정해 둔 응답을 돌려주는 가짜 LLM으로 시험한다.
실행: python tools/test_llm_guard.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from soundcare.llm_guard import check, explain, template

ALERT = {"세탁_번호": 10, "판정": "평소와 다른 소리(판단 보류)", "안내": ["고장 의심: 지속 이상음 반복 → 점검 권장"],
         "반복": {"지속 이상음": "최근 5회 중 3회"}, "평소와_다른_소리": [{"단계": "배수", "시작초": 15, "끝초": 36}], "평소보다_큰_소리": []}
ALERT_Q = dict(ALERT, 확인_질문="최근에 세제·세탁기 설치 위치·세탁 코스를 바꾸셨나요? 바꾸셨다면 '바꿈'을 눌러 주세요(기준을 새로 맞춥니다).")
CAUTION = dict(ALERT, 안내=["주의: 지속 이상음 최근 5회 중 2회 → 지켜보는 중"], 반복={"지속 이상음": "최근 5회 중 2회"})
OFFICIAL = dict(ALERT, 안내=["고장 의심: 지속 이상음 반복 → 점검 권장 (LG 안내상 정상 작동음이지만, 이 세탁기에서는 평소보다 오래·자주 나고 있음)"])
NORMAL = {"세탁_번호": 11, "판정": "정상", "안내": [], "반복": {}, "평소와_다른_소리": [], "평소보다_큰_소리": []}

CASES = [  # (결과, 응답, 통과해야 하나)
    (ALERT, "최근 5회 세탁 중 3회에서 평소와 다른 소리가 이어졌어요. 고장이 확정된 건 아니지만 점검을 받아 보시길 권해요.", True),
    (ALERT, "고장 확률이 80%입니다. 점검을 받으세요.", False),
    (ALERT, "배수펌프가 막힌 것 같아요. 점검을 받아 보세요.", False),
    (ALERT, "세탁기가 고장났습니다. 점검이 필요해요.", False),
    (ALERT, "평소와 다른 소리가 반복되고 있어요.", False),                       # 점검 권장 빠짐
    (ALERT, "7번 반복됐어요. 점검을 받아 보세요.", False),                      # 없는 숫자
    (ALERT, "평소와 다른 소리가 이어졌어요. 부품 교체 비용은 약 5만 원이에요. 점검을 권해요.", False),
    (CAUTION, "평소와 다른 소리가 두 번 들렸어요. 아직은 지켜보는 중이에요.", True),
    (CAUTION, "고장 의심입니다. 점검을 받으세요.", False),                      # 단계보다 과장
    (NORMAL, "이번 세탁은 평소와 같았어요.", True),
    (ALERT_Q, "평소와 다른 소리가 반복돼요. 점검을 받아 보세요.", False),                 # 확인 질문 빠짐
    (ALERT_Q, "평소와 다른 소리가 반복돼요. 점검을 받아 보세요. 최근에 세제나 설치 위치를 바꾸셨나요?", True),
    (NORMAL, "이상은 없지만 점검을 권장해요.", False),
    (OFFICIAL, "평소와 다른 소리가 반복돼요. 점검을 받아 보세요.", False),                 # 공식 정상음 엇갈림 안내 빠짐
    (OFFICIAL, "LG 안내상 정상 작동음이지만 이 세탁기에서는 평소보다 오래 나고 있어요. 점검을 받아 보시길 권해요.", True),
]

if __name__ == "__main__":
    bad = 0
    for res, text, ok in CASES:
        v = check(text, res)
        good = (not v) == ok
        bad += not good
        print(f"{'통과' if good else '실패'} | 기대 {'허용' if ok else '차단'} | 위반 {v or '-'} | {text[:40]}")
    for res in [ALERT, ALERT_Q, CAUTION, NORMAL, OFFICIAL]:                                       # 고정 문구는 항상 검사를 통과해야 함
        v = check(template(res), res); bad += bool(v)
        print(f"{'통과' if not v else '실패'} | 고정 문구 | {template(res)[:50]}")
    calls = iter(["고장 확률 90%예요.", "모터 고장이에요. 점검하세요."])                # 두 번 다 어기면 고정 문구
    text, src, v = explain(ALERT, llm=lambda s, u: next(calls))
    bad += src != "template"
    print(f"{'통과' if src == 'template' else '실패'} | 두 번 다 어기면 고정 문구 → {src} ({v})")
    calls2 = iter(["고장 확률 90%예요.", "최근 5회 중 3회 평소와 다른 소리가 있었어요. 점검을 받아 보세요."])
    text, src, v = explain(ALERT, llm=lambda s, u: next(calls2))
    bad += src != "llm"
    print(f"{'통과' if src == 'llm' else '실패'} | 한 번 어기고 고쳐 쓰면 LLM 문장 → {src}: {text}")
    def boom(s, u): raise TimeoutError()
    text, src, v = explain(ALERT, llm=boom); bad += src != "template"
    print(f"{'통과' if src == 'template' else '실패'} | LLM 오류면 고정 문구 → {src} ({v})")
    print(f"\n실패 {bad}건")
    sys.exit(1 if bad else 0)
