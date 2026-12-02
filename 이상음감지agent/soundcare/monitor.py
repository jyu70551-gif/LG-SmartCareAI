"""기기 1대 모니터: 세탁마다 ②-c(지속 이상음) + ②-b(탈수 rpm) → ⑤ 반복 집계 → 안내.

안내 종류
  정상             : 사건 없음
  평소와 다른 소리 : ②-c 사건(M_EVENT창 이상 지속). 고장 확정 아님, 판단 보류
  평소보다 큰 소리 : ②-c 보조 음량 사건(config.LEVEL_ON일 때). 판단 보류
  탈수 느림        : ②-b
  주의            : 같은 종류 사건이 최근 세탁 5회 중 2회 → "지켜보는 중" 안내 (고장 의심 아님)
  고장 의심        : 같은 종류 사건이 최근 세탁 5회 중 3회 → 점검 권장 (고장 종류는 말하지 않음)
  기준 수집 / 재수집 : 판정하지 않음
  변경 반영 중      : 사용자가 '세제 바꿈/세탁기 옮김/새 코스'를 알렸거나 고장 의심 질문에 '예'라고 답한 뒤 ADAPT_WASHES회.
                     그 세탁을 새 '평소'로 기준에 넣고 소리 알림을 쉰다 (user_change / answer_change)
  ②-a와 엇갈림     : 소리 고장 의심 근거가 된 최근 세탁의 사건 구간이 ②-a(팀원 모델)가 'LG 공식 정상 작동음'으로 본 구간과 겹치면
                     "LG 안내상 정상 작동음이지만 이 세탁기에서는 평소보다 오래·자주 남 → 점검 권장"으로 안내 (2026-12-02 결정)
"""
from .baseline import CumulativeBaseline
from .rpm import RpmBaseline
from .events import RepeatCounter

OFFICIAL_NOTE = "LG 안내상 정상 작동음이지만, 이 세탁기에서는 평소보다 오래·자주 나고 있음"
CHANGE_QUESTION = "최근에 세제·세탁기 설치 위치·세탁 코스를 바꾸셨나요? 바꾸셨다면 '바꿈'을 눌러 주세요(기준을 새로 맞춥니다)."
SOUND_KINDS = ["지속 이상음", "평소보다 큰 소리"]


class WasherMonitor:
    def __init__(self, rpm_model_centers=None, safety=True, base_washes=None, recent_washes=None, refit_every=None, lag=None, max_run=None, freeze=None, course_aware=None, course_min=None, course_learn=None):
        self.sound = CumulativeBaseline(safety=safety, base_washes=base_washes, recent_washes=recent_washes, refit_every=refit_every, lag=lag, max_run=max_run,
                                        freeze=freeze, course_aware=course_aware, course_min=course_min, course_learn=course_learn)
        self.rpm = RpmBaseline(rpm_model_centers)
        self.rep = RepeatCounter()
        self.pending_question = False
        self.overlap = {}                       # 세탁 번호 → ②-a 공식 정상음과 사건 구간이 겹쳤나

    def add_wash(self, wid, when, F, start, stage, rpms, level=None, course=None, official=None):
        """F/start/stage: 3초 창 특징·시작초·단계 번호, rpms: 정속 구간 rpm 목록, when: 세탁 시작 시각(datetime),
        level: 3초 창 음량 dB(선택, config.LEVEL_ON일 때 '평소보다 큰 소리' 판정).
        official: ②-a 결과 [(시작초, 끝초, 공식 소음 이름)] — LG 공식 정상 작동음으로 본 구간(선택)."""
        s = self.sound.step(wid, F, start, stage, level, course)
        r = self.rpm.step(wid, rpms)
        out = dict(wash=wid, when=when, sound_role=s["role"], sound_events=s["events"], level_events=s["level_events"],
                   rpm_role=r["role"], rpm_score=r.get("score"), slow=bool(r.get("slow")), alerts=[])
        ov = sorted({n for a, b, n in (official or []) for x, y, _ in s["events"] if a < y and b > x})
        self.overlap[wid] = bool(ov)
        if ov:
            out["official_overlap"] = ov
        if s["role"] == "course_learn":
            out["alerts"].append("처음 쓰는 코스: 평소와 달라도 이번 세탁은 알림을 내지 않아요")
        if s["role"] == "adapt":
            out["alerts"].append(f"변경 반영 중: 새 상태를 배우는 중 (남은 세탁 {s['adapt_left']}회)")
        if s.get("recollect_started"):
            out["alerts"].append("기준 재수집 (평소와 다른 소리가 계속됨 — 설치·환경 변화 확인)")
        for kind, hit in [("지속 이상음", bool(s["events"])), ("평소보다 큰 소리", bool(s["level_events"])), ("탈수 느림", out["slow"])]:
            if self.rep.add(kind, when, wid, hit):
                recent = self.rep.recent(kind) if kind in SOUND_KINDS else []
                if any(self.overlap.get(w) for w in recent):
                    out["alerts"].append(f"고장 의심: {kind} 반복 → 점검 권장 ({OFFICIAL_NOTE})"); out["official_note"] = True
                else:
                    out["alerts"].append(f"고장 의심: {kind} 반복 → 점검 권장")
                if kind in SOUND_KINDS:
                    out["question"] = CHANGE_QUESTION; self.pending_question = True
            elif self.rep.caution(kind):
                out["alerts"].append(f"주의: {kind} 최근 5회 중 2회 → 지켜보는 중")
        out["verdict"] = ("기준 수집" if s["role"] == "base" else "기준 재수집" if s["role"] == "recollect" else "변경 반영 중" if s["role"] == "adapt" else "처음 쓰는 코스(알림 없음)" if s["role"] == "course_learn"
                          else "평소와 다른 소리(판단 보류)" if s["events"] else "평소보다 큰 소리(판단 보류)" if s["level_events"] else "정상")
        if out["slow"]:
            out["verdict"] += " + 탈수 느림"
        return out

    def user_change(self, what="사용자 변경"):
        """앱 버튼 '세제 바꿈 / 세탁기 옮김 / 새 코스': 다음 ADAPT_WASHES회를 새 '평소'로 배우고 소리 반복 집계를 초기화."""
        self.sound.adapt()
        for k in SOUND_KINDS:
            self.rep.reset(k)
        self.pending_question = False
        return f"{what} 반영: 다음 세탁 몇 회는 새 상태를 배우고 그동안 소리 알림을 쉬어요."

    def answer_change(self, changed):
        """고장 의심과 함께 물은 질문에 대한 답. 예 → user_change, 아니오 → 점검 권장 유지."""
        self.pending_question = False
        return self.user_change("최근 변경") if changed else "알려 주셔서 감사해요. 점검 권장은 그대로예요."
