"""②+ 소리 중복 집계와 ⑤ 반복 집계 — 공통 로직.

역할 분담
  ②-a LG 공식 소음 판정(17종 → 공식 안내문): 다른 팀원 모델
  ②-b 탈수 회전 속도 판정, ②-c 비공식 소리(정상 작동 확인·미확인 이상음 보류): 내 담당
  이 모듈은 어느 판정에서 나온 탐지든 같은 규칙으로 센다. 공식 소음 사건에도 쓸지는 팀 합의 [확인 필요].

용어
  탐지 창(window)  ② 소리 판정의 최소 단위 (이상 소리: 3초 창, 회전 속도: 정속 구간 1개)
  발생(occurrence) 같은 소리가 끊김 없이 이어진 창들을 합친 1회. 간격 ≤ GAP_S 이면 같은 발생으로 본다.
  사건(event)      세탁 1회 × 소리 1종. 그 세탁 안의 발생 횟수(count)를 가진다. → 알림은 사건당 1번.
  반복(⑤)          기간 T 안에서 같은 고장형 소리의 사건이 있었던 세탁 수 ≥ N 이면 고장 의심.

모순 해결
  - 한 소리가 여러 창에 걸쳐도 1회로 합친다(중복 제거, 팀 FR-039).
  - 떨어져서 다시 난 소리는 횟수로 센다(중복 집계).
  - ⑤는 세탁 단위로만 센다. 한 세탁 안의 반복은 count(심한 정도)로만 남는다.
  - ⑤에는 고장형 소리의 사건만 들어간다. 정상·미확인·보류는 사건을 만들지 않는다(팀 FR-048).
"""
import _paths  # noqa: F401  experiments 하위 폴더를 import 경로에 추가
from dataclasses import dataclass, field
from datetime import datetime, timedelta

GAP_S = 6          # 같은 발생으로 이어 붙일 최대 간격(초) [확인 필요]
N_REPEAT = 3       # ⑤ 반복 기준: 기간 T 안 사건이 있었던 세탁 수 [확인 필요]
T_DAYS = 14        # ⑤ 관찰 기간(일) [확인 필요]

# 소리 목록: 유형 = 조치형(이물질 등, 반복 시 재안내) / 고장형(반복 시 고장 의심)  [팀 결정 필요]
SOUND_TYPE = {"slow_spin": "고장형"}


@dataclass
class Detection:            # ② 소리 판정 결과 1건 (탐지 창)
    t_start: float          # 세탁 시작 기준 초
    t_end: float
    sound: str              # 지원 소리 코드 또는 'normal' / 'unknown' / 'hold'
    stage: str              # ① 단계: 급수 / 세탁 / 배수


@dataclass
class Event:                # ②+ 결과: 세탁 1회 × 소리 1종
    cycle: str
    started_at: datetime    # 세탁 시작 시각
    sound: str
    stages: set
    count: int              # 발생 횟수 (중복 집계)
    occurrences: list = field(default_factory=list)   # [(시작초, 끝초)]


def count_occurrences(dets, gap_s=GAP_S):
    """②+ 한 세탁의 탐지 창들 → 소리별 발생 목록. 정상·미확인·보류는 제외."""
    out = {}
    for d in sorted(dets, key=lambda d: d.t_start):
        if d.sound in ("normal", "unknown", "hold"):
            continue
        occ = out.setdefault(d.sound, [])
        if occ and d.t_start - occ[-1]["end"] <= gap_s:
            occ[-1]["end"] = max(occ[-1]["end"], d.t_end); occ[-1]["stages"].add(d.stage)
        else:
            occ.append({"start": d.t_start, "end": d.t_end, "stages": {d.stage}})
    return out


def cycle_events(cycle, started_at, dets, gap_s=GAP_S):
    """②+ 세탁 1회의 사건들 (소리 1종당 1건, 발생 횟수 포함)."""
    evs = []
    for sound, occ in count_occurrences(dets, gap_s).items():
        evs.append(Event(cycle, started_at, sound, set().union(*[o["stages"] for o in occ]), len(occ),
                         [(o["start"], o["end"]) for o in occ]))
    return evs


class RepeatCounter:
    """⑤ 반복 집계: 고장형 사건을 세탁 단위로 세어 기간 T 안 N회 이상이면 고장 의심.
    알림 억제: 고장 의심을 한 번 보낸 소리는 '조치 후 초기화(reset)' 전까지 다시 보내지 않는다."""

    def __init__(self, n=N_REPEAT, t_days=T_DAYS):
        self.n, self.t = n, timedelta(days=t_days)
        self.history = {}        # sound -> [(started_at, cycle, count)]
        self.alerted = set()

    def add(self, ev):
        if SOUND_TYPE.get(ev.sound) != "고장형":
            return None
        h = self.history.setdefault(ev.sound, [])
        if any(c == ev.cycle for _, c, _ in h):          # 같은 세탁 재입력·재전송은 다시 세지 않음
            return None
        h.append((ev.started_at, ev.cycle, ev.count))
        recent = [x for x in h if ev.started_at - x[0] <= self.t]
        if len(recent) >= self.n and ev.sound not in self.alerted:
            self.alerted.add(ev.sound)
            return {"sound": ev.sound, "at": ev.started_at, "cycle": ev.cycle,
                    "evidence": [(c, cnt) for _, c, cnt in recent]}
        return None

    def reset(self, sound):     # 조치 후 초기화 (팀 FR-046)
        self.history.pop(sound, None); self.alerted.discard(sound)


if __name__ == "__main__":
    # 동작 시험 (가짜 탐지 결과) — 규칙대로 세는지만 확인한다.
    SOUND_TYPE.update({"clank": "고장형", "coin": "조치형"})
    dets = [Detection(100, 103, "clank", "배수"), Detection(103, 106, "clank", "배수"),   # 이어진 창 → 1회
            Detection(130, 133, "clank", "배수"),                                         # 떨어짐 → 2회째
            Detection(200, 203, "normal", "배수"), Detection(300, 303, "unknown", "배수"),
            Detection(400, 403, "coin", "세탁")]
    evs = cycle_events("c1", datetime(2023, 9, 1), dets)
    got = {e.sound: e.count for e in evs}
    assert got == {"clank": 2, "coin": 1}, got
    rc = RepeatCounter(n=3, t_days=14)
    t0 = datetime(2023, 9, 1); alerts = []
    for k, day in enumerate([0, 3, 3, 6, 30]):
        e = Event(f"c{k}", t0 + timedelta(days=day), "clank", {"배수"}, 2)
        alerts.append(rc.add(e))
    assert alerts[0] is None and alerts[1] is None and alerts[2] is not None, alerts   # 3번째 세탁에서 N=3 도달
    assert alerts[3] is None and alerts[4] is None                                     # 이미 알림 → 억제
    assert rc.add(Event("c3", t0 + timedelta(days=6), "clank", {"배수"}, 2)) is None   # 같은 세탁 재입력
    assert rc.add(Event("x", t0, "coin", {"세탁"}, 5)) is None                         # 조치형은 ⑤ 제외
    print("events.py 동작 시험 통과")
