"""사건(세탁 1회 안)과 ⑤ 반복 집계(여러 세탁).

- runs(): 범위 밖 창이 같은 단계에서 이어진 구간들 (사이 GAP_WINDOWS개 끊김 허용)
- sustained_events(): M_EVENT개(15초) 이상 이어진 구간 = '길게 지속되는 이상음' 사건
- RepeatCounter: 최근 세탁 REPEAT_LAST(5)회 중 같은 종류 사건 세탁이 CAUTION_N(2)회면 '주의', N_REPEAT(3)회면 '고장 의심'
  (주의는 사건이 끊겨 0회가 될 때까지 한 번만, 고장 의심은 reset 전까지 한 번만)
"""
import numpy as np
from . import config as cfg
from .config import GAP_WINDOWS, WIN_S, N_REPEAT, REPEAT_LAST, CAUTION_N, STAGES


def runs(out, start, stage, gap=GAP_WINDOWS):
    res, cur = [], None
    for i in np.argsort(start):
        if not out[i]:
            continue
        if cur and stage[i] == cur["stage"] and start[i] - cur["last"] <= WIN_S * (gap + 1):
            cur["last"] = start[i]; cur["n"] += 1
        else:
            if cur:
                res.append(cur)
            cur = dict(first=int(start[i]), last=int(start[i]), n=1, stage=int(stage[i]))
    if cur:
        res.append(cur)
    return res


def sustained_events(score, start, stage, m=None):
    """[(시작초, 끝초, 단계 이름)]. m 생략 = config.M_EVENT (실행 중 바꿔 시험할 수 있게 호출 때 읽음)."""
    m = cfg.M_EVENT if m is None else m
    return [(r["first"], r["last"] + WIN_S, STAGES[r["stage"]]) for r in runs(score > 1, start, stage) if r["n"] >= m]


class RepeatCounter:
    def __init__(self, n=N_REPEAT, last=REPEAT_LAST, caution_n=CAUTION_N):
        self.n, self.last, self.caution_n = n, last, caution_n
        self.hist, self.alerted, self.cautioned = {}, set(), set()

    def recent(self, kind):
        return [w for w, x in self.hist.get(kind, [])[-self.last:] if x]

    def add(self, kind, when, wash_id, hit=True):
        """세탁 1회마다 kind 사건 여부(hit)를 넣는다(사건 없는 세탁도 넣어야 '최근 5회'가 맞다).
        최근 last회 중 사건 세탁이 n회 이상이 되는 순간 '고장 의심' → 근거 세탁 목록을 돌려준다."""
        h = self.hist.setdefault(kind, [])
        if any(w == wash_id for w, _ in h):
            return None
        h.append((wash_id, bool(hit)))
        recent = self.recent(kind)
        if not recent:
            self.cautioned.discard(kind)
        if hit and len(recent) >= self.n and kind not in self.alerted:
            self.alerted.add(kind)
            return recent
        return None

    def caution(self, kind):
        """방금 넣은 세탁까지 최근 last회 중 사건 세탁이 caution_n회 이상이고 아직 주의·고장 의심을 안 보냈으면 True."""
        h = self.hist.get(kind, [])
        if not h or not h[-1][1] or kind in self.alerted or kind in self.cautioned:
            return False
        if len(self.recent(kind)) >= self.caution_n:
            self.cautioned.add(kind)
            return True
        return False

    def reset(self, kind):      # 점검·조치 후 초기화
        self.hist.pop(kind, None); self.alerted.discard(kind); self.cautioned.discard(kind)
