"""②-c 자기 기준선: 누적 기준 + 기준 재수집 안전장치 (코스 정보 없이 동작).

세탁을 시간순으로 넣으면 세탁마다 역할과 결과를 돌려준다.
  base      : 처음 BASE_WASHES회 — 기준 수집, 판정 안 함
  judge     : 판정. 사건(15초 이상 지속 이상음) 여부와 단계
  recollect : 안전장치 발동 후 BASE_WASHES회 — 기준 재수집, 판정 안 함
누적 기준 = 처음 기준 세탁 + 사건 없이 끝난 최근 BASE_WASHES회 (REFIT_EVERY회마다 다시 맞춤).
  사건이 난 세탁은 기준에 넣지 않는다 → 고장음이 기준에 흡수되지 않게.
안전장치 = 최근 판정 RECOLLECT_LAST회 중 사건 비율 > RECOLLECT_RATE → 기준이 이 기기와 맞지 않는다고 보고
  '고장 의심' 대신 '기준 재수집'을 안내하고 다음 BASE_WASHES회로 기준을 새로 만든다.
"""
import numpy as np
from . import config as cfg
from .config import BASE_WASHES, REFIT_EVERY, RECOLLECT_LAST, RECOLLECT_RATE, REPEAT_LAST
from .normal_range import NormalRange
from .level import LevelRange, stage_levels
from .events import sustained_events, runs


class CumulativeBaseline:
    def __init__(self, safety=True, base_washes=None, recent_washes=None, refit_every=None, lag=None, max_run=None, freeze=None, course_aware=None,
                 course_min=None, course_learn=None):
        self.safety = safety
        self.K = base_washes or cfg.BASE_WASHES                    # 처음 기준 수집 세탁 수
        self.R = recent_washes or cfg.RECENT_WASHES                # 누적 기준에 더하는 사건 없던 최근 세탁 수
        self.E = refit_every or cfg.REFIT_EVERY                    # 기준을 다시 맞추는 간격(판정 세탁 수)
        self.lag = cfg.CLEAN_LAG if lag is None else lag           # 사건 없던 세탁을 몇 회 지난 뒤에 기준에 넣나
        self.max_run = cfg.CLEAN_MAX_RUN if max_run is None else max_run   # 이 창 수 이상 이어진 범위 밖이 있으면 '깨끗함' 아님
        self.freeze = cfg.CLEAN_FREEZE if freeze is None else freeze   # 최근 5회 중 사건이 있으면(의심 기간) 기준에 넣지 않음
        self.nj = 0                                                # 판정 세탁 수
        self.store = {}                 # 세탁 id → (F, 단계, 단계 음량 dict 또는 None)  (기준 후보만 보관)
        self.anchor, self.clean, self.recollect = [], [], []
        self.model, self.lmodel, self.since, self.recent = None, None, 0, []
        self.adapting = 0
        self.course_aware = cfg.COURSE_AWARE if course_aware is None else course_aware
        self.cpool, self.cmodels, self.cseen = {}, {}, {}          # 코스 → 기준 세탁 id 목록 / 코스 기준 모델 / 본 횟수
        self.cmin = cfg.COURSE_MIN if course_min is None else course_min
        self.clearn = cfg.COURSE_LEARN if course_learn is None else course_learn

    def _fit(self, ids):
        F = np.concatenate([self.store[i][0] for i in ids]); st = np.concatenate([self.store[i][1] for i in ids])
        cyc = np.concatenate([np.full(len(self.store[i][0]), j) for j, i in enumerate(ids)])
        lv = [i for i in ids if self.store[i][2] is not None]
        self.lmodel = LevelRange([self.store[i][2] for i in lv]) if cfg.LEVEL_ON and lv else None
        return NormalRange(F, st, cyc)

    def _course_add(self, course, wid):
        """코스 기준에 세탁을 넣고 그 코스 모델을 다시 맞춘다."""
        if not (self.course_aware and course):
            return
        pool = self.cpool.setdefault(course, [])
        pool.append(wid); del pool[:-cfg.COURSE_KEEP]
        if self.cmin > 0 and len(pool) >= self.cmin:
            F = np.concatenate([self.store[i][0] for i in pool]); st = np.concatenate([self.store[i][1] for i in pool])
            cyc = np.concatenate([np.full(len(self.store[i][0]), j) for j, i in enumerate(pool)])
            self.cmodels[course] = NormalRange(F, st, cyc)

    def model_for(self, course=None):
        """이 코스를 판정할 모델: 코스 기준이 있으면 그것, 없으면 전체 기준."""
        if self.course_aware and course in self.cmodels:
            return self.cmodels[course]
        return self.model

    def step(self, wid, F, start, stage, level=None, course=None):
        """세탁 1회 (F [n,80], 시작초 [n], 단계 번호 [n], level = 3초 창 음량 dB [n] 또는 None)
        → dict(role, events, level_events, score). level_events = '평소보다 큰 소리'(config.LEVEL_ON일 때만)."""
        rel = stage_levels(level, stage) if (cfg.LEVEL_ON and level is not None) else None
        item = (F, stage, rel)
        if len(self.anchor) < self.K:
            self.store[wid] = item; self.anchor.append(wid); self._course_add(course, wid)
            if course: self.cseen[course] = self.cseen.get(course, 0) + 1
            if len(self.anchor) == self.K:
                self.model = self._fit(self.anchor)
            return dict(role="base", events=[], level_events=[])
        if getattr(self, "adapting", 0) > 0:                    # 사용자가 알린 변경 뒤: 판정은 보여주되 기준에 넣어 새 상태를 배움
            sc = self.model.score(F, stage)
            self.store[wid] = item; self.anchor.append(wid); self.adapting -= 1
            self.model = self._fit(self.anchor + self._recent_clean())
            return dict(role="adapt", events=[], level_events=[], score=sc, adapt_left=self.adapting)
        if self.recollect:
            self.store[wid] = item; self.recollect.append(wid)
            if len(self.recollect) > self.K:
                self.anchor, self.clean = self.recollect[1:], []
                self.recollect, self.recent, self.since = [], [], 0
                self.model = self._fit(self.anchor)
            return dict(role="recollect", events=[], level_events=[])
        learning = False
        if self.course_aware and course:
            self.cseen[course] = self.cseen.get(course, 0) + 1
            learning = self.cseen[course] <= self.clearn          # 처음 쓰는 코스: 판정·기준 갱신은 평소대로, 알림만 내지 않음
        sc = self.model_for(course).score(F, stage)
        ev = sustained_events(sc, start, stage)
        lev = self.lmodel.events(rel) if (rel is not None and self.lmodel) else []
        self.recent.append(bool(ev or lev))
        near = bool(self.max_run) and any(r["n"] >= self.max_run for r in runs(sc > 1, start, stage))
        if self.freeze and any(self.recent[-REPEAT_LAST:]):
            near = True                                            # 의심 기간: 이 세탁은 기준에 넣지 않음
        self.nj += 1
        if not (ev or lev or near):
            self.store[wid] = item; self.clean.append((wid, self.nj)); self._course_add(course, wid)
        self.since += 1
        if self.since >= self.E:
            self.model = self._fit(self.anchor + self._recent_clean()); self.since = 0
        res = dict(role="judge", events=ev, level_events=lev, score=sc)
        if learning:                                               # 새 코스 = 고장 아님: 사건은 정보로만 남기고 반복 집계·재수집에는 넣지 않음
            self.recent[-1] = False
            res = dict(role="course_learn", events=[], level_events=[], score=sc, info_events=ev + lev,
                       course_left=self.clearn - self.cseen[course])
        if self.safety and len(self.recent) >= RECOLLECT_LAST and np.mean(self.recent[-RECOLLECT_LAST:]) > RECOLLECT_RATE:
            self.recollect = [wid]; res["recollect_started"] = True
        keep = set(self.anchor + [w for w, _ in self.clean[-(self.R + self.lag + 1):]] + self.recollect
                   + [w for pool in self.cpool.values() for w in pool])
        self.store = {k: v for k, v in self.store.items() if k in keep}
        return res

    def adapt(self, n=None):
        """사용자가 알린 변경(세제·설치 위치·코스 등) 뒤 n회 세탁을 새 '평소'로 배운다. 그동안 사건·알림은 내지 않는다."""
        self.adapting = cfg.ADAPT_WASHES if n is None else n
        self.recent = []

    def __setstate__(self, d):
        """예전에 저장한 상태(pickle)도 읽도록 새 항목을 채운다."""
        d.setdefault("adapting", 0); d.setdefault("course_aware", False); d.setdefault("cpool", {}); d.setdefault("cmodels", {}); d.setdefault("cseen", {}); d.setdefault("cmin", cfg.COURSE_MIN); d.setdefault("clearn", cfg.COURSE_LEARN); d.setdefault("lag", cfg.CLEAN_LAG); d.setdefault("max_run", cfg.CLEAN_MAX_RUN); d.setdefault("freeze", cfg.CLEAN_FREEZE)
        d.setdefault("R", d.get("K", cfg.BASE_WASHES)); d.setdefault("E", cfg.REFIT_EVERY)
        clean = d.get("clean", [])
        if clean and not isinstance(clean[0], tuple):
            d["clean"] = [(w, i + 1) for i, w in enumerate(clean)]
        d.setdefault("nj", len(d["clean"]))
        self.__dict__.update(d)

    def _recent_clean(self):
        """기준에 넣을 사건 없던 세탁: lag회 이상 지난 것 중 최근 R회."""
        return [w for w, i in self.clean if i <= self.nj - self.lag][-self.R:]

    def model_now(self):
        return self.model
