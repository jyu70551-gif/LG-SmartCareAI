"""Scenario 1: known sound -> notify user with cause + check -> user answer / verification test -> recurrence -> inspection.
Runs on the CRNN's real detections for test clips. A 'cycle' = a sequence of 10 s clips (virtual washing cycle).
"""
import json, numpy as np, pandas as pd, random
import sys
W = '/home/claude/sedm2'; D = '/home/claude/sed_ds3'
USE_CAL = '--raw' not in sys.argv
SPIN_ONLY_SQUEAL = '--spin-squeal' in sys.argv

KB = {   # type -> what to tell the user, what to ask / test, what to suspect if it keeps happening
 'coin_hits': dict(name='"타다닥, 달그락" (동전·단추·지퍼)', min_clips=1,
     notify='탈수 중 금속이 부딪히는 소리가 들려요. 주머니 속 동전·열쇠, 지퍼·단추를 확인하고 세탁통 안의 이물을 꺼내 주세요.',
     ask='세탁통이나 옷에서 동전·단추 같은 이물을 찾으셨나요?',
     escalate='이물을 찾지 못했는데 같은 소리가 반복돼요. 세탁통과 바깥통 사이에 낀 이물, 배수 펌프 이물, 동력 연결부 마모 가능성이 있어 서비스 점검을 권장해요.'),
 'unbalance_knock': dict(name='"텅텅, 쿵" (세탁물 쏠림)', min_clips=1,
     notify='탈수 초반 세탁통이 본체에 부딪히는 소리가 들려요. 일시정지 후 세탁물을 고르게 펴 주세요. 이불은 이불 코스를 써 주세요.',
     ask='세탁물을 고르게 폈는데도 소리가 나면, 빈 통으로 탈수 코스를 한 번 돌려 확인해 주세요.',
     escalate='세탁물을 정리하거나 빈 통으로 돌려도 쿵쾅 소리가 반복돼요. 서스펜션(밸런스 스프링·댐퍼) 이상 가능성이 있어 서비스 점검을 권장해요.'),
 'rattle_buzz': dict(name='"덜덜덜" (호스·전원선·장애물 접촉)', min_clips=1,
     notify='탈수 중 본체에 무언가 닿아 떨리는 소리가 들려요. 급수·배수 호스와 전원선, 주변 물건이 본체에 닿지 않게 정리하고 수평을 확인해 주세요.',
     ask='호스·전원선·주변 물건을 정리하셨나요?',
     escalate='주변을 정리했는데도 떨림 소리가 반복돼요. 본체 체결부 풀림 등 내부 이상 가능성이 있어 점검을 권장해요.'),
 'snag_squeal': dict(name='"끽끽, 쓱쓱" (이물 걸림)', min_clips=1,
     notify='통이 돌 때 긁히는 소리가 들려요. 세탁조 구멍이나 빨래판에 와이어·머리핀이 걸려 있는지 확인해 주세요.',
     ask='걸려 있던 이물을 찾아 제거하셨나요?',
     escalate='이물을 제거했는데도 긁히는 소리가 반복돼요. 클러치·모터 이상 가능성이 있어 서비스 점검을 권장해요.'),
 'inlet_hiss': dict(name='급수 "쏴~" 과도', min_clips=2,
     notify='급수 중 물소리가 평소보다 커요. 수도 수압을 조금 낮추고, 급수호스 꺾임과 급수 필터 막힘을 확인해 주세요.',
     ask='수압 조절이나 필터 청소를 하셨나요?',
     escalate='조치 후에도 급수 소리가 계속 커요. 급수 밸브 이상 가능성이 있어 점검을 권장해요.'),
 'bearing_wear': dict(name='베어링 마모 의심음', min_clips=3, no_user_fix=True,
     notify='고속 탈수 중 평소에 없던 고음과 거친 회전음이 들려요. 사용자가 조치할 수 있는 원인이 아니어서, 다음 세탁에서도 반복되는지 지켜볼게요.',
     ask=None,
     escalate='베어링 마모로 의심되는 소리가 여러 번의 세탁에서 반복돼요. 진행되면 소음·진동이 커질 수 있어 서비스 점검을 권장해요.'),
}
NORMAL = {'door_lock', 'door_unlock', 'gear_click'}   # normal operating sounds: logged, never notified


class Diagnoser:
    """per-type state: idle -> notified -> (user answer) -> watching -> resolved | escalated"""
    def __init__(s): s.state = {t: 'idle' for t in KB}; s.answer = {}; s.log = []; s.seen_cycles = {t: 0 for t in KB}

    def end_cycle(s, cycle_no, detections):
        """detections: list of sets (types detected per clip) for one cycle"""
        cnt = {t: sum(t in d for d in detections) for t in KB}
        norm = {t: sum(t in d for d in detections) for t in NORMAL}
        msgs = []
        for t, k in cnt.items():
            hit = k >= KB[t]['min_clips']; st = s.state[t]
            if hit: s.seen_cycles[t] += 1
            if st == 'idle' and hit:
                s.state[t] = 'notified'; msgs.append(('알림', t, KB[t]['notify'] + (' ' + KB[t]['ask'] if KB[t]['ask'] else '')))
            elif st in ('notified', 'watching') and hit:
                if KB[t].get('no_user_fix') and s.seen_cycles[t] < 2:
                    continue
                if KB[t].get('no_user_fix') or s.answer.get(t) in ('조치함', '못 찾음'):
                    s.state[t] = 'escalated'; msgs.append(('점검 권장', t, KB[t]['escalate']))
            elif st in ('notified', 'watching') and not hit:
                s.state[t] = 'resolved'; msgs.append(('해결', t, f"이번 세탁에서는 {KB[t]['name']} 소리가 들리지 않았어요. 해결된 것으로 볼게요."))
        s.log.append(dict(cycle=cycle_no, counts={t: c for t, c in cnt.items() if c}, normal_sounds={t: c for t, c in norm.items() if c}, messages=msgs))
        return msgs

    def user_says(s, t, answer):
        s.answer[t] = answer
        if s.state[t] == 'notified': s.state[t] = 'watching'


def load():
    det = json.load(open(f'{W}/test_detections.json'))
    CL = pd.read_csv(f'{D}/meta/clips_test.csv'); CL['cid'] = CL.filename.str.replace('.flac', '', regex=False)
    CL['true'] = CL.types.fillna('').apply(lambda s: frozenset(t for t in s.split(',') if t))
    CAL = json.load(open(f'{W}/calibration.json')) if USE_CAL else {}
    for t, c in CAL.items(): KB[t]['min_clips'] = max(KB[t]['min_clips'], c['min_clips'])
    keep = lambda e: e['event_label'] not in CAL or e.get('score', 1) >= CAL[e['event_label']]['score_thr']
    stage = dict(zip(CL.cid, CL.stage))
    stage_ok = lambda e, c: not (SPIN_ONLY_SQUEAL and e['event_label'] == 'snag_squeal' and stage[c] != '탈수')
    pred = {c: set(e['event_label'] for e in v if keep(e) and stage_ok(e, c)) for c, v in det.items()}
    return CL, pred


def pool(CL, typeset):
    return CL[CL.true == frozenset(typeset)].cid.tolist()


def make_cycle(CL, rng, n=40, inject=()):
    """n background clips (no added sound, or normal operating sounds only) + injected clips"""
    bg = pool(CL, []) + pool(CL, ['door_lock']) + pool(CL, ['door_unlock']) + pool(CL, ['gear_click'])
    clips = [rng.choice(bg) for _ in range(n)]
    for t, k in inject: clips += rng.sample(pool(CL, [t]), k)
    rng.shuffle(clips); return clips


def run_story(CL, pred, title, cycles, answers, seed=0):
    rng = random.Random(seed); dg = Diagnoser(); out = [f'### {title}']
    for i, inj in enumerate(cycles, 1):
        clips = make_cycle(CL, rng, inject=inj)
        msgs = dg.end_cycle(i, [pred[c] for c in clips])
        truth = ', '.join(f'{t}×{k}' for t, k in inj) or '이상음 없음'
        out.append(f'- **{i}회차 세탁** (실제로 넣은 소리: {truth}; 모델이 들은 것: {dg.log[-1]["counts"] or "없음"}, 정상 동작음: {dg.log[-1]["normal_sounds"] or "없음"})')
        out += [f'  - [{k}] {m}' for k, t, m in msgs] or ['  - (알림 없음)']
        for t, a in answers.get(i, {}).items():
            out.append(f'  - 사용자: "{a}"'); dg.user_says(t, a)
    return '\n'.join(out)


def monte_carlo(CL, pred, trials=300, seed=1):
    """end-to-end scenario metrics over random virtual cycles."""
    rng = random.Random(seed); R = []
    for t in KB:
        k_need = KB[t]['min_clips']
        for _ in range(trials):
            # A) sound present in cycle 1 -> correct notification?
            d1 = Diagnoser(); m1 = d1.end_cycle(1, [pred[c] for c in make_cycle(CL, rng, inject=[(t, max(k_need, 2))])])
            notified = any(x[1] == t and x[0] == '알림' for x in m1)
            wrong = [x[1] for x in m1 if x[0] == '알림' and x[1] != t]
            # B) user says fixed/not found, sound persists in cycle 2 -> escalate? (bearing: no answer needed)
            if notified:
                d1.user_says(t, '못 찾음'); m2 = d1.end_cycle(2, [pred[c] for c in make_cycle(CL, rng, inject=[(t, max(k_need, 2))])])
                if KB[t].get('no_user_fix') and not any(x[0] == '점검 권장' for x in m2):
                    m2 = d1.end_cycle(3, [pred[c] for c in make_cycle(CL, rng, inject=[(t, max(k_need, 2))])])
                esc = any(x[1] == t and x[0] == '점검 권장' for x in m2)
            else:
                esc = None
            # C) user fixed it, cycle 2 clean -> resolved (no false escalation)?
            if notified:
                d2 = Diagnoser(); d2.end_cycle(1, [pred[c] for c in make_cycle(CL, rng, inject=[(t, max(k_need, 2))])]); d2.user_says(t, '조치함')
                m3 = d2.end_cycle(2, [pred[c] for c in make_cycle(CL, rng)])
                false_esc = any(x[1] == t and x[0] == '점검 권장' for x in m3)
            else:
                false_esc = None
            R.append(dict(type=t, notified=notified, wrong_type_notified=bool(wrong), escalated_when_persistent=esc, false_escalation_after_fix=false_esc))
    df = pd.DataFrame(R)
    # D) normal cycles (no abnormal sound, only normal operating sounds) -> any notification = false alarm
    fa = 0
    for _ in range(trials):
        m = Diagnoser().end_cycle(1, [pred[c] for c in make_cycle(CL, rng)]); fa += bool(m)
    S = df.groupby('type').agg(notify_rate=('notified', 'mean'), wrong_type_rate=('wrong_type_notified', 'mean'),
                               escalate_rate=('escalated_when_persistent', lambda x: x.dropna().astype(float).mean()),
                               false_escalation_rate=('false_escalation_after_fix', lambda x: x.dropna().astype(float).mean())).round(3)
    return S, fa / trials


if __name__ == '__main__':
    CL, pred = load()
    stories = [
        run_story(CL, pred, '이야기 A: 동전 소리 → 사용자가 동전을 찾아 제거 → 해결', [[('coin_hits', 2)], []], {1: {'coin_hits': '조치함'}}, seed=3),
        run_story(CL, pred, '이야기 B: 동전 소리 → 사용자는 "없어요" → 다음 세탁에도 반복 → 점검 권장', [[('coin_hits', 2)], [('coin_hits', 2)]], {1: {'coin_hits': '못 찾음'}}, seed=4),
        run_story(CL, pred, '이야기 C: 쏠림 소리 → 세탁물 정리·빈 통 테스트 → 계속 → 서스펜션 점검 권장', [[('unbalance_knock', 2)], [('unbalance_knock', 2)]], {1: {'unbalance_knock': '조치함'}}, seed=5),
        run_story(CL, pred, '이야기 D: 정상 동작음(도어·기어)만 있는 세탁 → 알림 없음', [[('door_lock', 1), ('gear_click', 2), ('door_unlock', 1)]], {}, seed=6),
        run_story(CL, pred, '이야기 E: 베어링 마모 의심음 3회 연속 → 지켜보다가 점검 권장', [[('bearing_wear', 4)], [('bearing_wear', 4)], [('bearing_wear', 4)]], {}, seed=7),
    ]
    S, fa = monte_carlo(CL, pred)
    tag = ('' if USE_CAL else '_raw') + ('_spinsqueal' if SPIN_ONLY_SQUEAL else '')
    open(f'{W}/scenario1_stories{tag}.md', 'w').write('\n\n'.join(stories))
    S.to_csv(f'{W}/scenario1_metrics{tag}.csv'); json.dump(dict(false_alarm_rate_normal_cycle=fa), open(f'{W}/scenario1_fa{tag}.json', 'w'))
    print('\n\n'.join(stories)); print(S); print('normal cycle false-alarm rate', fa)
