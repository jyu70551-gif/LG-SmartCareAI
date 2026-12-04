"""Deterministic episode counts and evidence selection, with explicit unknowns."""
import hashlib
import json
from datetime import timedelta

NAMES = {'coin_hits': '금속 충돌음', 'unbalance_knock': '쏠림 충격음', 'rattle_buzz': '덜덜 떨림음',
         'snag_squeal': '끽끽 마찰음', 'inlet_hiss': '급수 물소리', 'bearing_wear': '평소와 다른 회전음'}
STAGES = {'unknown': '미확인', 'soak': '불림', 'inlet': '급수', 'wash': '세탁', 'spin': '탈수', 'ended': '종료'}
EPISODE_GAP = .12

def build_facts(session_id, events, windows, clips, checks, anomaly_summary=None):
    window_map = {w['id']: w for w in windows}
    clip_map = {c['id']: c for c in clips}
    labels = {}
    for e in events:
        if e['is_normal']: continue
        w = window_map[e['window_id']]
        labels.setdefault(e['label'], []).append((w['start_s']+e['onset_s'], w['start_s']+e['offset_s'], e, w))
    groups = []
    for label, entries in sorted(labels.items()):
        entries.sort(key=lambda x: x[0])
        episodes = []
        for start, end, e, w in entries:
            if episodes and start <= episodes[-1][1] + EPISODE_GAP:
                episodes[-1][1] = max(end, episodes[-1][1])
            else: episodes.append([round(start, 4), round(end, 4)])
        # First, last and strongest evidence; never more than three clips per type.
        chosen = [entries[0], entries[-1], max(entries, key=lambda x: x[2]['score'])]
        representatives = []
        for _, _, event, w in chosen:
            clip = clip_map.get(event['clip_id'])
            if clip and clip['id'] not in [c['clip_id'] for c in representatives]:
                representatives.append({'clip_id': clip['id'],
                    'start_audio_s': w['start_s']+clip['start_s'], 'end_audio_s': w['start_s']+clip['end_s']})
        stages = sorted(set((w['stage_estimate'], w['stage_source'], w['stage_model_version'], w['stage_confidence'])
                            for _, _, _, w in entries), key=lambda x: str(x))
        conditions = sorted(set(json.dumps(w['conditions'], sort_keys=True, ensure_ascii=False)
                                for _, _, _, w in entries if w['conditions']))
        groups.append({'label': label, 'sound': NAMES.get(label, label), 'detected_segments': len(entries),
            'repeat_count': len(episodes), 'first_audio_s': entries[0][0], 'last_audio_s': max(x[1] for x in entries),
            'stages': [{'stage': stage, 'source': source, 'model_version': model, 'confidence': confidence}
                       for stage, source, model, confidence in stages],
            'first_occurred_at': (entries[0][3]['capture_started_at'] + timedelta(seconds=entries[0][2]['onset_s'])).isoformat()
                                if entries[0][3]['capture_started_at'] else None,
            'first_detected_at': entries[0][2]['created_at'].isoformat(),
            'conditions': [json.loads(c) for c in conditions[:10]], 'distinct_condition_count': len(conditions),
            'representative_clips': representatives})
    latest_checks = sorted(checks, key=lambda c: str(c['created_at']), reverse=True)[:10]
    return {'session_id': session_id, 'version': 'support-v1', 'repeat_scope': 'within_session',
        'episode_merge_gap_s': EPISODE_GAP, 'groups': groups, 'customer_check_count': len(checks),
        'customer_checks': [{k: c[k] for k in ['id', 'event_id', 'observation', 'action_taken', 'result']} for c in latest_checks],
        'omitted_customer_checks': max(0, len(checks)-10), 'anomaly': anomaly_facts(anomaly_summary)}

def anomaly_facts(summary):
    """정상 범위 이탈 판정(becken k-NN) 세탁 요약 중 상담에 필요한 것만. 세탁이 끝나기 전에는 None."""
    if not summary: return None
    counts = summary.get('stage_counts') or {}
    return {'level': summary.get('level'), 'alarm_count': len(summary.get('alarms') or []),
            'first_alarm_audio_s': (summary.get('alarms') or [{}])[0].get('start_sec'),
            'counted_windows': counts.get('이상 카운트', 0), 'noise_held_windows': counts.get('생활 소음 보류', 0),
            'size_only_windows': counts.get('크기만 변함', 0), 'judged_windows': summary.get('windows', 0) - counts.get('무음', 0),
            'repeat_scope': 'last_3_washes', 'recorded_in_history': summary.get('recorded_in_history')}

def facts_hash(facts):
    return hashlib.sha256(json.dumps(facts, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()

def rule_summary(facts):
    anomaly = facts.get('anomaly')
    if not facts['groups'] and not (anomaly and anomaly['counted_windows']):
        return '상담 대상 소음이 아직 기록되지 않았습니다.'
    lines = []
    for group in facts['groups']:
        stages = ', '.join(STAGES.get(s['stage'], s['stage']) for s in group['stages'])
        lines.append(f"{group['sound']}: 한 세탁 내 {group['repeat_count']}회, "
                     f"음성 {group['first_audio_s']:.2f}–{group['last_audio_s']:.2f}초. 동작 단계: {stages}.")
    if anomaly:
        lines.append(f"정상 범위 이탈 판정: {anomaly['level']} (판정 {anomaly['judged_windows']}조각 중 이상 카운트 "
                     f"{anomaly['counted_windows']}조각, 생활 소음 보류 {anomaly['noise_held_windows']}조각, 경보 {anomaly['alarm_count']}번).")
    lines.append(f"고객 확인 {facts['customer_check_count']}건. 기록되지 않은 발생 조건과 원인은 미확인입니다.")
    return '\n'.join(lines)
