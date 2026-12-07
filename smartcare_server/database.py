"""Short SQLAlchemy transactions; no database transaction spans an external API call."""
import hashlib
import asyncio
from datetime import timedelta
from pathlib import Path

from sqlalchemy import func, inspect, select, text, update
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.dialects.postgresql import insert

from models import AppUser, Device, AnomalyWindow, AudioClip, AudioWindow, ConsultationNote, CustomerCheck, Notification, PushAttempt, SoundEvent, SupportSummary, WashSession, now, uid
from audio_evidence import save_clips, remove_clips
from support_summary import build_facts, facts_hash, rule_summary

def row(obj):
    return {c.key: getattr(obj, c.key) for c in inspect(obj).mapper.column_attrs}

class Database:
    def __init__(self, url):
        self.engine = create_async_engine(url, pool_pre_ping=True, connect_args={'connect_timeout': 5})
        self.sessions = async_sessionmaker(self.engine, expire_on_commit=False)

    async def check(self):
        async with self.sessions() as s:
            await s.execute(text('SELECT 1'))
            await s.execute(select(WashSession.id).limit(0))
            await s.execute(select(AudioWindow.stage_estimate).limit(0))
            await s.execute(select(AudioClip.id).limit(0))
            await s.execute(select(AnomalyWindow.id).limit(0))
            await s.execute(select(Notification.kind).limit(0))
            await s.execute(select(Device.id).limit(0))
            await s.execute(select(WashSession.device_id).limit(0))

    async def close(self): await self.engine.dispose()

    async def create_user(self, name):
        async with self.sessions.begin() as s:
            user = AppUser(name=name)
            s.add(user); await s.flush()
            return row(user)

    async def create_device(self, user_id, name):
        async with self.sessions.begin() as s:
            if await s.get(AppUser, user_id) is None: raise ValueError('User not found')
            device = Device(user_id=user_id, name=name)
            s.add(device); await s.flush()
            return row(device)

    async def start_session(self, session_id, user_id=None, device_id=None):
        async with self.sessions.begin() as s:
            if user_id and await s.get(AppUser, user_id) is None: raise ValueError('User not found')
            if device_id:
                device = await s.get(Device, device_id)
                if device is None: raise ValueError('Device not found')
                if user_id and device.user_id != user_id: raise ValueError('Device does not belong to user')
                user_id = device.user_id
            item = WashSession(id=session_id, user_id=user_id, device_id=device_id)
            s.add(item); await s.flush()
            return {'user_id': user_id, 'device_id': device_id}

    async def end_session(self, session_id, status, elapsed, received, discarded):
        async with self.sessions.begin() as s:
            await s.execute(update(WashSession).where(WashSession.id == session_id).values(
                status=status, ended_at=now(), processed_seconds=elapsed,
                received_bytes=received, discarded_bytes=discarded))

    async def start_window(self, session_id, start_s, pcm, context=None):
        window_id = uid()
        context = context or {}
        captured = context.get('capture_started_at')
        async with self.sessions.begin() as s:
            s.add(AudioWindow(id=window_id, session_id=session_id, start_s=start_s,
                pcm_sha256=hashlib.sha256(pcm).hexdigest(),
                capture_started_at=captured + timedelta(seconds=start_s) if captured else None,
                stage_estimate=context.get('stage_estimate', 'unknown'), stage_source=context.get('stage_source', 'unknown'),
                stage_confidence=context.get('stage_confidence'), stage_model_version=context.get('stage_model_version'),
                conditions=context.get('conditions', {})))
        return window_id

    async def fail_window(self, window_id):
        async with self.sessions.begin() as s:
            await s.execute(update(AudioWindow).where(AudioWindow.id == window_id).values(status='failed'))

    async def save_events(self, window_id, events, decisions, pcm=None):
        if len(events) != len(decisions): raise ValueError('Event/decision counts differ')
        ids = [uid() for _ in events]
        clips = await asyncio.to_thread(save_clips, pcm, events) if pcm is not None else []
        try:
            async with self.sessions.begin() as s:
                window = await s.get(AudioWindow, window_id)
                if window is None: raise ValueError('Audio window not found')
                for clip in clips: s.add(AudioClip(window_id=window_id, **clip))
                await s.flush()
                await s.execute(update(AudioWindow).where(AudioWindow.id == window_id).values(status='processed'))
                await s.execute(update(WashSession).where(WashSession.id == window.session_id).values(
                    processed_seconds=window.start_s + window.duration_s))
                for event_id, event, decision in zip(ids, events, decisions):
                    clip_id = next((c['id'] for c in clips if not event['normal'] and
                        c['start_s'] <= float(event['onset']) and c['end_s'] >= float(event['offset'])), None)
                    s.add(SoundEvent(id=event_id, window_id=window_id, label=event['label'], clip_id=clip_id,
                        onset_s=float(event['onset']), offset_s=float(event['offset']),
                        score=float(event['score']), is_normal=event['normal'], alert_decision=decision))
        except Exception:
            await asyncio.to_thread(remove_clips, clips)
            raise
        return ids

    async def start_notification(self, event_id, notification_id, model, session_id=None, kind='event',
                                 anomaly_window_id=None, related_event_ids=None):
        guide_hash = hashlib.sha256((Path(__file__).parent / 'docs/lg_noise_guidance.json').read_bytes()).hexdigest()
        async with self.sessions.begin() as s:
            if session_id is None and event_id is not None:
                session_id = await s.scalar(select(AudioWindow.session_id).join(SoundEvent).where(SoundEvent.id == event_id))
            s.add(Notification(id=notification_id, event_id=event_id, kind=kind, session_id=session_id,
                               anomaly_window_id=anomaly_window_id, related_event_ids=related_event_ids or [],
                               requested_model=model, guide_sha256=guide_hash))

    async def save_anomaly_window(self, session_id, window_id, result, model_version):
        """정상 범위 이탈 판정 한 조각. window_id 는 같은 시작 시각의 audio_windows 행."""
        anomaly_id = uid()
        async with self.sessions.begin() as s:
            s.add(AnomalyWindow(id=anomaly_id, window_id=window_id, session_id=session_id, start_s=int(result['t_sec']),
                model_version=model_version, stage=result['stage'], ratio=result['ratio'], shape_ratio=result['shape_ratio'],
                noise_prob=result['noise_prob'], level_db=result.get('level_db'), counted=result['counted'],
                alarm=result['alarm'], alarm_start=result['alarm_start'], tone_flag=result['tone_flag']))
        return anomaly_id

    async def save_anomaly_summary(self, session_id, summary):
        async with self.sessions.begin() as s:
            await s.execute(update(WashSession).where(WashSession.id == session_id).values(anomaly_summary=summary))

    async def finalize_anomaly_summary(self, session_id, summary, completed):
        """Serialize completed-wash history per device; never reuse legacy anonymous JSON history."""
        summary = dict(summary)
        summary.update(recorded_in_history=False, history_scope='none', repeat_phases=[], completed=completed)
        async with self.sessions.begin() as s:
            item = await s.get(WashSession, session_id)
            if item is None: raise ValueError('Session not found')
            if item.anomaly_finalized_at is not None: return item.anomaly_summary
            if item.device_id:
                await s.scalar(select(Device).where(Device.id == item.device_id).with_for_update())
            eligible = bool(completed and item.device_id and summary.get('windows', 0) >= summary.get('min_windows', 30))
            if eligible:
                previous = (await s.scalars(select(WashSession).where(
                    WashSession.device_id == item.device_id, WashSession.id != session_id,
                    WashSession.anomaly_summary['recorded_in_history'].as_boolean().is_(True)
                ).order_by(WashSession.anomaly_finalized_at.desc()).limit(2))).all()
                counts = {}
                for phases in [p.anomaly_summary.get('alarm_phases', []) for p in previous] + [summary.get('alarm_phases', [])]:
                    for phase in set(phases): counts[phase] = counts.get(phase, 0) + 1
                repeat = sorted(p for p, count in counts.items() if count >= 2)
                summary.update(recorded_in_history=True, history_scope='device', repeat_phases=repeat)
                if repeat: summary['level'] = '고장 의심 (반복)' + (' · 861Hz 반복' if '861Hz 반복' in summary['level'] else '')
            item.anomaly_summary = summary
            item.anomaly_finalized_at = now()
        return summary

    async def finish_notification(self, notification_id, advice=None):
        values = {'status': 'failed'} if advice is None else {
            **{k: advice.get(k) for k in ['title', 'message', 'source', 'model', 'reason', 'reference_url', 'reference_coverage']},
            'status': 'ready'}
        async with self.sessions.begin() as s:
            await s.execute(update(Notification).where(Notification.id == notification_id).values(**values))

    async def start_push(self, notification_id):
        attempt_id = uid()
        async with self.sessions.begin() as s:
            s.add(PushAttempt(id=attempt_id, notification_id=notification_id))
        return attempt_id

    async def finish_push(self, attempt_id, result):
        async with self.sessions.begin() as s:
            await s.execute(update(PushAttempt).where(PushAttempt.id == attempt_id).values(
                status=result['status'], finished_at=now(), provider_message_id=result.get('provider_message_id')))

    async def list_sessions(self, limit, offset, user_id=None, device_id=None):
        async with self.sessions() as s:
            query = select(WashSession)
            if user_id: query = query.where(WashSession.user_id == user_id)
            if device_id: query = query.where(WashSession.device_id == device_id)
            items = [row(x) for x in (await s.scalars(query.order_by(
                WashSession.created_at.desc(), WashSession.id).limit(limit).offset(offset))).all()]
            ids = [x['id'] for x in items]
            if not ids: return []
            events = dict((await s.execute(select(AudioWindow.session_id, func.count(SoundEvent.id))
                .join(SoundEvent).where(AudioWindow.session_id.in_(ids)).group_by(AudioWindow.session_id))).all())
            event_labels = (await s.execute(select(AudioWindow.session_id, SoundEvent.label)
                .join(SoundEvent).where(AudioWindow.session_id.in_(ids))
                .order_by(SoundEvent.is_normal, SoundEvent.created_at.desc()))).all()
            latest_labels = {}
            for sid, label in event_labels: latest_labels.setdefault(sid, label)
            notifications = (await s.execute(select(Notification.session_id, Notification.source, Notification.reason,
                Notification.title, Notification.message).where(Notification.session_id.in_(ids))
                .order_by(Notification.created_at.desc()))).all()
            pushes = (await s.execute(select(Notification.session_id, PushAttempt.status)
                .select_from(PushAttempt).join(Notification)
                .where(Notification.session_id.in_(ids)).order_by(PushAttempt.created_at.desc()))).all()
            anomaly = dict((await s.execute(select(AnomalyWindow.session_id, func.count(AnomalyWindow.id))
                .where(AnomalyWindow.session_id.in_(ids), AnomalyWindow.counted).group_by(AnomalyWindow.session_id))).all())
            test_sessions = set((await s.scalars(select(ConsultationNote.session_id)
                .where(ConsultationNote.session_id.in_(ids), ConsultationNote.author == 'DB integration test'))).all())
            by_session = {}
            for sid, source, reason, title, message in notifications:
                by_session.setdefault(sid, []).append((source, reason, title, message))
            push_by_session = {}
            for sid, status in pushes:
                counts = push_by_session.setdefault(sid, {})
                counts[status] = counts.get(status, 0) + 1
            for item in items:
                notices = by_session.get(item['id'], [])
                item.update(event_count=events.get(item['id'], 0), notification_count=len(notices),
                    latest_title=notices[0][2] if notices else None,
                    latest_label=latest_labels.get(item['id']),
                    latest_message=notices[0][3] if notices else None,
                    push_counts=push_by_session.get(item['id'], {}),
                    anomaly_counted=anomaly.get(item['id'], 0),
                    anomaly_level=(item.pop('anomaly_summary') or {}).get('level'),
                    is_test=item['id'] in test_sessions or any(n[1] == 'integration_test' for n in notices))
            return items

    async def detail(self, session_id):
        async with self.sessions() as s:
            item = await s.get(WashSession, session_id)
            if item is None: return None
            windows = select(AudioWindow).where(AudioWindow.session_id == session_id)
            events = select(SoundEvent).join(AudioWindow).where(AudioWindow.session_id == session_id)
            notes = select(ConsultationNote).where(ConsultationNote.session_id == session_id)
            notifications = select(Notification).where(Notification.session_id == session_id)
            pushes = select(PushAttempt).join(Notification).where(Notification.session_id == session_id)
            # 정상 범위 이탈: '정상' 이 아닌 조각만 (정상 조각은 단계별 개수로 요약)
            anomalies = select(AnomalyWindow).where(AnomalyWindow.session_id == session_id, AnomalyWindow.stage != '정상')
            result = {'session': row(item), 'limit_per_collection': 100, 'order': 'newest_first'}
            clip_query = select(AudioClip).join(AudioWindow).where(AudioWindow.session_id == session_id)
            checks = select(CustomerCheck).where(CustomerCheck.session_id == session_id)
            summaries = select(SupportSummary).where(SupportSummary.session_id == session_id)
            for name, cls, query in [('windows', AudioWindow, windows), ('events', SoundEvent, events),
                    ('notifications', Notification, notifications), ('push_attempts', PushAttempt, pushes),
                    ('consultation_notes', ConsultationNote, notes), ('audio_clips', AudioClip, clip_query),
                    ('customer_checks', CustomerCheck, checks), ('anomaly_windows', AnomalyWindow, anomalies)]:
                result[name] = [row(x) for x in (await s.scalars(query.order_by(cls.created_at.desc(), cls.id).limit(100))).all()]
            for clip in result['audio_clips']:
                clip.pop('storage_key')
                clip['audio_url'] = '/api/audio-clips/' + clip['id']
            # Occurrence time is available only when capture timing was supplied.
            window_map = {w['id']: w for w in result['windows']}
            required = {e['window_id'] for e in result['events']} | {c['window_id'] for c in result['audio_clips']}
            missing = required - window_map.keys()
            if missing:
                for window in (await s.scalars(select(AudioWindow).where(AudioWindow.id.in_(missing)))).all():
                    window_map[window.id] = row(window)
            for event in result['events']:
                window = window_map.get(event['window_id'])
                captured = window['capture_started_at'] if window else None
                event['occurred_at'] = captured + timedelta(seconds=event['onset_s']) if captured else None
                event['detected_at'] = event['created_at']
                event['time_source'] = 'capture_clock' if captured else 'server_detection_only'
                event['audio_start_s'] = window['start_s'] + event['onset_s']
                event['audio_end_s'] = window['start_s'] + event['offset_s']
            for clip in result['audio_clips']:
                window = window_map[clip['window_id']]
                clip['audio_start_s'] = window['start_s'] + clip['start_s']
                clip['audio_end_s'] = window['start_s'] + clip['end_s']
            result['anomaly_stage_counts'] = dict((await s.execute(select(AnomalyWindow.stage, func.count(AnomalyWindow.id))
                .where(AnomalyWindow.session_id == session_id).group_by(AnomalyWindow.stage))).all())
            latest = await s.scalar(summaries.order_by(SupportSummary.created_at.desc(), SupportSummary.id).limit(1))
            result['support_summary'] = row(latest) if latest else None
            return result

    async def get_clip(self, clip_id):
        async with self.sessions() as s:
            clip = await s.get(AudioClip, clip_id)
            return row(clip) if clip else None

    async def add_customer_check(self, session_id, author, observation, action_taken, result, event_id=None):
        async with self.sessions.begin() as s:
            if await s.get(WashSession, session_id) is None: return None
            if event_id:
                event = await s.scalar(select(SoundEvent).join(AudioWindow).where(
                    SoundEvent.id == event_id, AudioWindow.session_id == session_id))
                if event is None: raise ValueError('Event does not belong to this session')
            check = CustomerCheck(session_id=session_id, event_id=event_id, author=author,
                                  observation=observation, action_taken=action_taken, result=result)
            s.add(check); await s.flush()
            return row(check)

    async def support_facts(self, session_id):
        async with self.sessions() as s:
            if await s.get(WashSession, session_id) is None: return None
            windows = [row(w) for w in (await s.scalars(select(AudioWindow).where(AudioWindow.session_id == session_id))).all()]
            events = [row(e) for e in (await s.scalars(select(SoundEvent).join(AudioWindow).where(AudioWindow.session_id == session_id))).all()]
            clips = [row(c) for c in (await s.scalars(select(AudioClip).join(AudioWindow).where(AudioWindow.session_id == session_id))).all()]
            checks = [row(c) for c in (await s.scalars(select(CustomerCheck).where(CustomerCheck.session_id == session_id))).all()]
            session = await s.get(WashSession, session_id)
            return build_facts(session_id, events, windows, clips, checks, session.anomaly_summary)

    async def save_support_summary(self, session_id, facts, generated=None):
        input_hash = facts_hash(facts)
        generated = generated or {'summary_text': rule_summary(facts), 'source': 'rule', 'model': None}
        async with self.sessions.begin() as s:
            statement = insert(SupportSummary).values(id=uid(), created_at=now(), session_id=session_id,
                input_hash=input_hash, facts=facts, **generated).on_conflict_do_nothing(constraint='uq_support_summary_input')
            await s.execute(statement)
            summary = await s.scalar(select(SupportSummary).where(SupportSummary.session_id == session_id,
                SupportSummary.input_hash == input_hash, SupportSummary.source == generated['source']))
            return row(summary)

    async def cached_support_summary(self, session_id, facts):
        async with self.sessions() as s:
            value = await s.scalar(select(SupportSummary).where(SupportSummary.session_id == session_id,
                SupportSummary.input_hash == facts_hash(facts), SupportSummary.source == 'llm'))
            return row(value) if value else None

    async def add_note(self, session_id, author, content, confirmed_cause):
        async with self.sessions.begin() as s:
            if await s.get(WashSession, session_id) is None: return None
            note = ConsultationNote(session_id=session_id, author=author, content=content,
                                    confirmed_cause=confirmed_cause)
            s.add(note)
            await s.flush()
            return row(note)
