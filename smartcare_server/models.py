"""SQLAlchemy entities for local history. Times are UTC; audio offsets are seconds."""
from datetime import datetime, timezone
from uuid import uuid4

from sqlalchemy import BigInteger, Boolean, CheckConstraint, DateTime, Float, ForeignKey, Index, Integer, String, Text, UniqueConstraint, Uuid
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy.dialects.postgresql import JSONB

def now(): return datetime.now(timezone.utc)
def uid(): return str(uuid4())

class Base(DeclarativeBase): pass

class Identity:
    id: Mapped[str] = mapped_column(Uuid(as_uuid=False), primary_key=True, default=uid)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)

class AppUser(Identity, Base):
    __tablename__ = 'app_users'
    name: Mapped[str] = mapped_column(String(100))

class Device(Identity, Base):
    __tablename__ = 'devices'
    user_id: Mapped[str] = mapped_column(ForeignKey('app_users.id'), index=True)
    name: Mapped[str] = mapped_column(String(100))

class WashSession(Identity, Base):
    __tablename__ = 'wash_sessions'
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    status: Mapped[str] = mapped_column(String(20), default='streaming')
    processed_seconds: Mapped[int] = mapped_column(Integer, default=0)
    received_bytes: Mapped[int] = mapped_column(BigInteger, default=0)
    discarded_bytes: Mapped[int] = mapped_column(Integer, default=0)
    # 정상 범위 이탈 판정(becken k-NN) 세탁 1회 요약: level, alarms, stage_counts ... (anomaly.AnomalySession.end)
    anomaly_summary: Mapped[dict | None] = mapped_column(JSONB)
    user_id: Mapped[str | None] = mapped_column(ForeignKey('app_users.id'), index=True)
    device_id: Mapped[str | None] = mapped_column(ForeignKey('devices.id'), index=True)
    anomaly_finalized_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    __table_args__ = (CheckConstraint("status IN ('streaming','completed','disconnected','invalid_audio','failed')", name='ck_wash_session_status'),)

class AudioWindow(Identity, Base):
    __tablename__ = 'audio_windows'
    session_id: Mapped[str] = mapped_column(ForeignKey('wash_sessions.id'), index=True)
    start_s: Mapped[int] = mapped_column(Integer)
    duration_s: Mapped[int] = mapped_column(Integer, default=10)
    pcm_sha256: Mapped[str] = mapped_column(String(64))
    sed_model: Mapped[str] = mapped_column(String(100), default='crnn-v3-fa')
    status: Mapped[str] = mapped_column(String(20), default='processing')
    capture_started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    stage_estimate: Mapped[str] = mapped_column(String(20), default='unknown', server_default='unknown')
    stage_source: Mapped[str] = mapped_column(String(30), default='unknown', server_default='unknown')
    stage_confidence: Mapped[float | None] = mapped_column(Float)
    stage_model_version: Mapped[str | None] = mapped_column(String(100))
    conditions: Mapped[dict] = mapped_column(JSONB, default=dict, server_default='{}')
    __table_args__ = (UniqueConstraint('session_id', 'start_s'),
        CheckConstraint('start_s >= 0 AND duration_s = 10'),
        CheckConstraint("status IN ('processing','processed','failed')"),
        CheckConstraint("stage_estimate IN ('unknown','soak','inlet','wash','spin','ended')", name='ck_window_stage'),
        CheckConstraint("stage_source IN ('unknown','model','device','customer','test_metadata')", name='ck_window_stage_source'),
        CheckConstraint('stage_confidence IS NULL OR (stage_confidence >= 0 AND stage_confidence <= 1)', name='ck_window_stage_confidence'))

class AudioClip(Identity, Base):
    __tablename__ = 'audio_clips'
    window_id: Mapped[str] = mapped_column(ForeignKey('audio_windows.id'), index=True)
    start_s: Mapped[float] = mapped_column(Float)
    end_s: Mapped[float] = mapped_column(Float)
    storage_key: Mapped[str] = mapped_column(String(100), unique=True)
    sha256: Mapped[str] = mapped_column(String(64))
    byte_size: Mapped[int] = mapped_column(Integer)
    sample_rate: Mapped[int] = mapped_column(Integer, default=16000)
    __table_args__ = (CheckConstraint('start_s >= 0 AND end_s > start_s AND end_s <= 10'),)

class SoundEvent(Identity, Base):
    __tablename__ = 'sound_events'
    window_id: Mapped[str] = mapped_column(ForeignKey('audio_windows.id'), index=True)
    label: Mapped[str] = mapped_column(String(50), index=True)
    onset_s: Mapped[float] = mapped_column(Float)
    offset_s: Mapped[float] = mapped_column(Float)
    score: Mapped[float] = mapped_column(Float)
    is_normal: Mapped[bool] = mapped_column(Boolean)
    alert_decision: Mapped[str] = mapped_column(String(20))
    clip_id: Mapped[str | None] = mapped_column(ForeignKey('audio_clips.id', name='fk_sound_events_clip'), index=True)
    __table_args__ = (CheckConstraint('score >= 0 AND score <= 1'),
        CheckConstraint('onset_s >= 0 AND offset_s > onset_s AND offset_s <= 10'),
        CheckConstraint("alert_decision IN ('normal','cooldown','notify')"))

class AnomalyWindow(Identity, Base):
    """10초 조각 하나의 정상 범위 이탈 판정 (k-NN -> 크기 검사 -> 생활 소음 판별 -> 카운트)."""
    __tablename__ = 'anomaly_windows'
    window_id: Mapped[str] = mapped_column(ForeignKey('audio_windows.id'), unique=True)
    session_id: Mapped[str] = mapped_column(ForeignKey('wash_sessions.id'), index=True)
    start_s: Mapped[int] = mapped_column(Integer)
    model_version: Mapped[str] = mapped_column(String(100))
    stage: Mapped[str] = mapped_column(String(20))
    ratio: Mapped[float | None] = mapped_column(Float)
    shape_ratio: Mapped[float | None] = mapped_column(Float)
    noise_prob: Mapped[float | None] = mapped_column(Float)
    level_db: Mapped[float | None] = mapped_column(Float)
    counted: Mapped[bool] = mapped_column(Boolean)
    alarm: Mapped[bool] = mapped_column(Boolean)
    alarm_start: Mapped[bool] = mapped_column(Boolean)
    tone_flag: Mapped[bool] = mapped_column(Boolean, default=False)
    __table_args__ = (CheckConstraint("stage IN ('정상','크기만 변함','생활 소음 보류','이상 카운트','무음')", name='ck_anomaly_stage'),)

class Notification(Identity, Base):
    __tablename__ = 'notifications'
    # kind: event = 이벤트음 1개, anomaly = 정상 범위 이탈, combined = 이벤트음 + 정상 범위 이탈, repeat = 세탁 반복
    kind: Mapped[str] = mapped_column(String(20), default='event', server_default='event')
    session_id: Mapped[str | None] = mapped_column(ForeignKey('wash_sessions.id', name='fk_notifications_session'), index=True)
    event_id: Mapped[str | None] = mapped_column(ForeignKey('sound_events.id'), unique=True)
    anomaly_window_id: Mapped[str | None] = mapped_column(ForeignKey('anomaly_windows.id', name='fk_notifications_anomaly_window'), index=True)
    related_event_ids: Mapped[list] = mapped_column(JSONB, default=list, server_default='[]')
    status: Mapped[str] = mapped_column(String(20), default='generating')
    title: Mapped[str | None] = mapped_column(String(200))
    message: Mapped[str | None] = mapped_column(Text)
    source: Mapped[str | None] = mapped_column(String(20))
    requested_model: Mapped[str] = mapped_column(String(100))
    model: Mapped[str | None] = mapped_column(String(100))
    reason: Mapped[str | None] = mapped_column(String(100))
    reference_url: Mapped[str | None] = mapped_column(Text)
    reference_coverage: Mapped[str | None] = mapped_column(String(40))
    guide_sha256: Mapped[str] = mapped_column(String(64))
    prompt_version: Mapped[str] = mapped_column(String(40), default='mobile-advice-v2')
    __table_args__ = (CheckConstraint("status IN ('generating','ready','failed')"),
        CheckConstraint("kind IN ('event','anomaly','combined','repeat','wash_summary')", name='ck_notification_kind'),
        CheckConstraint("kind <> 'event' OR event_id IS NOT NULL", name='ck_notification_event'),
        CheckConstraint("kind = 'event' OR session_id IS NOT NULL", name='ck_notification_session'),
        CheckConstraint("kind NOT IN ('anomaly','combined') OR anomaly_window_id IS NOT NULL", name='ck_notification_anomaly'))

class PushAttempt(Identity, Base):
    __tablename__ = 'push_attempts'
    notification_id: Mapped[str] = mapped_column(ForeignKey('notifications.id'), index=True)
    provider: Mapped[str] = mapped_column(String(30), default='ntfy')
    status: Mapped[str] = mapped_column(String(40), default='pending')
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    provider_message_id: Mapped[str | None] = mapped_column(String(200))
    __table_args__ = (CheckConstraint("status IN ('pending','accepted_by_provider','failed','not_configured')"),)

class ConsultationNote(Identity, Base):
    __tablename__ = 'consultation_notes'
    session_id: Mapped[str] = mapped_column(ForeignKey('wash_sessions.id'), index=True)
    author: Mapped[str] = mapped_column(String(100))
    content: Mapped[str] = mapped_column(Text)
    confirmed_cause: Mapped[str | None] = mapped_column(Text)

class CustomerCheck(Identity, Base):
    __tablename__ = 'customer_checks'
    session_id: Mapped[str] = mapped_column(ForeignKey('wash_sessions.id'), index=True)
    event_id: Mapped[str | None] = mapped_column(ForeignKey('sound_events.id'), index=True)
    author: Mapped[str] = mapped_column(String(100))
    observation: Mapped[str] = mapped_column(Text)
    action_taken: Mapped[str | None] = mapped_column(Text)
    result: Mapped[str] = mapped_column(String(20), default='unknown')
    __table_args__ = (CheckConstraint("result IN ('unknown','resolved','persists','not_checked')"),)

class SupportSummary(Identity, Base):
    __tablename__ = 'support_summaries'
    session_id: Mapped[str] = mapped_column(ForeignKey('wash_sessions.id'), index=True)
    input_hash: Mapped[str] = mapped_column(String(64))
    facts: Mapped[dict] = mapped_column(JSONB)
    summary_text: Mapped[str] = mapped_column(Text)
    source: Mapped[str] = mapped_column(String(20))
    model: Mapped[str | None] = mapped_column(String(100))
    __table_args__ = (UniqueConstraint('session_id', 'input_hash', 'source', name='uq_support_summary_input'),
                     CheckConstraint("source IN ('rule','llm')"))

Index('ix_sessions_created', WashSession.created_at)
