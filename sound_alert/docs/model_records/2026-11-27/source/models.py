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

class WashSession(Identity, Base):
    __tablename__ = 'wash_sessions'
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    status: Mapped[str] = mapped_column(String(20), default='streaming')
    processed_seconds: Mapped[int] = mapped_column(Integer, default=0)
    received_bytes: Mapped[int] = mapped_column(BigInteger, default=0)
    discarded_bytes: Mapped[int] = mapped_column(Integer, default=0)
    __table_args__ = (CheckConstraint("status IN ('streaming','disconnected','invalid_audio','failed')"),)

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

class Notification(Identity, Base):
    __tablename__ = 'notifications'
    event_id: Mapped[str] = mapped_column(ForeignKey('sound_events.id'), unique=True)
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
    __table_args__ = (CheckConstraint("status IN ('generating','ready','failed')"),)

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
