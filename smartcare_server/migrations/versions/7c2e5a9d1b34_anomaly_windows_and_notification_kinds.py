"""정상 범위 이탈(becken k-NN) 판정 기록과 알림 종류 추가

- anomaly_windows: 10초 조각마다 k-NN 판정 결과
- wash_sessions.anomaly_summary: 세탁 1회 요약 (반복 판단 포함)
- notifications: kind(event/anomaly/combined/repeat), session_id, anomaly_window_id, related_event_ids.
  이벤트가 없는 알림(anomaly, repeat)과 여러 이벤트를 묶은 알림(combined)이 있어 event_id 는 비어 있을 수 있다.
  기존 알림은 kind='event' 이고 session_id 를 이벤트의 세션으로 채운다.
"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = '7c2e5a9d1b34'
down_revision = '1431c6045bfb'
branch_labels = None
depends_on = None


def upgrade():
    op.add_column('wash_sessions', sa.Column('anomaly_summary', postgresql.JSONB(astext_type=sa.Text()), nullable=True))
    op.create_table('anomaly_windows',
    sa.Column('window_id', sa.Uuid(as_uuid=False), nullable=False),
    sa.Column('session_id', sa.Uuid(as_uuid=False), nullable=False),
    sa.Column('start_s', sa.Integer(), nullable=False),
    sa.Column('model_version', sa.String(length=100), nullable=False),
    sa.Column('stage', sa.String(length=20), nullable=False),
    sa.Column('ratio', sa.Float(), nullable=True),
    sa.Column('shape_ratio', sa.Float(), nullable=True),
    sa.Column('noise_prob', sa.Float(), nullable=True),
    sa.Column('level_db', sa.Float(), nullable=True),
    sa.Column('counted', sa.Boolean(), nullable=False),
    sa.Column('alarm', sa.Boolean(), nullable=False),
    sa.Column('alarm_start', sa.Boolean(), nullable=False),
    sa.Column('tone_flag', sa.Boolean(), nullable=False),
    sa.Column('id', sa.Uuid(as_uuid=False), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
    sa.CheckConstraint("stage IN ('정상','크기만 변함','생활 소음 보류','이상 카운트','무음')", name='ck_anomaly_stage'),
    sa.ForeignKeyConstraint(['session_id'], ['wash_sessions.id'], ),
    sa.ForeignKeyConstraint(['window_id'], ['audio_windows.id'], ),
    sa.PrimaryKeyConstraint('id'),
    sa.UniqueConstraint('window_id')
    )
    op.create_index(op.f('ix_anomaly_windows_session_id'), 'anomaly_windows', ['session_id'], unique=False)

    op.add_column('notifications', sa.Column('kind', sa.String(length=20), server_default='event', nullable=False))
    op.add_column('notifications', sa.Column('session_id', sa.Uuid(as_uuid=False), nullable=True))
    op.add_column('notifications', sa.Column('anomaly_window_id', sa.Uuid(as_uuid=False), nullable=True))
    op.add_column('notifications', sa.Column('related_event_ids', postgresql.JSONB(astext_type=sa.Text()),
                                             server_default='[]', nullable=False))
    op.alter_column('notifications', 'event_id', existing_type=sa.Uuid(as_uuid=False), nullable=True)
    op.create_foreign_key('fk_notifications_session', 'notifications', 'wash_sessions', ['session_id'], ['id'])
    op.create_foreign_key('fk_notifications_anomaly_window', 'notifications', 'anomaly_windows', ['anomaly_window_id'], ['id'])
    op.create_index(op.f('ix_notifications_session_id'), 'notifications', ['session_id'], unique=False)
    op.create_index(op.f('ix_notifications_anomaly_window_id'), 'notifications', ['anomaly_window_id'], unique=False)
    op.execute("""UPDATE notifications n SET session_id = w.session_id
                  FROM sound_events e JOIN audio_windows w ON w.id = e.window_id
                  WHERE n.event_id = e.id AND n.session_id IS NULL""")
    op.create_check_constraint('ck_notification_kind', 'notifications', "kind IN ('event','anomaly','combined','repeat')")
    op.create_check_constraint('ck_notification_event', 'notifications', "kind <> 'event' OR event_id IS NOT NULL")
    op.create_check_constraint('ck_notification_session', 'notifications', "kind = 'event' OR session_id IS NOT NULL")
    op.create_check_constraint('ck_notification_anomaly', 'notifications',
                               "kind NOT IN ('anomaly','combined') OR anomaly_window_id IS NOT NULL")


def downgrade():
    # 이벤트가 없는 알림은 이전 구조에 담을 수 없으므로 지운다 (그 푸시 기록 포함).
    op.execute("DELETE FROM push_attempts WHERE notification_id IN (SELECT id FROM notifications WHERE event_id IS NULL)")
    op.execute("DELETE FROM notifications WHERE event_id IS NULL")
    for name in ['ck_notification_anomaly', 'ck_notification_session', 'ck_notification_event', 'ck_notification_kind']:
        op.drop_constraint(name, 'notifications', type_='check')
    op.drop_index(op.f('ix_notifications_anomaly_window_id'), table_name='notifications')
    op.drop_index(op.f('ix_notifications_session_id'), table_name='notifications')
    op.drop_constraint('fk_notifications_anomaly_window', 'notifications', type_='foreignkey')
    op.drop_constraint('fk_notifications_session', 'notifications', type_='foreignkey')
    op.alter_column('notifications', 'event_id', existing_type=sa.Uuid(as_uuid=False), nullable=False)
    for col in ['related_event_ids', 'anomaly_window_id', 'session_id', 'kind']:
        op.drop_column('notifications', col)
    op.drop_index(op.f('ix_anomaly_windows_session_id'), table_name='anomaly_windows')
    op.drop_table('anomaly_windows')
    op.drop_column('wash_sessions', 'anomaly_summary')
