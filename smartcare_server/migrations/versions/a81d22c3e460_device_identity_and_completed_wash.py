"""Device-scoped completed washes and end-of-wash notifications."""
from alembic import op
import sqlalchemy as sa

revision = 'a81d22c3e460'
down_revision = '7c2e5a9d1b34'
branch_labels = None
depends_on = None

def upgrade():
    op.create_table('app_users',
        sa.Column('id', sa.Uuid(as_uuid=False), primary_key=True),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
        sa.Column('name', sa.String(100), nullable=False))
    op.create_table('devices',
        sa.Column('id', sa.Uuid(as_uuid=False), primary_key=True),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
        sa.Column('user_id', sa.Uuid(as_uuid=False), sa.ForeignKey('app_users.id'), nullable=False),
        sa.Column('name', sa.String(100), nullable=False))
    op.create_index('ix_devices_user_id', 'devices', ['user_id'])
    op.add_column('wash_sessions', sa.Column('user_id', sa.Uuid(as_uuid=False), nullable=True))
    op.add_column('wash_sessions', sa.Column('device_id', sa.Uuid(as_uuid=False), nullable=True))
    op.add_column('wash_sessions', sa.Column('anomaly_finalized_at', sa.DateTime(timezone=True), nullable=True))
    op.create_foreign_key('fk_wash_user', 'wash_sessions', 'app_users', ['user_id'], ['id'])
    op.create_foreign_key('fk_wash_device', 'wash_sessions', 'devices', ['device_id'], ['id'])
    op.create_index('ix_wash_sessions_user_id', 'wash_sessions', ['user_id'])
    op.create_index('ix_wash_sessions_device_id', 'wash_sessions', ['device_id'])
    # Original migration had an unnamed status check; discover its PostgreSQL name.
    for check in sa.inspect(op.get_bind()).get_check_constraints('wash_sessions'):
        if 'streaming' in check['sqltext'] and 'status' in check['sqltext']:
            op.drop_constraint(check['name'], 'wash_sessions', type_='check')
    op.create_check_constraint('ck_wash_session_status', 'wash_sessions',
        "status IN ('streaming','completed','disconnected','invalid_audio','failed')")
    op.drop_constraint('ck_notification_kind', 'notifications', type_='check')
    op.create_check_constraint('ck_notification_kind', 'notifications',
        "kind IN ('event','anomaly','combined','repeat','wash_summary')")

def downgrade():
    bind = op.get_bind()
    if bind.execute(sa.text("SELECT EXISTS(SELECT 1 FROM app_users) OR EXISTS(SELECT 1 FROM wash_sessions WHERE status='completed') OR EXISTS(SELECT 1 FROM notifications WHERE kind='wash_summary')")).scalar():
        raise RuntimeError('New identity/completion data exists; export and reconcile it before downgrading')
    op.drop_constraint('ck_notification_kind', 'notifications', type_='check')
    op.create_check_constraint('ck_notification_kind', 'notifications', "kind IN ('event','anomaly','combined','repeat')")
    op.drop_constraint('ck_wash_session_status', 'wash_sessions', type_='check')
    op.create_check_constraint('wash_sessions_status_check', 'wash_sessions', "status IN ('streaming','disconnected','invalid_audio','failed')")
    for name in ['ix_wash_sessions_device_id', 'ix_wash_sessions_user_id']: op.drop_index(name, table_name='wash_sessions')
    for name in ['fk_wash_device', 'fk_wash_user']: op.drop_constraint(name, 'wash_sessions', type_='foreignkey')
    for name in ['anomaly_finalized_at', 'device_id', 'user_id']: op.drop_column('wash_sessions', name)
    op.drop_index('ix_devices_user_id', table_name='devices')
    op.drop_table('devices')
    op.drop_table('app_users')
