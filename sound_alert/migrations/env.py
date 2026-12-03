import asyncio
import os
from pathlib import Path

from alembic import context
from dotenv import load_dotenv
from sqlalchemy import pool
from sqlalchemy.ext.asyncio import create_async_engine

from models import Base
from db_runtime import loop_factory

load_dotenv(Path(__file__).resolve().parents[1] / '.env', override=False)
url = os.environ.get('DATABASE_URL')
if not url: raise RuntimeError('Run setup_local_db.py first to configure DATABASE_URL')

def run(connection):
    context.configure(connection=connection, target_metadata=Base.metadata)
    with context.begin_transaction(): context.run_migrations()

async def online():
    engine = create_async_engine(url, poolclass=pool.NullPool)
    try:
        async with engine.connect() as connection: await connection.run_sync(run)
    finally: await engine.dispose()

if context.is_offline_mode():
    context.configure(url=url, target_metadata=Base.metadata, literal_binds=True)
    with context.begin_transaction(): context.run_migrations()
else:
    asyncio.run(online(), loop_factory=loop_factory)
