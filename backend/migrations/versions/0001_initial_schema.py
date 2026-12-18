"""Initial Memo schema baseline.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-14
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy import inspect, text

revision = "0001_initial_schema"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        bind.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))

    existing_tables = set(inspect(bind).get_table_names())
    if "users" not in existing_tables:
        from app.infrastructure.database import models  # noqa: F401
        from app.infrastructure.database.session import Base

        Base.metadata.create_all(bind=bind)


def downgrade() -> None:
    for table in (
        "audit_events",
        "idempotency_records",
        "jobs",
        "messages",
        "conversations",
        "memories",
        "transcripts",
        "recordings",
        "system_settings",
        "token_sessions",
        "users",
    ):
        op.drop_table(table)
