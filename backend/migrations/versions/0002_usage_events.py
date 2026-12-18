"""Add usage_events table for provider metering and cost reporting.

Revision ID: 0002_usage_events
Revises: 0001_initial_schema
Create Date: 2026-12-14
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy import inspect

revision = "0002_usage_events"
down_revision = "0001_initial_schema"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    existing_tables = set(inspect(bind).get_table_names())
    if "usage_events" not in existing_tables:
        op.create_table(
            "usage_events",
            sa.Column("id", sa.String(length=36), primary_key=True),
            sa.Column("user_id", sa.String(length=36), sa.ForeignKey("users.id", ondelete="SET NULL"), nullable=True),
            sa.Column("operation", sa.String(length=60), nullable=False),
            sa.Column("provider", sa.String(length=40), nullable=False),
            sa.Column("model", sa.String(length=120), nullable=False, server_default=""),
            sa.Column("input_units", sa.Float(), nullable=False, server_default="0"),
            sa.Column("output_units", sa.Float(), nullable=False, server_default="0"),
            sa.Column("unit_type", sa.String(length=24), nullable=False, server_default="tokens"),
            sa.Column("estimated_cost_usd", sa.Float(), nullable=False, server_default="0"),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        )
        op.create_index("ix_usage_events_user_id", "usage_events", ["user_id"])
        op.create_index("ix_usage_events_operation", "usage_events", ["operation"])
        op.create_index("ix_usage_events_provider", "usage_events", ["provider"])
        op.create_index("ix_usage_events_created_at", "usage_events", ["created_at"])


def downgrade() -> None:
    bind = op.get_bind()
    if "usage_events" in set(inspect(bind).get_table_names()):
        op.drop_table("usage_events")
