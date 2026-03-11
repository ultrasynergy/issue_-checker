from datetime import datetime
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    JSON,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import TSVECTOR
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .database import Base

# Embedding stored as JSON (list of floats). Works without pgvector; use pgvector for indexed search when available.
EMBEDDING_DIM = 1536


class Issue(Base):
    __tablename__ = "issues"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    github_id: Mapped[int] = mapped_column(BigInteger, unique=True, index=True)
    node_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    number: Mapped[int] = mapped_column(Integer, unique=True, index=True)
    state: Mapped[str] = mapped_column(String(32), index=True)
    state_reason: Mapped[str | None] = mapped_column(String(64), nullable=True)
    title: Mapped[str] = mapped_column(Text)
    body: Mapped[str | None] = mapped_column(Text, nullable=True)
    author_login: Mapped[str | None] = mapped_column(String(128), nullable=True)
    author_association: Mapped[str | None] = mapped_column(String(64), nullable=True)
    labels: Mapped[list | None] = mapped_column(JSON, nullable=True)
    assignees: Mapped[list | None] = mapped_column(JSON, nullable=True)
    milestone: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    locked: Mapped[bool] = mapped_column(Boolean, default=False)
    comments_count: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    updated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    closed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    closed_by: Mapped[str | None] = mapped_column(String(128), nullable=True)
    html_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    raw_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)

    verdict: Mapped[str] = mapped_column(String(32), default="unknown", index=True)
    duplicate_of_issue_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    verdict_confidence: Mapped[float] = mapped_column(Float, default=0.0)
    verdict_source: Mapped[str | None] = mapped_column(String(64), nullable=True)
    verdict_reason: Mapped[str | None] = mapped_column(Text, nullable=True)

    embedding: Mapped[list | None] = mapped_column(JSON, nullable=True)  # list of floats, length EMBEDDING_DIM
    embedding_model: Mapped[str | None] = mapped_column(String(64), nullable=True)
    fts_doc: Mapped[Any] = mapped_column(TSVECTOR(), nullable=True)

    ingested_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=datetime.utcnow)

    comments: Mapped[list["IssueComment"]] = relationship(back_populates="issue", cascade="all,delete-orphan")
    events: Mapped[list["IssueEvent"]] = relationship(back_populates="issue", cascade="all,delete-orphan")
    status_signals: Mapped[list["IssueStatusSignal"]] = relationship(back_populates="issue", cascade="all,delete-orphan")


class IssueComment(Base):
    __tablename__ = "issue_comments"
    __table_args__ = (UniqueConstraint("github_comment_id", name="uq_comment_github_id"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    issue_id: Mapped[int] = mapped_column(ForeignKey("issues.id", ondelete="CASCADE"), index=True)
    github_comment_id: Mapped[int] = mapped_column(BigInteger, index=True)
    node_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    author_login: Mapped[str | None] = mapped_column(String(128), nullable=True)
    author_association: Mapped[str | None] = mapped_column(String(64), nullable=True)
    body: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    updated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    html_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    raw_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)

    issue: Mapped[Issue] = relationship(back_populates="comments")


class IssueEvent(Base):
    __tablename__ = "issue_events"
    __table_args__ = (UniqueConstraint("github_event_id", name="uq_event_github_id"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    issue_id: Mapped[int] = mapped_column(ForeignKey("issues.id", ondelete="CASCADE"), index=True)
    github_event_id: Mapped[int] = mapped_column(BigInteger, index=True)
    event_type: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    actor_login: Mapped[str | None] = mapped_column(String(128), nullable=True)
    created_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    commit_id: Mapped[str | None] = mapped_column(String(80), nullable=True)
    label: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    raw_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)

    issue: Mapped[Issue] = relationship(back_populates="events")


class IssueStatusSignal(Base):
    """Stored evidence for verdict: one row per issue from maintainer comment, label event, or labels_score."""
    __tablename__ = "issue_status_signals"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    issue_id: Mapped[int] = mapped_column(ForeignKey("issues.id", ondelete="CASCADE"), index=True)
    source: Mapped[str] = mapped_column(String(64), index=True)  # maintainer_comment | label_event | labels_score
    signal_type: Mapped[str] = mapped_column(String(32), index=True)  # duplicate | invalid | valid
    canonical_issue_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    evidence_snippet: Mapped[str | None] = mapped_column(Text, nullable=True)
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=datetime.utcnow)

    issue: Mapped["Issue"] = relationship(back_populates="status_signals")


class SyncState(Base):
    __tablename__ = "sync_state"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    source: Mapped[str] = mapped_column(String(64), unique=True)
    last_sync_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_issue_updated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    status: Mapped[str | None] = mapped_column(String(32), nullable=True)
    details: Mapped[str | None] = mapped_column(Text, nullable=True)


class InferenceLog(Base):
    __tablename__ = "inference_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    input_text: Mapped[str] = mapped_column(Text)
    predicted_verdict: Mapped[str] = mapped_column(String(32), index=True)
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    explanation: Mapped[str | None] = mapped_column(Text, nullable=True)
    duplicate_of_issue_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    suggestions: Mapped[list | None] = mapped_column(JSON, nullable=True)
    top_matches: Mapped[list | None] = mapped_column(JSON, nullable=True)
    model_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=datetime.utcnow)


class GitHubToken(Base):
    __tablename__ = "github_tokens"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    token: Mapped[str] = mapped_column(Text, unique=True, index=True)
    alias: Mapped[str | None] = mapped_column(String(128), nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, index=True)
    last_limited_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=datetime.utcnow, onupdate=datetime.utcnow)
