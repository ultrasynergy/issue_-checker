from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor

from sqlalchemy import func
from sqlalchemy.orm import Session

from .ai_engine import IssueClassifierEngine, ReferenceIssue
from .config import settings
from .database import SessionLocal, engine as db_engine
from .github_client import GitHubClient, normalize_assignees, normalize_labels, parse_dt
from .labeling import derive_verdict_from_comments_and_events
from .models import GitHubToken, Issue, IssueComment, IssueEvent, IssueStatusSignal, SyncState
from .retrieval import update_fts_doc_for_issue

_FETCH_POOL = ThreadPoolExecutor(max_workers=4)


def to_utc_aware(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def upsert_issue(db: Session, issue_json: dict) -> Issue:
    obj = db.query(Issue).filter(Issue.number == issue_json["number"]).first()
    if not obj:
        obj = db.query(Issue).filter(Issue.github_id == issue_json["id"]).first()
    if not obj:
        obj = Issue(github_id=issue_json["id"], number=issue_json["number"])
        db.add(obj)

    obj.node_id = issue_json.get("node_id")
    obj.state = issue_json.get("state") or "unknown"
    obj.state_reason = issue_json.get("state_reason")
    obj.title = issue_json.get("title") or ""
    obj.body = issue_json.get("body")
    obj.author_login = (issue_json.get("user") or {}).get("login")
    obj.author_association = issue_json.get("author_association")
    obj.labels = normalize_labels(issue_json)
    obj.assignees = normalize_assignees(issue_json)
    obj.milestone = issue_json.get("milestone")
    obj.locked = bool(issue_json.get("locked"))
    obj.comments_count = issue_json.get("comments") or 0
    obj.created_at = parse_dt(issue_json.get("created_at"))
    obj.updated_at = parse_dt(issue_json.get("updated_at"))
    obj.closed_at = parse_dt(issue_json.get("closed_at"))
    obj.closed_by = ((issue_json.get("closed_by") or {}).get("login")) if issue_json.get("closed_by") else None
    obj.html_url = issue_json.get("html_url")
    obj.raw_json = issue_json
    obj.ingested_at = datetime.now(timezone.utc)
    return obj


def replace_comments(db: Session, issue: Issue, comments: list[dict]) -> None:
    db.query(IssueComment).filter(IssueComment.issue_id == issue.id).delete()
    for c in comments:
        db.add(
            IssueComment(
                issue_id=issue.id,
                github_comment_id=c.get("id"),
                node_id=c.get("node_id"),
                author_login=(c.get("user") or {}).get("login"),
                author_association=c.get("author_association"),
                body=c.get("body"),
                created_at=parse_dt(c.get("created_at")),
                updated_at=parse_dt(c.get("updated_at")),
                html_url=c.get("html_url"),
                raw_json=c,
            )
        )


def replace_events(db: Session, issue: Issue, events: list[dict]) -> None:
    db.query(IssueEvent).filter(IssueEvent.issue_id == issue.id).delete()
    for e in events:
        db.add(
            IssueEvent(
                issue_id=issue.id,
                github_event_id=e.get("id"),
                event_type=e.get("event"),
                actor_login=(e.get("actor") or {}).get("login"),
                created_at=parse_dt(e.get("created_at")),
                commit_id=e.get("commit_id"),
                label=e.get("label"),
                raw_json=e,
            )
        )


def rebuild_engine_index(db: Session, engine: IssueClassifierEngine) -> None:
    refs: list[ReferenceIssue] = []
    issues = db.query(Issue).all()
    for i in issues:
        if i.verdict == "unknown":
            continue
        label_names = " ".join((l.get("name") or "") for l in (i.labels or []) if isinstance(l, dict)).strip()
        text = "\n".join(x for x in [i.title, i.body or "", label_names] if x)
        refs.append(
            ReferenceIssue(
                number=i.number,
                text=text,
                verdict=i.verdict,
                duplicate_of_issue_number=i.duplicate_of_issue_number,
                title=i.title,
            )
        )
    engine.rebuild_index(refs)


def seed_github_tokens(db: Session) -> None:
    for token in settings.github_token_list():
        exists = db.query(GitHubToken).filter(GitHubToken.token == token).first()
        if exists:
            if not exists.is_active:
                exists.is_active = True
            continue
        db.add(GitHubToken(token=token, alias=f"env-token-{token[:6]}", is_active=True))
    db.commit()


def process_issue_payload(db: Session, client: GitHubClient, issue_json: dict, latest_updated_at: datetime | None) -> datetime | None:
    issue = upsert_issue(db, issue_json)
    db.flush()

    issue_updated_at = to_utc_aware(parse_dt(issue_json.get("updated_at")))
    latest_updated_at = to_utc_aware(latest_updated_at)
    if issue_updated_at and (latest_updated_at is None or issue_updated_at > latest_updated_at):
        latest_updated_at = issue_updated_at

    comments_future = _FETCH_POOL.submit(client.fetch_issue_comments, issue.number)
    events_future = _FETCH_POOL.submit(client.fetch_issue_events, issue.number)
    comments = comments_future.result()
    events = events_future.result()
    replace_comments(db, issue, comments)
    replace_events(db, issue, events)

    verdict = derive_verdict_from_comments_and_events(
        issue.number,
        comments,
        events,
        issue_labels=issue_json.get("labels") or [],
    )
    issue.verdict = verdict.verdict
    issue.verdict_confidence = verdict.confidence
    issue.verdict_reason = verdict.reason
    issue.verdict_source = verdict.source
    issue.duplicate_of_issue_number = verdict.duplicate_of_issue_number

    db.query(IssueStatusSignal).filter(IssueStatusSignal.issue_id == issue.id).delete()
    if verdict.verdict != "unknown":
        db.add(
            IssueStatusSignal(
                issue_id=issue.id,
                source=verdict.source,
                signal_type=verdict.verdict,
                canonical_issue_number=verdict.duplicate_of_issue_number,
                evidence_snippet=verdict.evidence_snippet or verdict.reason,
                confidence=verdict.confidence,
            )
        )

    issue.embedding = None
    issue.embedding_model = None
    try:
        update_fts_doc_for_issue(db, issue.id)
    except Exception:
        pass

    return latest_updated_at


def _comments_events_from_db(issue: Issue, db: Session) -> tuple[list[dict], list[dict]]:
    """Convert stored IssueComment and IssueEvent rows to the dict shape expected by derive_verdict."""
    comments = [
        {
            "id": c.github_comment_id,
            "user": {"login": c.author_login},
            "body": c.body,
            "created_at": c.created_at.isoformat() if c.created_at else None,
        }
        for c in db.query(IssueComment).filter(IssueComment.issue_id == issue.id).order_by(IssueComment.created_at).all()
    ]
    events = [
        {
            "id": e.github_event_id,
            "event": e.event_type,
            "actor": {"login": e.actor_login},
            "label": e.label,
            "created_at": e.created_at.isoformat() if e.created_at else None,
        }
        for e in db.query(IssueEvent).filter(IssueEvent.issue_id == issue.id).order_by(IssueEvent.created_at).all()
    ]
    return comments, events


def backfill_verdicts_from_stored_comments(db: Session, engine: IssueClassifierEngine | None = None) -> dict:
    """Re-derive verdict and status signals from existing issue_comments and issue_events. No GitHub fetch."""
    Issue.metadata.create_all(bind=db_engine)
    issues = db.query(Issue).all()
    updated = 0
    signals_created = 0
    for issue in issues:
        comments, events = _comments_events_from_db(issue, db)
        verdict = derive_verdict_from_comments_and_events(
            issue.number,
            comments,
            events,
            issue_labels=issue.labels or [],
        )
        issue.verdict = verdict.verdict
        issue.verdict_confidence = verdict.confidence
        issue.verdict_reason = verdict.reason
        issue.verdict_source = verdict.source
        issue.duplicate_of_issue_number = verdict.duplicate_of_issue_number
        updated += 1

        db.query(IssueStatusSignal).filter(IssueStatusSignal.issue_id == issue.id).delete()
        if verdict.verdict != "unknown":
            db.add(
                IssueStatusSignal(
                    issue_id=issue.id,
                    source=verdict.source,
                    signal_type=verdict.verdict,
                    canonical_issue_number=verdict.duplicate_of_issue_number,
                    evidence_snippet=verdict.evidence_snippet or verdict.reason,
                    confidence=verdict.confidence,
                )
            )
            signals_created += 1
    db.commit()
    if engine:
        rebuild_engine_index(db, engine)
    return {"status": "ok", "issues_processed": len(issues), "signals_created": signals_created}


def run_sync_once(engine: IssueClassifierEngine) -> dict:
    Issue.metadata.create_all(bind=db_engine)
    db = SessionLocal()
    seed_github_tokens(db)
    client = GitHubClient()

    try:
        state = db.query(SyncState).filter(SyncState.source == "github_issues").first()
        if not state:
            state = SyncState(source="github_issues")
            db.add(state)
            db.flush()

        sync_started_at = datetime.now(timezone.utc)
        state.status = "running"
        state.details = "Sync started"
        db.commit()

        is_initial = state.last_issue_updated_at is None
        if is_initial:
            issues = client.fetch_all_issues(max_items=settings.initial_sync_max_issues)
        else:
            since_iso = to_utc_aware(state.last_issue_updated_at).isoformat().replace("+00:00", "Z")
            issues = client.fetch_updated_issues_since(since_iso, max_items=settings.sync_max_issues_per_run)

        latest_updated_at = to_utc_aware(state.last_issue_updated_at)
        processed = 0

        for issue_json in issues:
            latest_updated_at = process_issue_payload(db, client, issue_json, latest_updated_at)
            processed += 1

        state.last_sync_at = sync_started_at
        state.last_issue_updated_at = latest_updated_at
        state.status = "ok"
        mode = "initial" if is_initial else "incremental"
        state.details = f"{mode} sync processed {processed} issues"

        db.commit()

        rebuild_engine_index(db, engine)

        return {
            "status": "ok",
            "mode": "initial" if is_initial else "incremental",
            "processed_issues": processed,
            "last_issue_updated_at": latest_updated_at.isoformat() if latest_updated_at else None,
        }
    except Exception as e:
        db.rollback()
        state = db.query(SyncState).filter(SyncState.source == "github_issues").first()
        if not state:
            state = SyncState(source="github_issues")
            db.add(state)
        state.last_sync_at = datetime.now(timezone.utc)
        state.status = "error"
        state.details = str(e)
        db.commit()
        return {"status": "error", "error": str(e)}
    finally:
        db.close()


def run_full_range_sync(engine: IssueClassifierEngine) -> dict:
    Issue.metadata.create_all(bind=db_engine)
    db = SessionLocal()
    seed_github_tokens(db)
    client = GitHubClient()

    try:
        state = db.query(SyncState).filter(SyncState.source == "github_issues").first()
        if not state:
            state = SyncState(source="github_issues")
            db.add(state)
            db.flush()

        sync_started_at = datetime.now(timezone.utc)
        state.status = "running"
        state.details = "Full-range sync started"
        db.commit()

        all_issues_raw = client.fetch_all_issues(max_items=None)
        # GitHub pagination on updated-sorted issues can produce duplicates across pages.
        deduped_by_number = {int(x.get("number", 0)): x for x in all_issues_raw if int(x.get("number", 0)) > 0}
        all_issues = [deduped_by_number[n] for n in sorted(deduped_by_number.keys())]
        last_number = max(deduped_by_number.keys(), default=0)
        latest_updated_at = to_utc_aware(state.last_issue_updated_at)
        start_after = db.query(func.max(Issue.number)).scalar() or 0
        processed = 0
        last_processed_number = start_after
        seen_numbers: set[int] = set()

        for issue_json in all_issues:
            issue_number = int(issue_json.get("number", 0))
            if issue_number <= start_after:
                continue
            if issue_number in seen_numbers:
                continue
            seen_numbers.add(issue_number)
            latest_updated_at = process_issue_payload(db, client, issue_json, latest_updated_at)
            processed += 1
            last_processed_number = issue_number

            # Periodic commits so long syncs are resumable.
            if processed % 100 == 0:
                state.details = (
                    f"full-range running: processed {processed}, "
                    f"last_issue_number={last_processed_number}, total_latest={last_number}"
                )
                db.commit()

        state.last_sync_at = sync_started_at
        state.last_issue_updated_at = latest_updated_at
        state.status = "ok"
        state.details = (
            f"full-range sync processed {processed} new issues "
            f"(resumed_after={start_after}, latest={last_number})"
        )
        db.commit()

        rebuild_engine_index(db, engine)
        return {
            "status": "ok",
            "mode": "full_range",
            "processed_issues": processed,
            "resumed_after_issue_number": start_after,
            "last_processed_issue_number": last_processed_number,
            "last_issue_number": last_number,
            "last_issue_updated_at": latest_updated_at.isoformat() if latest_updated_at else None,
        }
    except Exception as e:
        db.rollback()
        state = db.query(SyncState).filter(SyncState.source == "github_issues").first()
        if not state:
            state = SyncState(source="github_issues")
            db.add(state)
        state.last_sync_at = datetime.now(timezone.utc)
        state.status = "error"
        state.details = f"full-range sync error: {str(e)}"
        db.commit()
        return {"status": "error", "error": str(e)}
    finally:
        db.close()


async def periodic_sync_loop(engine: IssueClassifierEngine, interval_seconds: int) -> None:
    while True:
        run_sync_once(engine)
        await asyncio.sleep(interval_seconds)
