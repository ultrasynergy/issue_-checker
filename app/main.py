from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from sqlalchemy import text
from sqlalchemy.orm import Session

from .ai_engine import IssueClassifierEngine
from .ai_pipeline import run_ai_pipeline
from .config import settings
from .database import Base, SessionLocal, engine, get_db
from .db_retrieval import ensure_retrieval_schema
from .evaluation import evaluate_tfidf_vs_postgres
from .models import GitHubToken, InferenceLog, Issue, IssueStatusSignal, SyncState
from .retrieval import (
    candidates_to_baseline_result,
    hybrid_retrieve,
    refresh_embeddings_incremental,
)
from .sync_service import (
    backfill_verdicts_from_stored_comments,
    periodic_sync_loop,
    rebuild_engine_index,
    run_full_range_sync,
    run_sync_once,
)

classifier_engine = IssueClassifierEngine()


async def warm_index_background() -> None:
    db = SessionLocal()
    try:
        # Heavy operation (deep embedding index build) should not block HTTP startup.
        await asyncio.to_thread(rebuild_engine_index, db, classifier_engine)
    finally:
        db.close()


def ensure_engine_ready() -> None:
    if classifier_engine.reference_issues:
        return
    db = SessionLocal()
    try:
        rebuild_engine_index(db, classifier_engine)
    finally:
        db.close()


def build_suggestions(verdict: str, duplicate_ref: int | None = None) -> list[str]:
    if verdict == "duplicate":
        return [
            f"Review and reference existing issue #{duplicate_ref} before opening a new report."
            if duplicate_ref
            else "Check closest existing issue before filing.",
            "Add reproduction differences if your case is not exactly the same.",
        ]
    if verdict == "invalid":
        return [
            "Include clear reproduction steps with expected vs actual behavior.",
            "Attach logs/screenshots and environment details to make the report actionable.",
        ]
    if verdict == "valid":
        return ["Issue appears actionable; include minimal reproduction and logs for faster triage."]
    return ["Insufficient confidence; manually review similar issues."]


def predict_postgresql_similarity(db: Session, issue_text: str) -> dict:
    try:
        rows = db.execute(
            text(
                """
                SELECT
                    number,
                    title,
                    verdict,
                    duplicate_of_issue_number,
                    similarity(
                        lower(coalesce(title, '') || ' ' || coalesce(body, '')),
                        lower(:query_text)
                    ) AS score
                FROM issues
                WHERE verdict IN ('duplicate', 'invalid', 'valid')
                ORDER BY score DESC
                LIMIT 5
                """
            ),
            {"query_text": issue_text},
        ).mappings().all()
    except Exception as exc:
        return {
            "verdict": "unknown",
            "confidence": 0.0,
            "explanation": f"PostgreSQL similarity unavailable: {exc}",
            "duplicate_of_issue_number": None,
            "top_matches": [],
            "suggestions": ["Enable pg_trgm extension and retry."],
            "model_version": "postgresql-pg_trgm-v1",
        }

    if not rows:
        return {
            "verdict": "unknown",
            "confidence": 0.0,
            "explanation": "No labeled issues available for PostgreSQL similarity model.",
            "duplicate_of_issue_number": None,
            "top_matches": [],
            "suggestions": ["Run sync to ingest and label repository issues first."],
            "model_version": "postgresql-pg_trgm-v1",
        }

    weighted = {"duplicate": 0.0, "invalid": 0.0, "valid": 0.0}
    top_matches = []
    for row in rows:
        verdict = row["verdict"]
        score = max(float(row["score"] or 0.0), 0.0)
        top_matches.append(
            {
                "issue_number": row["number"],
                "title": row["title"],
                "verdict": verdict,
                "duplicate_of_issue_number": row["duplicate_of_issue_number"],
                "similarity": round(score, 4),
            }
        )
        if verdict in weighted:
            weighted[verdict] += score

    verdict = max(weighted, key=weighted.get)
    total = sum(weighted.values()) + 1e-9
    confidence = weighted[verdict] / total

    duplicate_of_issue_number = None
    if verdict == "duplicate":
        for match in top_matches:
            if match["verdict"] == "duplicate":
                duplicate_of_issue_number = match["duplicate_of_issue_number"] or match["issue_number"]
                break

    head = top_matches[0]
    return {
        "verdict": verdict,
        "confidence": round(float(confidence), 4),
        "explanation": (
            f"PostgreSQL pg_trgm similarity predicted '{verdict}'. "
            f"Closest issue is #{head['issue_number']} ({head['title']}) with similarity {head['similarity']:.2f}."
        ),
        "duplicate_of_issue_number": duplicate_of_issue_number,
        "top_matches": top_matches,
        "suggestions": build_suggestions(verdict, duplicate_of_issue_number),
        "model_version": "postgresql-pg_trgm-v1",
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(bind=engine)
    if engine.dialect.name == "postgresql":
        db = SessionLocal()
        try:
            db.execute(text("CREATE EXTENSION IF NOT EXISTS pg_trgm"))
            db.commit()
        except Exception:
            db.rollback()
        finally:
            db.close()
        try:
            ensure_retrieval_schema(engine)
        except Exception as e:
            import logging
            logging.getLogger("issue_checker").warning(
                "Retrieval schema migration failed: %s",
                e,
            )
    app.state.index_task = asyncio.create_task(warm_index_background())

    app.state.sync_task = None
    if settings.enable_background_sync:
        app.state.sync_task = asyncio.create_task(periodic_sync_loop(classifier_engine, settings.sync_interval_seconds))
    yield
    app.state.index_task.cancel()
    if app.state.sync_task is not None:
        app.state.sync_task.cancel()


app = FastAPI(title=settings.app_name, lifespan=lifespan)
app.mount("/static", StaticFiles(directory="app/static"), name="static")
templates = Jinja2Templates(directory="app/templates")

class AnalyzeDescriptionRequest(BaseModel):
    description: str
    title: str | None = None
    system_information: str | None = None
    steps_to_reproduce: str | None = None
    expected_behavior: str | None = None
    actual_behavior: str | None = None


def build_issue_text(
    *,
    title: str | None = None,
    description: str | None = None,
    system_information: str | None = None,
    steps_to_reproduce: str | None = None,
    expected_behavior: str | None = None,
    actual_behavior: str | None = None,
) -> str:
    parts = []
    if title:
        parts.append(f"Title:\n{title.strip()}")
    if description:
        parts.append(f"Description:\n{description.strip()}")
    if system_information:
        parts.append(f"System Information:\n{system_information.strip()}")
    if steps_to_reproduce:
        parts.append(f"Steps to Reproduce:\n{steps_to_reproduce.strip()}")
    if expected_behavior:
        parts.append(f"Expected Behavior:\n{expected_behavior.strip()}")
    if actual_behavior:
        parts.append(f"Actual Behavior:\n{actual_behavior.strip()}")
    return "\n\n".join(parts).strip()


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request, "result": None, "form_data": {}})


@app.post("/analyze", response_class=HTMLResponse)
def analyze(
    request: Request,
    title: str = Form(default=""),
    description: str = Form(default=""),
    system_information: str = Form(default=""),
    steps_to_reproduce: str = Form(default=""),
    expected_behavior: str = Form(default=""),
    actual_behavior: str = Form(default=""),
    db: Session = Depends(get_db),
):
    ensure_engine_ready()
    issue_text = build_issue_text(
        title=title,
        description=description,
        system_information=system_information,
        steps_to_reproduce=steps_to_reproduce,
        expected_behavior=expected_behavior,
        actual_behavior=actual_behavior,
    )
    hr = hybrid_retrieve(db, issue_text, top_k=20)
    if hr.candidates:
        combined = candidates_to_baseline_result(hr.candidates)
        combined["retrieval_diagnostics"] = hr.diagnostics
        result = {"combined": combined, "deep_learning": combined, "tfidf": combined}
        result["postgresql_similarity"] = predict_postgresql_similarity(db, issue_text)
    else:
        result = classifier_engine.predict_both(issue_text)
        result["postgresql_similarity"] = predict_postgresql_similarity(db, issue_text)
        combined = result["combined"]
        combined["retrieval_diagnostics"] = {"embeddings_ready": 0, "used_semantic": False, "used_lexical": False}

    for m in combined.get("top_matches") or []:
        issue = db.query(Issue).filter(Issue.number == m.get("issue_number")).first()
        if issue:
            m["verdict_source"] = issue.verdict_source
            m["verdict_reason"] = issue.verdict_reason

    def get_candidate_text(num: int):
        issue = db.query(Issue).filter(Issue.number == num).first()
        if not issue:
            return ("", "")
        return (issue.title or "", f"{issue.title or ''}\n{issue.body or ''}".strip())

    pipeline_result = run_ai_pipeline(issue_text, combined, get_candidate_text)
    if pipeline_result.used_ai:
        baseline_matches = {x["issue_number"]: x for x in (combined.get("top_matches") or [])}
        enriched = []
        for s in pipeline_result.similar_issues:
            rec = dict(s)
            bn = baseline_matches.get(s["issue_number"])
            if bn:
                rec.setdefault("source", bn.get("source"))
                rec.setdefault("score_semantic", bn.get("score_semantic"))
                rec.setdefault("score_lexical", bn.get("score_lexical"))
            enriched.append(rec)
        combined = {
            "verdict": pipeline_result.verdict,
            "confidence": pipeline_result.confidence,
            "explanation": pipeline_result.explanation,
            "duplicate_of_issue_number": pipeline_result.duplicate_target_issue_number,
            "top_matches": enriched,
            "suggestions": pipeline_result.suggestions,
            "model_version": "openai-pipeline-v2",
            "retrieval_diagnostics": combined.get("retrieval_diagnostics"),
            "decision_diagnostics": pipeline_result.decision_diagnostics,
            "top_match_reason": pipeline_result.top_match_reason,
            "invalid_reason": pipeline_result.invalid_reason,
        }
        result["combined"] = combined
        result["pipeline_used"] = True
    else:
        combined.setdefault("decision_diagnostics", {"used_ai": False, "pipeline_version": "baseline"})
        result["pipeline_used"] = False

    db.add(
        InferenceLog(
            input_text=issue_text,
            predicted_verdict=combined["verdict"],
            confidence=combined["confidence"],
            explanation=combined["explanation"],
            duplicate_of_issue_number=combined["duplicate_of_issue_number"],
            suggestions=combined["suggestions"],
            top_matches=combined["top_matches"],
            model_version=combined["model_version"],
        )
    )
    db.commit()

    form_data = {
        "title": title,
        "description": description,
        "system_information": system_information,
        "steps_to_reproduce": steps_to_reproduce,
        "expected_behavior": expected_behavior,
        "actual_behavior": actual_behavior,
    }
    from urllib.parse import quote
    compare_url = None
    compare_url_duplicate = None
    comparison_reason = (pipeline_result.top_match_reason or "") if pipeline_result.used_ai else ""
    if (result.get("combined") or {}).get("top_matches"):
        m = result["combined"]["top_matches"][0]
        compare_url = f"/compare?issue_number={m['issue_number']}&new_text=" + quote((issue_text or "")[:1500])
        if comparison_reason:
            compare_url += "&comparison_reason=" + quote(comparison_reason[:500])
        dup_num = result["combined"].get("duplicate_of_issue_number")
        if dup_num and dup_num != m.get("issue_number"):
            compare_url_duplicate = f"/compare?issue_number={dup_num}&new_text=" + quote((issue_text or "")[:1500])
            if comparison_reason:
                compare_url_duplicate += "&comparison_reason=" + quote(comparison_reason[:500])

    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "result": result,
            "form_data": form_data,
            "issue_text": issue_text,
            "pipeline_result": pipeline_result if pipeline_result.used_ai else None,
            "compare_url": compare_url,
            "compare_url_duplicate": compare_url_duplicate,
            "comparison_reason": comparison_reason,
        },
    )


@app.post("/sync")
def sync_now():
    return JSONResponse(run_sync_once(classifier_engine))


@app.post("/sync/full-range")
def sync_full_range():
    return JSONResponse(run_full_range_sync(classifier_engine))


@app.post("/analyze-description")
def analyze_description(payload: AnalyzeDescriptionRequest, db: Session = Depends(get_db)):
    ensure_engine_ready()
    issue_text = build_issue_text(
        title=payload.title,
        description=payload.description,
        system_information=payload.system_information,
        steps_to_reproduce=payload.steps_to_reproduce,
        expected_behavior=payload.expected_behavior,
        actual_behavior=payload.actual_behavior,
    )
    hr = hybrid_retrieve(db, issue_text, top_k=20)
    if hr.candidates:
        combined = candidates_to_baseline_result(hr.candidates)
        combined["retrieval_diagnostics"] = hr.diagnostics
        result = {"combined": combined, "postgresql_similarity": predict_postgresql_similarity(db, issue_text)}
    else:
        result = classifier_engine.predict_both(issue_text)
        result["postgresql_similarity"] = predict_postgresql_similarity(db, issue_text)
        combined = result["combined"]
        combined["retrieval_diagnostics"] = {"embeddings_ready": 0, "used_semantic": False, "used_lexical": False}

    for m in combined.get("top_matches") or []:
        issue = db.query(Issue).filter(Issue.number == m.get("issue_number")).first()
        if issue:
            m["verdict_source"] = issue.verdict_source
            m["verdict_reason"] = issue.verdict_reason

    def get_candidate_text(num: int):
        issue = db.query(Issue).filter(Issue.number == num).first()
        if not issue:
            return ("", "")
        return (issue.title or "", f"{issue.title or ''}\n{issue.body or ''}".strip())

    pipeline_result = run_ai_pipeline(issue_text, combined, get_candidate_text)
    if pipeline_result.used_ai:
        baseline_matches = {x["issue_number"]: x for x in (combined.get("top_matches") or [])}
        enriched = []
        for s in pipeline_result.similar_issues:
            rec = dict(s)
            bn = baseline_matches.get(s["issue_number"])
            if bn:
                rec.setdefault("source", bn.get("source"))
                rec.setdefault("score_semantic", bn.get("score_semantic"))
                rec.setdefault("score_lexical", bn.get("score_lexical"))
            enriched.append(rec)
        combined = {
            "verdict": pipeline_result.verdict,
            "confidence": pipeline_result.confidence,
            "explanation": pipeline_result.explanation,
            "duplicate_of_issue_number": pipeline_result.duplicate_target_issue_number,
            "top_matches": enriched,
            "suggestions": pipeline_result.suggestions,
            "model_version": "openai-pipeline-v2",
            "retrieval_diagnostics": combined.get("retrieval_diagnostics"),
            "decision_diagnostics": pipeline_result.decision_diagnostics,
            "top_match_reason": pipeline_result.top_match_reason,
            "invalid_reason": pipeline_result.invalid_reason,
        }
        result["combined"] = combined
        result["pipeline_used"] = True
    else:
        combined.setdefault("decision_diagnostics", {"used_ai": False, "pipeline_version": "baseline"})

    db.add(
        InferenceLog(
            input_text=issue_text,
            predicted_verdict=combined["verdict"],
            confidence=combined["confidence"],
            explanation=combined["explanation"],
            duplicate_of_issue_number=combined["duplicate_of_issue_number"],
            suggestions=combined["suggestions"],
            top_matches=combined["top_matches"],
            model_version=combined["model_version"],
        )
    )
    db.commit()
    return result


@app.get("/health")
def health(db: Session = Depends(get_db)):
    issue_count = db.query(Issue).count()
    sync_state = db.query(SyncState).filter(SyncState.source == "github_issues").first()
    total_tokens = db.query(GitHubToken).count()
    active_tokens = db.query(GitHubToken).filter(GitHubToken.is_active.is_(True)).count()
    return {
        "status": "ok",
        "issues": issue_count,
        "model_version": classifier_engine.model_version,
        "indexed_references": len(classifier_engine.reference_issues),
        "token_total": total_tokens,
        "token_active": active_tokens,
        "sync_status": sync_state.status if sync_state else None,
        "last_sync_at": sync_state.last_sync_at.isoformat() if sync_state and sync_state.last_sync_at else None,
        "last_issue_updated_at": (
            sync_state.last_issue_updated_at.isoformat()
            if sync_state and sync_state.last_issue_updated_at
            else None
        ),
        "sync_details": sync_state.details if sync_state else None,
    }


@app.post("/rebuild-index")
def rebuild_index_now():
    ensure_engine_ready()
    if not classifier_engine.reference_issues:
        db = SessionLocal()
        try:
            rebuild_engine_index(db, classifier_engine)
        finally:
            db.close()
    return {
        "status": "ok",
        "model_version": classifier_engine.model_version,
        "indexed_references": len(classifier_engine.reference_issues),
    }


@app.get("/evaluate/similarity")
def evaluate_similarity(limit: int = 1000, min_history: int = 50, db: Session = Depends(get_db)):
    return evaluate_tfidf_vs_postgres(db, limit=limit, min_history=min_history)


# --- Structured API for GUI and integrations ---

class AnalyzeIssueRequest(BaseModel):
    """Body for POST /analyze-issue. Plain text or structured fields."""
    text: str | None = None
    title: str | None = None
    description: str | None = None
    steps_to_reproduce: str | None = None
    expected_behavior: str | None = None
    actual_behavior: str | None = None


@app.post("/analyze-issue")
def analyze_issue(payload: AnalyzeIssueRequest, db: Session = Depends(get_db)):
    """Analyze a new issue report. Returns structured JSON. Uses AI pipeline when OPENAI_API_KEY is set."""
    ensure_engine_ready()
    issue_text = payload.text if payload.text else build_issue_text(
        title=payload.title,
        description=payload.description or "",
        system_information="",
        steps_to_reproduce=payload.steps_to_reproduce,
        expected_behavior=payload.expected_behavior,
        actual_behavior=payload.actual_behavior,
    )
    hr = hybrid_retrieve(db, issue_text, top_k=20)
    if hr.candidates:
        combined = candidates_to_baseline_result(hr.candidates)
        combined["retrieval_diagnostics"] = hr.diagnostics
        result = {"combined": combined}
        pg_result = predict_postgresql_similarity(db, issue_text)
    else:
        result = classifier_engine.predict_both(issue_text)
        pg_result = predict_postgresql_similarity(db, issue_text)
        combined = result["combined"]
        combined["retrieval_diagnostics"] = {"embeddings_ready": 0, "used_semantic": False, "used_lexical": False}

    for m in combined.get("top_matches") or []:
        issue = db.query(Issue).filter(Issue.number == m.get("issue_number")).first()
        if issue:
            m["verdict_source"] = issue.verdict_source
            m["verdict_reason"] = issue.verdict_reason

    def get_candidate_text(num: int):
        issue = db.query(Issue).filter(Issue.number == num).first()
        if not issue:
            return ("", "")
        return (issue.title or "", f"{issue.title or ''}\n{issue.body or ''}".strip())

    pipeline_result = run_ai_pipeline(issue_text, combined, get_candidate_text)
    if pipeline_result.used_ai:
        baseline_matches = {x["issue_number"]: x for x in (combined.get("top_matches") or [])}
        enriched = []
        for s in pipeline_result.similar_issues:
            rec = dict(s)
            bn = baseline_matches.get(s["issue_number"])
            if bn:
                rec.setdefault("source", bn.get("source"))
                rec.setdefault("score_semantic", bn.get("score_semantic"))
                rec.setdefault("score_lexical", bn.get("score_lexical"))
            enriched.append(rec)
        return {
            "verdict": pipeline_result.verdict,
            "confidence": pipeline_result.confidence,
            "explanation": pipeline_result.explanation,
            "duplicate_target_issue_number": pipeline_result.duplicate_target_issue_number,
            "invalid_reason": pipeline_result.invalid_reason,
            "reasoning_summary": pipeline_result.reasoning_summary,
            "suggestions": pipeline_result.suggestions,
            "similar_issues": enriched,
            "retrieval_diagnostics": combined.get("retrieval_diagnostics"),
            "decision_diagnostics": pipeline_result.decision_diagnostics,
            "raw_scores": pipeline_result.raw_scores,
            "used_ai_pipeline": True,
        }
    top_matches = combined.get("top_matches") or []
    return {
        "verdict": combined["verdict"],
        "confidence": combined["confidence"],
        "explanation": combined["explanation"],
        "duplicate_target_issue_number": combined.get("duplicate_of_issue_number"),
        "invalid_reason": combined.get("invalid_reason"),
        "reasoning_summary": combined.get("explanation"),
        "suggestions": combined.get("suggestions") or [],
        "similar_issues": [
            {
                "issue_number": m["issue_number"],
                "title": m.get("title", ""),
                "verdict": m.get("verdict"),
                "similarity": m.get("similarity"),
                "duplicate_of_issue_number": m.get("duplicate_of_issue_number"),
                "source": m.get("source"),
                "score_semantic": m.get("score_semantic"),
                "score_lexical": m.get("score_lexical"),
                "top_match_reason": m.get("top_match_reason"),
            }
            for m in top_matches
        ],
        "retrieval_diagnostics": combined.get("retrieval_diagnostics"),
        "decision_diagnostics": combined.get("decision_diagnostics") or {"used_ai": False, "pipeline_version": "baseline"},
        "raw_scores": {
            "tfidf": result.get("tfidf", {}).get("confidence"),
            "postgresql": pg_result.get("confidence"),
        },
        "used_ai_pipeline": False,
    }


@app.get("/issues/{number}", response_class=JSONResponse)
def get_issue(number: int, db: Session = Depends(get_db)):
    """Return one stored issue by number."""
    issue = db.query(Issue).filter(Issue.number == number).first()
    if not issue:
        return JSONResponse(status_code=404, content={"detail": "Issue not found"})
    return {
        "number": issue.number,
        "title": issue.title,
        "body": issue.body,
        "state": issue.state,
        "verdict": issue.verdict,
        "duplicate_of_issue_number": issue.duplicate_of_issue_number,
        "verdict_source": issue.verdict_source,
        "verdict_reason": issue.verdict_reason,
        "html_url": issue.html_url,
        "created_at": issue.created_at.isoformat() if issue.created_at else None,
        "updated_at": issue.updated_at.isoformat() if issue.updated_at else None,
    }


@app.get("/similar-issues")
def similar_issues(text: str = "", limit: int = 10, db: Session = Depends(get_db)):
    """Return top similar stored issues by text query. Uses TF-IDF + PostgreSQL similarity."""
    ensure_engine_ready()
    if not text.strip():
        return {"similar_issues": [], "message": "Provide ?text= for query."}
    result = classifier_engine.predict(text)
    pg = predict_postgresql_similarity(db, text)
    combined_matches = result.get("top_matches") or []
    return {
        "similar_issues": [
            {
                "issue_number": m["issue_number"],
                "title": m.get("title", ""),
                "verdict": m.get("verdict"),
                "similarity": m.get("similarity"),
            }
            for m in combined_matches[:limit]
        ],
        "verdict": result.get("verdict"),
        "confidence": result.get("confidence"),
    }


@app.get("/sync-status")
def sync_status(db: Session = Depends(get_db)):
    """Sync and index status for admin/debug."""
    from sqlalchemy import func

    sync_state = db.query(SyncState).filter(SyncState.source == "github_issues").first()
    issue_count = db.query(Issue).count()
    labeled = db.query(Issue).filter(Issue.verdict.in_(["valid", "invalid", "duplicate"])).count()
    by_verdict = (
        db.query(Issue.verdict, func.count(Issue.id))
        .filter(Issue.verdict.in_(["valid", "invalid", "duplicate"]))
        .group_by(Issue.verdict)
        .all()
    )
    comments_total = (db.query(func.coalesce(func.sum(Issue.comments_count), 0)).scalar() or 0)
    status_signals_count = db.query(IssueStatusSignal).count()
    signals_sample = (
        db.query(IssueStatusSignal, Issue.number)
        .join(Issue, IssueStatusSignal.issue_id == Issue.id)
        .order_by(IssueStatusSignal.id.desc())
        .limit(10)
        .all()
    )
    status_signals_sample = [
        {
            "issue_number": num,
            "source": s.source,
            "signal_type": s.signal_type,
            "canonical_issue_number": s.canonical_issue_number,
            "evidence_snippet": (lambda t: t[:200] + ("..." if len(t) > 200 else ""))(s.evidence_snippet or ""),
        }
        for s, num in signals_sample
    ]
    retrieval_embeddings_ready = 0
    retrieval_fts_indexed = 0
    try:
        retrieval_embeddings_ready = db.execute(
            text("SELECT count(*) FROM issues WHERE embedding IS NOT NULL AND verdict IN ('duplicate','invalid','valid')")
        ).scalar() or 0
        retrieval_fts_indexed = db.execute(
            text("SELECT count(*) FROM issues WHERE fts_doc IS NOT NULL AND verdict IN ('duplicate','invalid','valid')")
        ).scalar() or 0
    except Exception:
        pass

    return {
        "last_sync_at": sync_state.last_sync_at.isoformat() if sync_state and sync_state.last_sync_at else None,
        "last_issue_updated_at": sync_state.last_issue_updated_at.isoformat() if sync_state and sync_state.last_issue_updated_at else None,
        "sync_status": sync_state.status if sync_state else None,
        "sync_details": sync_state.details if sync_state else None,
        "issues_stored": issue_count,
        "comments_stored": int(comments_total),
        "issues_with_verdict": labeled,
        "by_verdict": dict(by_verdict),
        "indexed_references": len(classifier_engine.reference_issues),
        "model_version": classifier_engine.model_version,
        "status_signals_count": status_signals_count,
        "status_signals_sample": status_signals_sample,
        "retrieval_embeddings_ready": retrieval_embeddings_ready,
        "retrieval_fts_indexed": retrieval_fts_indexed,
    }


@app.post("/rebuild-embeddings")
def rebuild_embeddings(db: Session = Depends(get_db)):
    """Refresh DB embeddings for issues with NULL embedding, then rebuild in-memory index."""
    out = refresh_embeddings_incremental(db, limit=None)
    ensure_engine_ready()
    return {
        "status": "ok",
        "embeddings_updated": out["updated"],
        "embedding_model": out["model"],
        "indexed_references": len(classifier_engine.reference_issues),
    }


@app.get("/admin", response_class=HTMLResponse)
def admin_page(request: Request, db: Session = Depends(get_db)):
    """Admin/debug page: sync status, issue counts, verdict breakdown, model status."""
    status = sync_status(db)
    return templates.TemplateResponse(
        "admin.html",
        {"request": request, "status": status},
    )


@app.post("/admin/backfill-verdicts")
def admin_backfill_verdicts(db: Session = Depends(get_db)):
    """Re-derive verdicts and status signals from stored comments/events. No GitHub fetch."""
    result = backfill_verdicts_from_stored_comments(db, engine=classifier_engine)
    return JSONResponse(result)


@app.post("/admin/backfill-fts")
def admin_backfill_fts(db: Session = Depends(get_db)):
    """Backfill fts_doc for all issues where fts_doc IS NULL (no GitHub fetch)."""
    try:
        r = db.execute(
            text("""
                UPDATE issues
                SET fts_doc = to_tsvector('english', coalesce(title,'') || ' ' || coalesce(body,''))
                WHERE fts_doc IS NULL AND (title IS NOT NULL OR body IS NOT NULL)
            """)
        )
        db.commit()
        return JSONResponse({"status": "ok", "updated": r.rowcount})
    except Exception as e:
        db.rollback()
        return JSONResponse({"status": "error", "error": str(e)}, status_code=500)


@app.get("/compare", response_class=HTMLResponse)
def compare_page(
    request: Request,
    issue_number: int,
    new_text: str = "",
    comparison_reason: str = "",
    db: Session = Depends(get_db),
):
    """Comparison view: new issue text on the left, stored issue #N on the right. Optional comparison_reason (why similar/different)."""
    issue = db.query(Issue).filter(Issue.number == issue_number).first()
    if not issue:
        return HTMLResponse(
            "<h1>Issue not found</h1><p>No stored issue with that number.</p><a href='/'>Back</a>",
            status_code=404,
        )
    stored_title = issue.title or ""
    stored_body = issue.body or ""
    stored_text = f"{stored_title}\n\n{stored_body}".strip()
    repo_url = f"https://github.com/{settings.github_owner}/{settings.github_repo}/issues/{issue_number}"
    return templates.TemplateResponse(
        "compare.html",
        {
            "request": request,
            "new_text": new_text,
            "issue_number": issue_number,
            "stored_title": stored_title,
            "stored_body": stored_body,
            "stored_text": stored_text,
            "verdict": issue.verdict,
            "duplicate_of": issue.duplicate_of_issue_number,
            "verdict_reason": issue.verdict_reason,
            "html_url": issue.html_url or repo_url,
            "comparison_reason": comparison_reason,
        },
    )


@app.get("/evaluation", response_class=HTMLResponse)
def evaluation_page(request: Request, db: Session = Depends(get_db)):
    """Evaluation dashboard: TF-IDF vs PostgreSQL accuracy, duplicate hit rate, etc."""
    try:
        report = evaluate_tfidf_vs_postgres(db, limit=500, min_history=30)
    except Exception as e:
        report = {"status": "error", "error": str(e)}
    return templates.TemplateResponse(
        "evaluation.html",
        {"request": request, "report": report},
    )
