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
from .config import settings
from .database import Base, SessionLocal, engine, get_db
from .evaluation import evaluate_tfidf_vs_postgres
from .models import GitHubToken, InferenceLog, Issue, SyncState
from .sync_service import periodic_sync_loop, rebuild_engine_index, run_full_range_sync, run_sync_once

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
    result = classifier_engine.predict_both(issue_text)
    result["postgresql_similarity"] = predict_postgresql_similarity(db, issue_text)
    combined = result["combined"]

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
    return templates.TemplateResponse("index.html", {"request": request, "result": result, "form_data": form_data})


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
    result = classifier_engine.predict_both(issue_text)
    result["postgresql_similarity"] = predict_postgresql_similarity(db, issue_text)
    combined = result["combined"]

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
