"""
PostgreSQL-centric hybrid retrieval: semantic (pgvector) + lexical (FTS).
Candidate merge and deduplication; diagnostics for admin/debug.
"""
from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import bindparam, text
from sqlalchemy.orm import Session

from .config import settings
from .models import Issue

# Weights for combined score (normalized semantic + lexical).
W_SEMANTIC = 0.6
W_LEXICAL = 0.4
TOP_K_SEMANTIC = 20
TOP_K_LEXICAL = 20
TOP_K_MERGED = 20

VERDICT_FILTER = ("duplicate", "invalid", "valid")


@dataclass
class RetrievalCandidate:
    issue_number: int
    title: str
    verdict: str
    duplicate_of_issue_number: int | None
    similarity: float  # combined score for downstream
    score_semantic: float
    score_lexical: float
    source: str  # "semantic" | "lexical" | "both"


@dataclass
class HybridRetrievalResult:
    candidates: list[RetrievalCandidate]
    diagnostics: dict


def get_embedding(text: str) -> list[float] | None:
    """Produce embedding for query/indexing. OpenAI if key set else SentenceTransformer. Returns None on failure."""
    if not (text or "").strip():
        return None
    if settings.openai_api_key.strip():
        try:
            from openai import OpenAI
            client = OpenAI(api_key=settings.openai_api_key)
            resp = client.embeddings.create(
                model=settings.openai_embedding_model,
                input=text.strip()[:8192],
            )
            vec = resp.data[0].embedding
            # Normalize for cosine similarity
            import math
            norm = math.sqrt(sum(x * x for x in vec)) or 1e-12
            return [x / norm for x in vec]
        except Exception:
            return None
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)
        arr = model.encode([text.strip()[:8192]], normalize_embeddings=True)
        return arr[0].tolist()
    except Exception:
        return None


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(x * x for x in b) ** 0.5
    if na * nb == 0:
        return 0.0
    return dot / (na * nb)


def semantic_search(db: Session, query_embedding: list[float], top_k: int = TOP_K_SEMANTIC) -> list[dict]:
    """Return list of {id, number, title, verdict, duplicate_of_issue_number, score_semantic}. Uses JSONB embedding column (no pgvector)."""
    if not query_embedding:
        return []
    try:
        stmt = text("""
            SELECT id, number, title, verdict, duplicate_of_issue_number, embedding
            FROM issues
            WHERE embedding IS NOT NULL AND verdict IN :verdicts
        """).bindparams(bindparam("verdicts", expanding=True))
        rows = db.execute(stmt, {"verdicts": list(VERDICT_FILTER)}).mappings().all()
    except Exception:
        return []
    scored = []
    for r in rows:
        emb = r.get("embedding")
        if isinstance(emb, list) and len(emb) == len(query_embedding):
            score = _cosine_similarity(query_embedding, emb)
        else:
            continue
        scored.append({
            "id": r["id"],
            "number": r["number"],
            "title": r["title"] or "",
            "verdict": r["verdict"],
            "duplicate_of_issue_number": r["duplicate_of_issue_number"],
            "score_semantic": max(0.0, min(1.0, score)),
            "source": "semantic",
        })
    scored.sort(key=lambda x: x["score_semantic"], reverse=True)
    return scored[:top_k]


def lexical_search(db: Session, query_text: str, top_k: int = TOP_K_LEXICAL) -> list[dict]:
    """Full-text search over title/body. Uses fts_doc when set else to_tsvector on the fly."""
    if not (query_text or "").strip():
        return []
    q = (query_text or "").strip()[:2000]
    try:
        stmt = text("""
            SELECT id, number, title, verdict, duplicate_of_issue_number,
                   ts_rank_cd(
                       coalesce(fts_doc, to_tsvector('english', coalesce(title,'') || ' ' || coalesce(body,''))),
                       plainto_tsquery('english', :q)
                   ) AS rank
            FROM issues
            WHERE verdict IN :verdicts
              AND (
                (fts_doc IS NOT NULL AND fts_doc @@ plainto_tsquery('english', :q))
                OR (fts_doc IS NULL AND to_tsvector('english', coalesce(title,'') || ' ' || coalesce(body,'')) @@ plainto_tsquery('english', :q))
              )
            ORDER BY rank DESC
            LIMIT :k
        """).bindparams(bindparam("verdicts", expanding=True))
        rows = db.execute(stmt, {"q": q, "verdicts": list(VERDICT_FILTER), "k": top_k}).mappings().all()
    except Exception:
        return []
    if not rows:
        return []
    max_rank = max(float(r["rank"] or 0) for r in rows) or 1e-9
    return [
        {
            "id": r["id"],
            "number": r["number"],
            "title": r["title"] or "",
            "verdict": r["verdict"],
            "duplicate_of_issue_number": r["duplicate_of_issue_number"],
            "score_lexical": float(r["rank"] or 0) / max_rank,
            "source": "lexical",
        }
        for r in rows
    ]


def merge_candidates(
    semantic: list[dict],
    lexical: list[dict],
    w_semantic: float = W_SEMANTIC,
    w_lexical: float = W_LEXICAL,
    top_k: int = TOP_K_MERGED,
) -> list[RetrievalCandidate]:
    """Deduplicate by issue id/number, normalize scores, combine, sort, return top_k."""
    by_id: dict[int, dict] = {}
    for s in semantic:
        by_id[s["id"]] = {
            "id": s["id"],
            "number": s["number"],
            "title": s["title"],
            "verdict": s["verdict"],
            "duplicate_of_issue_number": s["duplicate_of_issue_number"],
            "score_semantic": s.get("score_semantic", 0.0),
            "score_lexical": 0.0,
            "sources": ["semantic"],
        }
    for L in lexical:
        bid = L["id"]
        if bid in by_id:
            by_id[bid]["score_lexical"] = L.get("score_lexical", 0.0)
            if "lexical" not in by_id[bid]["sources"]:
                by_id[bid]["sources"].append("lexical")
        else:
            by_id[bid] = {
                "id": L["id"],
                "number": L["number"],
                "title": L["title"],
                "verdict": L["verdict"],
                "duplicate_of_issue_number": L["duplicate_of_issue_number"],
                "score_semantic": 0.0,
                "score_lexical": L.get("score_lexical", 0.0),
                "sources": ["lexical"],
            }
    max_s = max((x["score_semantic"] for x in by_id.values()), default=1e-9)
    max_l = max((x["score_lexical"] for x in by_id.values()), default=1e-9)
    merged = []
    for v in by_id.values():
        ns = v["score_semantic"] / max_s
        nl = v["score_lexical"] / max_l
        combined = w_semantic * ns + w_lexical * nl
        source = "both" if "lexical" in v["sources"] and "semantic" in v["sources"] else (
            "lexical" if "lexical" in v["sources"] else "semantic"
        )
        merged.append(
            RetrievalCandidate(
                issue_number=v["number"],
                title=v["title"],
                verdict=v["verdict"],
                duplicate_of_issue_number=v["duplicate_of_issue_number"],
                similarity=round(combined, 4),
                score_semantic=round(v["score_semantic"], 4),
                score_lexical=round(v["score_lexical"], 4),
                source=source,
            )
        )
    merged.sort(key=lambda c: c.similarity, reverse=True)
    return merged[:top_k]


def hybrid_retrieve(
    db: Session,
    query_text: str,
    top_k: int = TOP_K_MERGED,
) -> HybridRetrievalResult:
    """
    Run semantic + lexical retrieval, merge and dedupe, return ranked candidates and diagnostics.
    """
    diagnostics: dict = {
        "embeddings_ready": 0,
        "semantic_count": 0,
        "lexical_count": 0,
        "merged_count": 0,
        "used_semantic": False,
        "used_lexical": False,
    }
    try:
        stmt = text("SELECT count(*) FROM issues WHERE embedding IS NOT NULL AND verdict IN :v").bindparams(bindparam("v", expanding=True))
        diagnostics["embeddings_ready"] = db.execute(stmt, {"v": list(VERDICT_FILTER)}).scalar() or 0
    except Exception:
        pass

    query_embedding = get_embedding(query_text)
    semantic = semantic_search(db, query_embedding or [], top_k=TOP_K_SEMANTIC) if query_embedding else []
    lexical = lexical_search(db, query_text, top_k=TOP_K_LEXICAL)

    diagnostics["semantic_count"] = len(semantic)
    diagnostics["lexical_count"] = len(lexical)
    diagnostics["used_semantic"] = len(semantic) > 0
    diagnostics["used_lexical"] = len(lexical) > 0

    candidates = merge_candidates(semantic, lexical, top_k=top_k)
    diagnostics["merged_count"] = len(candidates)

    return HybridRetrievalResult(candidates=candidates, diagnostics=diagnostics)


def candidates_to_baseline_result(candidates: list[RetrievalCandidate]) -> dict:
    """Build the same shape as ai_engine 'combined' for run_ai_pipeline: verdict, confidence, top_matches, etc."""
    if not candidates:
        return {
            "verdict": "unknown",
            "confidence": 0.0,
            "explanation": "No retrieval candidates.",
            "duplicate_of_issue_number": None,
            "top_matches": [],
            "suggestions": ["Run sync and refresh embeddings."],
            "model_version": "hybrid-pg-v1",
            "retrieval_diagnostics": {},
            "retrieval_candidates": [],
        }
    weighted = {"duplicate": 0.0, "invalid": 0.0, "valid": 0.0}
    for c in candidates:
        if c.verdict in weighted:
            weighted[c.verdict] += c.similarity
    verdict = max(weighted, key=weighted.get)
    total = sum(weighted.values()) + 1e-9
    confidence = weighted[verdict] / total
    dup_target = None
    if verdict == "duplicate":
        for c in candidates:
            if c.verdict == "duplicate":
                dup_target = c.duplicate_of_issue_number or c.issue_number
                break
    top_matches = [
        {
            "issue_number": c.issue_number,
            "title": c.title,
            "verdict": c.verdict,
            "duplicate_of_issue_number": c.duplicate_of_issue_number,
            "similarity": c.similarity,
            "score_semantic": c.score_semantic,
            "score_lexical": c.score_lexical,
            "source": c.source,
        }
        for c in candidates
    ]
    head = candidates[0]
    explanation = (
        f"Hybrid retrieval: top match #{head.issue_number} ({head.title}) "
        f"with combined score {head.similarity:.2f} (semantic={head.score_semantic:.2f}, lexical={head.score_lexical:.2f})."
    )
    if verdict == "duplicate":
        suggestions = [
            f"Review and reference existing issue #{dup_target} before opening a new report." if dup_target else "Check closest existing issue before filing.",
            "Add reproduction differences if your case is not exactly the same.",
        ]
    elif verdict == "invalid":
        suggestions = [
            "Include clear reproduction steps with expected vs actual behavior.",
            "Attach logs/screenshots and environment details to make the report actionable.",
        ]
    elif verdict == "valid":
        suggestions = ["Issue appears actionable; include minimal reproduction and logs for faster triage."]
    else:
        suggestions = ["Insufficient confidence; manually review similar issues."]
    return {
        "verdict": verdict,
        "confidence": round(float(confidence), 4),
        "explanation": explanation,
        "duplicate_of_issue_number": dup_target,
        "top_matches": top_matches,
        "suggestions": suggestions,
        "model_version": "hybrid-pg-v1",
        "retrieval_diagnostics": {},
        "retrieval_candidates": top_matches,
    }


def issue_text_for_embedding(issue: Issue) -> str:
    """Same representation as sync_service rebuild_engine_index: title + body + label names."""
    label_names = " ".join(
        (l.get("name") or "") for l in (issue.labels or []) if isinstance(l, dict)
    ).strip()
    return "\n".join(
        x for x in [issue.title or "", issue.body or "", label_names] if x
    ).strip()


def update_fts_doc_for_issue(db: Session, issue_id: int) -> None:
    """Set fts_doc from title/body for one issue."""
    db.execute(
        text("""
            UPDATE issues
            SET fts_doc = to_tsvector('english', coalesce(title,'') || ' ' || coalesce(body,''))
            WHERE id = :id
        """),
        {"id": issue_id},
    )


def refresh_embeddings_incremental(db: Session, limit: int | None = 100) -> dict:
    """
    Compute and store embeddings for issues where embedding IS NULL or embedding_model != current.
    Requires OpenAI (DB column is 1536-dim). No GitHub fetch. Returns {updated: int, model: str}.
    """
    if not settings.openai_api_key.strip():
        return {"updated": 0, "model": "openai-required-for-db-embeddings"}
    current_model = settings.openai_embedding_model
    q = (
        db.query(Issue)
        .filter(Issue.verdict.in_(VERDICT_FILTER))
        .filter(
            (Issue.embedding.is_(None)) | (Issue.embedding_model != current_model)
        )
    )
    if limit is not None:
        q = q.limit(limit)
    issues = q.all()
    updated = 0
    batch_size = 32
    for i in range(0, len(issues), batch_size):
        batch = issues[i : i + batch_size]
        texts = [issue_text_for_embedding(iss) for iss in batch]
        if not texts:
            continue
        vecs = []
        for t in texts:
            emb = get_embedding(t) if t else None
            vecs.append(emb)
        for iss, vec in zip(batch, vecs):
            if vec is None:
                continue
            iss.embedding = vec
            iss.embedding_model = current_model
            updated += 1
        db.flush()
    db.commit()
    return {"updated": updated, "model": current_model}
