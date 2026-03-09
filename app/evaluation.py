from __future__ import annotations

from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sqlalchemy import text
from sqlalchemy.orm import Session


@dataclass
class EvalIssue:
    number: int
    title: str
    body: str
    verdict: str
    duplicate_of_issue_number: int | None

    @property
    def full_text(self) -> str:
        return f"{self.title or ''}\n{self.body or ''}".strip()


def _predict_from_scored_matches(top_matches: list[dict]) -> tuple[str, float, int | None]:
    if not top_matches:
        return "unknown", 0.0, None

    weighted = {"duplicate": 0.0, "invalid": 0.0, "valid": 0.0}
    for m in top_matches:
        if m["verdict"] in weighted:
            weighted[m["verdict"]] += max(float(m["similarity"]), 0.0)

    verdict = max(weighted, key=weighted.get)
    total = sum(weighted.values()) + 1e-9
    confidence = weighted[verdict] / total

    duplicate_ref = None
    if verdict == "duplicate":
        for m in top_matches:
            if m["verdict"] == "duplicate":
                duplicate_ref = m.get("duplicate_of_issue_number") or m.get("issue_number")
                break
    return verdict, round(float(confidence), 4), duplicate_ref


def _tfidf_predict(issue: EvalIssue, candidates: list[EvalIssue], top_k: int = 5) -> dict:
    if not candidates:
        return {"verdict": "unknown", "confidence": 0.0, "duplicate_of_issue_number": None}

    corpus = [c.full_text for c in candidates]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, stop_words="english")
    X = vectorizer.fit_transform(corpus)
    q = vectorizer.transform([issue.full_text])
    sims = cosine_similarity(q, X)[0]
    rank = sims.argsort()[::-1][:top_k]

    matches = []
    for idx in rank:
        c = candidates[idx]
        matches.append(
            {
                "issue_number": c.number,
                "verdict": c.verdict,
                "duplicate_of_issue_number": c.duplicate_of_issue_number,
                "similarity": float(sims[idx]),
            }
        )

    verdict, confidence, dup_ref = _predict_from_scored_matches(matches)
    return {"verdict": verdict, "confidence": confidence, "duplicate_of_issue_number": dup_ref}


def _postgres_predict(db: Session, issue: EvalIssue, top_k: int = 5) -> dict:
    rows = db.execute(
        text(
            """
            SELECT
                number,
                verdict,
                duplicate_of_issue_number,
                similarity(
                    lower(coalesce(title, '') || ' ' || coalesce(body, '')),
                    lower(:query_text)
                ) AS score
            FROM issues
            WHERE verdict IN ('duplicate', 'invalid', 'valid')
              AND number < :issue_number
            ORDER BY score DESC
            LIMIT :top_k
            """
        ),
        {"query_text": issue.full_text, "issue_number": issue.number, "top_k": top_k},
    ).mappings().all()

    matches = []
    for row in rows:
        matches.append(
            {
                "issue_number": row["number"],
                "verdict": row["verdict"],
                "duplicate_of_issue_number": row["duplicate_of_issue_number"],
                "similarity": float(row["score"] or 0.0),
            }
        )
    verdict, confidence, dup_ref = _predict_from_scored_matches(matches)
    return {"verdict": verdict, "confidence": confidence, "duplicate_of_issue_number": dup_ref}


def evaluate_tfidf_vs_postgres(
    db: Session,
    *,
    min_history: int = 50,
    limit: int | None = 1000,
) -> dict:
    rows = db.execute(
        text(
            """
            SELECT number, title, body, verdict, duplicate_of_issue_number
            FROM issues
            WHERE verdict IN ('duplicate', 'invalid', 'valid')
            ORDER BY number ASC
            """
        )
    ).mappings().all()

    issues = [
        EvalIssue(
            number=int(r["number"]),
            title=(r["title"] or ""),
            body=(r["body"] or ""),
            verdict=(r["verdict"] or "unknown"),
            duplicate_of_issue_number=r["duplicate_of_issue_number"],
        )
        for r in rows
    ]
    if limit is not None and limit > 0:
        issues = issues[:limit]

    if len(issues) <= min_history:
        return {
            "status": "error",
            "error": f"Not enough labeled issues for evaluation. need > {min_history}, got {len(issues)}",
        }

    stats = {
        "tfidf": {"correct": 0, "duplicate_ref_hit": 0},
        "postgresql_similarity": {"correct": 0, "duplicate_ref_hit": 0},
    }

    evaluated = 0
    duplicate_with_ref = 0

    for idx in range(min_history, len(issues)):
        target = issues[idx]
        candidates = issues[:idx]  # Only lower issue numbers are visible during evaluation.

        tfidf_pred = _tfidf_predict(target, candidates)
        pg_pred = _postgres_predict(db, target)

        if tfidf_pred["verdict"] == target.verdict:
            stats["tfidf"]["correct"] += 1
        if pg_pred["verdict"] == target.verdict:
            stats["postgresql_similarity"]["correct"] += 1

        if target.verdict == "duplicate" and target.duplicate_of_issue_number:
            duplicate_with_ref += 1
            if tfidf_pred["duplicate_of_issue_number"] == target.duplicate_of_issue_number:
                stats["tfidf"]["duplicate_ref_hit"] += 1
            if pg_pred["duplicate_of_issue_number"] == target.duplicate_of_issue_number:
                stats["postgresql_similarity"]["duplicate_ref_hit"] += 1

        evaluated += 1

    return {
        "status": "ok",
        "evaluated_issues": evaluated,
        "min_history": min_history,
        "dataset_size": len(issues),
        "duplicate_cases_with_reference": duplicate_with_ref,
        "tfidf": {
            "accuracy": round(stats["tfidf"]["correct"] / max(evaluated, 1), 4),
            "correct": stats["tfidf"]["correct"],
            "duplicate_reference_hit_rate": (
                round(stats["tfidf"]["duplicate_ref_hit"] / duplicate_with_ref, 4) if duplicate_with_ref else 0.0
            ),
            "duplicate_reference_hit": stats["tfidf"]["duplicate_ref_hit"],
        },
        "postgresql_similarity": {
            "accuracy": round(stats["postgresql_similarity"]["correct"] / max(evaluated, 1), 4),
            "correct": stats["postgresql_similarity"]["correct"],
            "duplicate_reference_hit_rate": (
                round(stats["postgresql_similarity"]["duplicate_ref_hit"] / duplicate_with_ref, 4)
                if duplicate_with_ref
                else 0.0
            ),
            "duplicate_reference_hit": stats["postgresql_similarity"]["duplicate_ref_hit"],
        },
    }
