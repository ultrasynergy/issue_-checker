"""
AI pipeline: retrieval → rerank → structured classification.
Uses OpenAI for reranking and final verdict when OPENAI_API_KEY is set;
falls back to baseline (TF-IDF + pg + weighted vote) otherwise.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable

from .config import settings


@dataclass
class Candidate:
    issue_number: int
    title: str
    text: str
    verdict: str
    duplicate_of_issue_number: int | None
    similarity: float
    verdict_source: str | None = None
    verdict_reason: str | None = None


@dataclass
class PipelineResult:
    verdict: str
    confidence: float
    explanation: str
    duplicate_target_issue_number: int | None
    similar_issues: list[dict]
    suggestions: list[str]
    reasoning_summary: str
    raw_scores: dict[str, Any]
    used_ai: bool = False
    invalid_reason: str | None = None
    top_match_reason: str | None = None
    decision_diagnostics: dict | None = None


def _truncate(s: str, max_len: int = 600) -> str:
    s = (s or "").strip()
    return s[:max_len] + "..." if len(s) > max_len else s


def _build_candidates_prompt(new_issue: str, candidates: list[Candidate], top_k: int = 10) -> str:
    parts = [
        "You are comparing a new issue report against known historical issues to detect duplicates, invalid reports, or valid/unique issues.",
        "Consider: component/panel/feature similarity, user action similarity, expected vs actual behavior, steps to reproduce overlap.",
        "When wording differs but the underlying bug is the same, treat as duplicate. When wording is similar but the issue is different, do not treat as duplicate.",
        "When a historical issue has maintainer-derived disposition (verdict_source, verdict_reason) or a canonical duplicate_of number, prefer that as evidence.",
        "",
        "## New issue report",
        new_issue[:3000],
        "",
        "## Top similar historical issues (from retrieval)",
    ]
    for i, c in enumerate(candidates[:top_k], 1):
        line = f"### #{c.issue_number} (verdict: {c.verdict}"
        if c.duplicate_of_issue_number:
            line += f", canonical duplicate of #{c.duplicate_of_issue_number}"
        line += ")"
        parts.append(line)
        if c.verdict_source or c.verdict_reason:
            parts.append(f"Disposition: source={c.verdict_source or 'unknown'}, reason={_truncate(c.verdict_reason or '', 150)}")
        parts.append(f"Title: {c.title[:200]}")
        parts.append(f"Body snippet: {_truncate(c.text, 400)}")
        parts.append("")
    return "\n".join(parts)


def rerank_with_openai(new_issue: str, candidates: list[Candidate], top_k: int = 10) -> list[Candidate]:
    """Use OpenAI to reorder candidates by relevance (same root cause / duplicate vs not)."""
    if not settings.openai_api_key or not candidates:
        return candidates[:top_k]
    try:
        from openai import OpenAI
        client = OpenAI(api_key=settings.openai_api_key)
        prompt = _build_candidates_prompt(new_issue, candidates, top_k=min(15, len(candidates)))
        prompt += "\n\nList the issue numbers in order of relevance (most likely duplicate/same issue first). Reply with a JSON array of issue numbers, e.g. [123, 456, 789]."
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
        )
        content = (resp.choices[0].message.content or "").strip()
        # Parse JSON array of numbers
        numbers = []
        for m in re.finditer(r"\[[\d,\s]+\]", content):
            try:
                numbers = json.loads(m.group())
                break
            except json.JSONDecodeError:
                continue
        if not numbers:
            return candidates[:top_k]
        by_number = {c.issue_number: c for c in candidates}
        ordered = [by_number[n] for n in numbers if n in by_number]
        ordered += [c for c in candidates if c not in ordered]
        return ordered[:top_k]
    except Exception:
        return candidates[:top_k]


def classify_with_openai(
    new_issue: str,
    candidates: list[Candidate],
) -> PipelineResult | None:
    """Structured classification: duplicate / invalid / likely_valid, explanation, confidence, duplicate target."""
    if not settings.openai_api_key or not candidates:
        return None
    try:
        from openai import OpenAI
        client = OpenAI(api_key=settings.openai_api_key)
        prompt = _build_candidates_prompt(new_issue, candidates, top_k=8)
        prompt += """

Based on the new issue and the similar historical issues above, respond with exactly one JSON object (no markdown) with these keys:
- "verdict": one of "duplicate", "invalid", "likely_valid"
- "duplicate_target_issue_number": number or null (if verdict is duplicate, prefer the canonical issue number from a candidate that has "canonical duplicate of #N" when the new issue is the same bug; otherwise the most likely duplicate issue number)
- "explanation": 1-3 sentences summarizing why this verdict
- "confidence": number between 0 and 1
- "suggestions": array of 1-3 short strings (rewrite tips or next actions to improve the report)
- "invalid_reason": string or null (if verdict is invalid, brief reason e.g. not reproducible, won't fix)
- "top_match_reason": 1-2 sentences on why the top similar issue matches or differs (component/action/behavior overlap or difference)
"""
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
        )
        content = (resp.choices[0].message.content or "").strip()
        # Strip markdown code block if present
        if "```" in content:
            content = re.sub(r"^```\w*\n?", "", content)
            content = re.sub(r"\n?```\s*$", "", content)
        data = json.loads(content)
        verdict = (data.get("verdict") or "unknown").lower()
        if verdict not in ("duplicate", "invalid", "likely_valid"):
            verdict = "likely_valid"
        dup_target = data.get("duplicate_target_issue_number")
        if dup_target is not None:
            dup_target = int(dup_target)
        # Prefer canonical duplicate from candidate evidence when verdict is duplicate
        duplicate_target_from_evidence = False
        comment_evidence_used = any(c.verdict_source or c.verdict_reason for c in candidates[:10])
        if verdict == "duplicate" and candidates:
            # If model didn't set target, or we want to prefer stored canonical, use first candidate with duplicate_of
            for c in candidates[:5]:
                if c.duplicate_of_issue_number is not None:
                    if dup_target is None:
                        dup_target = c.duplicate_of_issue_number
                        duplicate_target_from_evidence = True
                    elif dup_target == c.duplicate_of_issue_number:
                        duplicate_target_from_evidence = True
                    break
            if dup_target is None:
                dup_target = candidates[0].duplicate_of_issue_number or candidates[0].issue_number
        confidence = float(data.get("confidence", 0.5))
        confidence = max(0.0, min(1.0, confidence))
        top_match_reason = data.get("top_match_reason")
        if top_match_reason is not None:
            top_match_reason = str(top_match_reason).strip() or None
        similar = []
        for i, c in enumerate(candidates[:10]):
            rec = {
                "issue_number": c.issue_number,
                "title": c.title,
                "verdict": c.verdict,
                "similarity": c.similarity,
                "duplicate_of_issue_number": c.duplicate_of_issue_number,
            }
            if i == 0 and top_match_reason:
                rec["top_match_reason"] = top_match_reason
            similar.append(rec)
        decision_diagnostics = {
            "used_ai": True,
            "pipeline_version": "openai-pipeline-v2",
            "duplicate_target_from_evidence": duplicate_target_from_evidence,
            "comment_evidence_used": comment_evidence_used,
            "top_match_reason": top_match_reason,
        }
        return PipelineResult(
            verdict=verdict,
            confidence=confidence,
            explanation=str(data.get("explanation", "")),
            duplicate_target_issue_number=dup_target,
            similar_issues=similar,
            suggestions=list(data.get("suggestions") or []),
            reasoning_summary=str(data.get("explanation", "")),
            raw_scores={"openai_classifier": confidence},
            used_ai=True,
            invalid_reason=data.get("invalid_reason"),
            top_match_reason=top_match_reason,
            decision_diagnostics=decision_diagnostics,
        )
    except Exception:
        return None


def run_ai_pipeline(
    issue_text: str,
    baseline_result: dict,
    get_candidate_text: Callable[[int], tuple[str, str]] | None,
) -> PipelineResult:
    """
    Run retrieval (reuse baseline top_matches), optional rerank, then OpenAI classification.
    get_candidate_text(issue_number) -> (title, full_text) for each candidate.
    """
    raw_matches = baseline_result.get("top_matches") or []
    if not raw_matches:
        return PipelineResult(
            verdict=baseline_result.get("verdict", "unknown"),
            confidence=float(baseline_result.get("confidence", 0)),
            explanation=baseline_result.get("explanation", ""),
            duplicate_target_issue_number=baseline_result.get("duplicate_of_issue_number"),
            similar_issues=[],
            suggestions=baseline_result.get("suggestions") or [],
            reasoning_summary=baseline_result.get("explanation", ""),
            raw_scores={},
            used_ai=False,
            decision_diagnostics={"used_ai": False, "pipeline_version": "baseline"},
        )
    candidates = []
    for m in raw_matches[:15]:
        num = m.get("issue_number")
        title = m.get("title") or ""
        text = title
        if get_candidate_text and num:
            try:
                _title, _text = get_candidate_text(num)
                if _text:
                    text = _text
                if _title:
                    title = _title
            except Exception:
                pass
        candidates.append(
            Candidate(
                issue_number=num,
                title=title,
                text=text,
                verdict=m.get("verdict") or "unknown",
                duplicate_of_issue_number=m.get("duplicate_of_issue_number"),
                similarity=float(m.get("similarity", 0)),
                verdict_source=m.get("verdict_source"),
                verdict_reason=m.get("verdict_reason"),
            )
        )
    if settings.openai_api_key:
        reranked = rerank_with_openai(issue_text, candidates, top_k=10)
        ai_result = classify_with_openai(issue_text, reranked)
        if ai_result is not None:
            # Preserve top_match_reason on first similar issue
            ai_result.similar_issues = []
            for i, c in enumerate(reranked[:10]):
                rec = {
                    "issue_number": c.issue_number,
                    "title": c.title,
                    "verdict": c.verdict,
                    "similarity": c.similarity,
                    "duplicate_of_issue_number": c.duplicate_of_issue_number,
                }
                if i == 0 and ai_result.top_match_reason:
                    rec["top_match_reason"] = ai_result.top_match_reason
                ai_result.similar_issues.append(rec)
            return ai_result
    similar_fallback = [
        {
            "issue_number": m.get("issue_number"),
            "title": m.get("title"),
            "verdict": m.get("verdict"),
            "similarity": m.get("similarity"),
            "duplicate_of_issue_number": m.get("duplicate_of_issue_number"),
        }
        for m in raw_matches[:10]
    ]
    return PipelineResult(
        verdict=baseline_result.get("verdict", "unknown"),
        confidence=float(baseline_result.get("confidence", 0)),
        explanation=baseline_result.get("explanation", ""),
        duplicate_target_issue_number=baseline_result.get("duplicate_of_issue_number"),
        similar_issues=similar_fallback,
        suggestions=baseline_result.get("suggestions") or [],
        reasoning_summary=baseline_result.get("explanation", ""),
        raw_scores={"baseline": baseline_result.get("confidence")},
        used_ai=False,
        decision_diagnostics={"used_ai": False, "pipeline_version": "baseline"},
    )
