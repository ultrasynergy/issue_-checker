from __future__ import annotations

import re
from dataclasses import dataclass

from .config import settings
from .github_client import extract_duplicate_reference


@dataclass
class VerdictResult:
    verdict: str
    confidence: float
    reason: str
    duplicate_of_issue_number: int | None = None
    source: str = "unknown"
    evidence_snippet: str | None = None


def _contains_any(text: str, patterns: list[str]) -> bool:
    return any(re.search(p, text, flags=re.IGNORECASE) for p in patterns)


def derive_verdict_from_comments_and_events(
    issue_number: int,
    comments: list[dict],
    events: list[dict],
    issue_labels: list[dict] | None = None,
) -> VerdictResult:
    maintainer_set = settings.maintainer_set()

    for c in comments:
        author = (c.get("user") or {}).get("login", "").lower()
        body = c.get("body") or ""
        if author not in maintainer_set:
            continue

        if _contains_any(
            body,
            [
                r"\bduplicate\b",
                r"duplicate\s+of\s*#?\d+",
                r"dup\s+of\s*#?\d+",
                r"closed\s+as\s+duplicate",
                r"already\s+reported\s+in\s*#?\d+",
                r"same\s+issue\s+as\s*#?\d+",
            ],
        ):
            dup_ref = extract_duplicate_reference(body)
            return VerdictResult(
                verdict="duplicate",
                confidence=0.95 if dup_ref else 0.9,
                reason="Maintainer comment marked this issue as duplicate.",
                duplicate_of_issue_number=dup_ref,
                source="maintainer_comment",
                evidence_snippet=(body or "")[:500].strip() or None,
            )

        if _contains_any(body, [r"\binvalid\b", r"not\s+reproducible", r"won['’]?t\s*fix", r"cannot\s+reproduce"]):
            return VerdictResult(
                verdict="invalid",
                confidence=0.9,
                reason="Maintainer comment marked this issue as invalid/not reproducible.",
                source="maintainer_comment",
                evidence_snippet=(body or "")[:500].strip() or None,
            )

        if _contains_any(
            body,
            [
                r"\bvalidated\b",
                r"confirmed\s+as\s+a\s+real\s+bug",
                r"not\s+duplicate",
                r"bounty\s+valid",
                r"accepted",
                r"valid\s+issue",
            ],
        ):
            return VerdictResult(
                verdict="valid",
                confidence=0.88,
                reason="Maintainer comment validated this issue as real.",
                source="maintainer_comment",
                evidence_snippet=(body or "")[:500].strip() or None,
            )

    for e in events:
        event_type = (e.get("event") or "").lower()
        label_name = ((e.get("label") or {}).get("name") or "").lower()

        if event_type == "labeled":
            if "duplicate" in label_name:
                return VerdictResult(
                    verdict="duplicate",
                    confidence=0.87,
                    reason="Issue received a duplicate label event.",
                    source="label_event",
                    evidence_snippet=f"Label: {label_name}",
                )
            if "invalid" in label_name:
                return VerdictResult(
                    verdict="invalid",
                    confidence=0.87,
                    reason="Issue received an invalid label event.",
                    source="label_event",
                    evidence_snippet=f"Label: {label_name}",
                )
            if label_name in {"valid", "confirmed", "bug"}:
                return VerdictResult(
                    verdict="valid",
                    confidence=0.82,
                    reason="Issue received a validation-related label event.",
                    source="label_event",
                    evidence_snippet=f"Label: {label_name}",
                )

    # Score-based fallback from issue labels + label events.
    scores = {"duplicate": 0.0, "invalid": 0.0, "valid": 0.0}

    for l in issue_labels or []:
        if isinstance(l, dict):
            name = (l.get("name") or "").lower()
        else:
            name = str(l).lower()
        if "duplicate" in name:
            scores["duplicate"] += 1.0
        elif "invalid" in name:
            scores["invalid"] += 1.0
        elif name in {"valid", "confirmed"} or "valid" in name:
            scores["valid"] += 1.0

    for e in events:
        if (e.get("event") or "").lower() != "labeled":
            continue
        label_name = ((e.get("label") or {}).get("name") or "").lower()
        if "duplicate" in label_name:
            scores["duplicate"] += 0.7
        elif "invalid" in label_name:
            scores["invalid"] += 0.7
        elif label_name in {"valid", "confirmed", "bug"}:
            scores["valid"] += 0.7

    total = sum(scores.values())
    if total > 0:
        verdict = max(scores, key=scores.get)
        confidence = scores[verdict] / total
        return VerdictResult(
            verdict=verdict,
            confidence=round(float(confidence), 4),
            reason="Verdict derived from issue labels and label-event score.",
            source="labels_score",
            evidence_snippet="labels_score",
        )

    return VerdictResult(verdict="unknown", confidence=0.2, reason=f"No explicit maintainer verdict found for issue #{issue_number}.")
