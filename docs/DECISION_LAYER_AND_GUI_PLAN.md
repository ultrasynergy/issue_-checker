# Decision Layer and GUI Upgrade Plan

## A. Files to change

| File | Changes |
|------|--------|
| **app/ai_pipeline.py** | Extend `Candidate` with `verdict_source`, `verdict_reason`. Richer classification prompt: structured comparison (component, action, expected/actual, steps), disposition signals, canonical duplicate preference. Request `top_match_reason` in JSON. Add `PipelineResult.top_match_reason`, `decision_diagnostics`. Prefer duplicate target from candidate evidence when verdict is duplicate. |
| **app/main.py** | Enrich `combined["top_matches"]` with `verdict_source`, `verdict_reason` from Issue before `run_ai_pipeline`. Pass `decision_diagnostics` and `top_match_reason` into combined and template. Build compare URL with optional `comparison_reason=` for compare page. Return unified structured payload from analyze (and analyze_issue) with `decision_diagnostics`. |
| **app/templates/index.html** | Single “Final decision” block: verdict badge, confidence bar, explanation, duplicate target prominent, invalid reason prominent, suggestions. “Supporting evidence”: top similar issues with title, #, source, scores, `top_match_reason` / why matched. |
| **app/templates/compare.html** | Accept query param `comparison_reason`; show “Why similar / different” section. Optional structured fields (component, action, expected, actual) if passed. |
| **app/static/style.css** | Confidence bar, spacing for final-decision vs evidence. |
| **app/templates/admin.html** | “Decision pipeline” section: pipeline version, note that diagnostics are on result page and in API. |

## B. Current weaknesses

- **Classification**: Prompt is generic; no instruction to use comment-derived `duplicate_of_issue_number` or disposition (verdict_source, verdict_reason). No per-candidate or top-match reasoning.
- **Duplicate target**: Model may return a “similar” issue number without preferring the canonical one from maintainer evidence.
- **Response**: No `decision_diagnostics` or `top_match_reason`; shape differs between HTML and JSON.
- **GUI**: Final is one of four equal cards; no confidence bar; duplicate target and invalid reason not prominent; no “why” for each similar issue.
- **Compare**: No “why similar/different” or structured fields.

## C. Response schema (unified)

```json
{
  "verdict": "duplicate" | "invalid" | "likely_valid",
  "confidence": 0.0–1.0,
  "explanation": "...",
  "duplicate_target_issue_number": number | null,
  "invalid_reason": string | null,
  "reasoning_summary": "...",
  "suggestions": ["..."],
  "similar_issues": [
    {
      "issue_number": int,
      "title": string,
      "verdict": string,
      "similarity": float,
      "source": "semantic"|"lexical"|"both",
      "score_semantic": float,
      "score_lexical": float,
      "duplicate_of_issue_number": int | null,
      "top_match_reason": string | null
    }
  ],
  "retrieval_diagnostics": { "embeddings_ready", "semantic_count", "lexical_count", "merged_count", ... },
  "decision_diagnostics": {
    "used_ai": bool,
    "pipeline_version": string,
    "duplicate_target_from_evidence": bool,
    "comment_evidence_used": bool,
    "top_match_reason": string | null
  }
}
```

## D. How duplicate_target_issue_number is chosen

1. **Prefer canonical from evidence**: If the model returns verdict "duplicate" and one of the top candidates has a stored `duplicate_of_issue_number` (maintainer said “duplicate of #N”), prefer that as the target when the new issue is judged to be the same as that candidate (or its canonical).
2. **Model output**: Use `duplicate_target_issue_number` from the structured JSON when the model provides it.
3. **Fallback**: If verdict is duplicate but no target from (1) or (2), use the first candidate’s `duplicate_of_issue_number` if set, else the top-ranked candidate’s `issue_number`.

Implementation: In `classify_with_openai`, after parsing the JSON, if verdict == "duplicate" and (dup_target is None or we want to prefer evidence): scan reranked candidates in order; use the first candidate’s `duplicate_of_issue_number` as the canonical target when that candidate is the one the new issue duplicates (e.g. when it’s the top match or the model said so). We can set duplicate_target_from_evidence = True when we used a candidate’s duplicate_of_issue_number.
