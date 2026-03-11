# AI Architecture: Why This Beats TF-IDF and PostgreSQL Similarity Only

## Limitations of current approach (TF-IDF + pg_trgm only)

- **Lexical only:** Same bug described with different words (e.g. “button does nothing” vs “click has no effect”) get low similarity; paraphrases and synonyms are missed.
- **No semantic structure:** Steps to reproduce, expected vs actual, and component/feature are not explicitly compared; keyword overlap can match unrelated issues in the same area.
- **No reasoning:** No model that says “same symptom, same component → duplicate” or “same words but different component → not duplicate”; no explanation beyond similarity scores.
- **Duplicate target:** Picking “first duplicate in top-K” is heuristic; no check that the chosen issue is actually the canonical duplicate for the same underlying bug.
- **Confidence:** Score is similarity-weighted vote ratio, not calibrated to precision or to strength of evidence.

## Recommended architecture (hybrid retrieval + rerank + structured classification)

### A. Retrieval stage

- **Semantic embeddings** (e.g. OpenAI or open models) for issue title + body (and optionally comment-summary) so that paraphrased and semantically similar issues are retrieved.
- **Storage:** In-memory for v1; optionally pgvector for scale and to avoid rebuilding index on restart.
- **Candidate set:** Retrieve top K (e.g. 20–30) by vector similarity; optionally merge with TF-IDF and/or pg_trgm top-K for recall (hybrid retrieval).
- **Why better:** Captures “same issue, different wording” and reduces misses on duplicates that don’t share many tokens.

### B. Reranking stage

- **LLM (e.g. OpenAI)** compares the new issue to each of the top candidates on: symptom, feature/panel, steps to reproduce, expected vs actual, same root cause vs different.
- Output: relevance score or same/different judgment per candidate.
- **Why better:** Reduces false positives where keywords match but the bug is different (e.g. same UI area, different failure mode).

### C. Final classification stage

- **Structured LLM call** with: new issue text, reranked candidates, and (when available) their maintainer disposition (duplicate/invalid/valid) and duplicate target.
- Output: **verdict** (duplicate / invalid / likely valid), **canonical duplicate issue number** (if duplicate), **explanation**, **confidence**, **suggestions**.
- **Why better:** Single place to enforce “issue number matters for duplicates” and “invalid needs a clear reason”; enables consistent explanations and suggestions.

### D. Confidence calibration

- Combine: retrieval strength (top similarity), reranker agreement, clarity of maintainer signals in training data, and model certainty.
- **Why better:** Enables “low confidence → manual review” and avoids over-claiming accuracy.

### E. Safe fallbacks

- If OpenAI is unavailable or rate-limited: fall back to current TF-IDF + pg_trgm + weighted vote; still return confidence and explanation (e.g. “Lexical similarity only; no semantic check”).
- **Why better:** Production stays usable and we do not claim 100% accuracy; we optimize for best practical accuracy with explainability and safe fallbacks.

## Implementation priorities on top of existing DB

1. **Reuse existing data:** No full re-fetch; use current `issues` / `issue_comments` / `issue_events` and existing verdict/disposition.
2. **Disposition extraction:** Improve rule-based patterns and add optional LLM extraction for ambiguous comments; keep writing to existing `issues` fields.
3. **Retrieval:** Add OpenAI (or other) embedding retrieval; keep TF-IDF and pg_trgm as lexical fallback and for hybrid recall.
4. **Rerank + classify:** New module that calls OpenAI for reranking and structured classification; input = new issue + top candidates + their stored verdict/duplicate_of.
5. **API and GUI:** Structured analyze endpoint (verdict, confidence, explanation, duplicate_target_issue_number, similar_issues, suggestions); GUI with verdict badge, confidence, explanation, similar issues, comparison view, and admin/debug page.
6. **Sync:** Keep 3-minute incremental sync; no full historical fetch; refresh index/embeddings only for changed or new issues where needed.
