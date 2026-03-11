# Audit and Gaps

## A. What already exists

### DB schema
- **issues:** id, github_id, number, state, state_reason, title, body, author_login, author_association, labels (JSON), assignees, milestone, locked, comments_count, created_at, updated_at, closed_at, closed_by, html_url, raw_json; **verdict, duplicate_of_issue_number, verdict_confidence, verdict_source, verdict_reason**, ingested_at. Relationships: comments, events.
- **issue_comments:** issue_id, github_comment_id, author_login, author_association, body, created_at, updated_at, html_url, raw_json.
- **issue_events:** issue_id, event_type, actor_login, label (JSON), etc.
- **sync_state, inference_logs, github_tokens.**

### Issue fields stored
- Full GitHub issue fields (title, body, state, labels, timestamps, closed_by, etc.) plus derived verdict, duplicate_of_issue_number, verdict_source, verdict_reason.

### Comments
- **Stored:** Yes. `issue_comments` per issue with body, author_login, author_association. Fetched during sync and replaced via `replace_comments`.
- **Used for disposition:** Only at sync time. `process_issue_payload` fetches comments from API, then calls `derive_verdict_from_comments_and_events(issue.number, comments, events, issue_labels)` and writes verdict/duplicate_of to the issue. Disposition is **not** re-run on already-stored comments (no backfill).

### Labels / state / status
- **Labels:** Stored on `issues.labels` (JSON). Used in disposition as `issue_labels` when deriving verdict (label-event and label-score fallback).
- **State:** `issues.state`, `state_reason`, `closed_at`, `closed_by` stored.
- **Status signals:** Only the final derived verdict is stored on the issue (verdict, source, reason). There is **no** table of per-comment or per-event signals (e.g. “comment X said duplicate of #Y”).

### Duplicate-checking logic
- **Labeling:** `derive_verdict_from_comments_and_events` – maintainer comment patterns (duplicate/invalid/valid), label events, label-score fallback. `extract_duplicate_reference(body)` for canonical issue number (multiple regex patterns).
- **Retrieval:** In-memory: TF-IDF (sklearn) on title+body+labels; optional OpenAI or SentenceTransformer embeddings; top-K by cosine similarity. PostgreSQL: `pg_trgm` `similarity(title||body, query)` top 5. No merge of the two retrieval result sets; engine uses its own index, pg is separate.
- **Decision:** Weighted vote by verdict of top matches (similarity-weighted). Duplicate target = first duplicate in top matches. OpenAI pipeline: rerank then structured classify when API key set; otherwise baseline.
- **Issue-number linking:** duplicate_of_issue_number is set on issues from maintainer comments and used in retrieval output; pipeline can return duplicate_target_issue_number from OpenAI.

### GUI result flow
- POST /analyze → build issue text → engine.predict_both + predict_postgresql_similarity → run_ai_pipeline (rerank+classify if OpenAI) → override combined when used_ai → render index.html with result (Final card, Deep Learning, TF-IDF, PG cards, top similar table, Compare link, pipeline_used, invalid_reason).

### Sync/update logic
- **Incremental:** `run_sync_once` uses `last_issue_updated_at` and `fetch_updated_issues_since(since_iso)`. No full refetch when state exists.
- **Per issue:** fetch comments + events from API, replace_comments/replace_events, derive_verdict, write to issue, then rebuild_engine_index.

---

## B. What is missing

1. **Structured status signals in DB** – No table storing which comment/event led to which verdict (e.g. “comment id X → duplicate of #Y”). Only the aggregated verdict on `issues` exists. Admin cannot inspect “evidence” per issue.
2. **Backfill of verdict from stored comments** – Verdict is only computed during sync from API response. Existing rows in `issue_comments` / `issue_events` are never re-processed. So if comments were synced but disposition logic was improved later, or if an issue was never processed, we don’t re-derive from DB.
3. **Retrieval not DB-centric** – Main retrieval is in-memory TF-IDF (and optional embeddings) in the engine. pg_trgm is used separately. No pgvector, no PostgreSQL full-text search (tsvector/tsquery). So: no semantic retrieval in DB, no lexical FTS/BM25 in DB; TF-IDF remains the primary in-app retrieval.
4. **Candidate merge** – TF-IDF and pg_trgm results are not merged/deduplicated; “combined” comes from the engine only (TF-IDF or embeddings), not from merging engine + pg.
5. **Explanation quality** – Explanations are short (“Closest issue is #N with similarity X”). No structured “why duplicate” / “why invalid” beyond the pipeline’s OpenAI explanation when used.
6. **GUI clarity** – Verdict/confidence/explanation/duplicate target/suggestions and Compare are present but the page is busy (four cards). No single clear “result” block with confidence bar and prominent duplicate target.

---

## C. Exact next changes to implement first

1. **Add `issue_status_signals` table** (minimal migration): issue_id, source (e.g. 'maintainer_comment' | 'label_event' | 'labels_score'), signal_type ('duplicate'|'invalid'|'valid'), canonical_issue_number (nullable), evidence_snippet (text), confidence (float). One row per “signal” (e.g. one per comment that triggered a verdict, or one per label event). No change to existing tables except this new table.

2. **Backfill disposition from stored comments**  
   - Add a function that, for each issue that has comments (or all issues): load `IssueComment` and `IssueEvent` from DB (and issue.labels), call `derive_verdict_from_comments_and_events` with that data, then:
     - Update `issues.verdict`, `duplicate_of_issue_number`, `verdict_source`, `verdict_reason`, `verdict_confidence`.
     - Insert into `issue_status_signals` one row per “winning” signal (e.g. the comment that set duplicate, or the label event that set invalid) with evidence_snippet = comment body or event summary.
   - Expose a way to run this once (e.g. POST /admin/backfill-verdicts or run on first load of admin with a “Backfill from comments” button). Do **not** refetch from GitHub.

3. **Admin UI: expose signals**  
   - In sync_status (or a new admin section), show count of issues_with_verdict and by_verdict (already there).  
   - Add a section “Status signals” or “Disposition evidence”: total rows in `issue_status_signals`, sample (e.g. last 10) with issue number, source, signal_type, canonical_issue_number, evidence_snippet (truncated).  
   - Optional: link “Backfill verdicts from stored comments” that calls the backfill endpoint.

Implementing these three next.
