# System Inspection: Existing Issue Checker

## 1. GitHub issue fetching and storage

- **`app/github_client.py` – `GitHubClient`**
  - **Fetch issues:** `fetch_all_issues(max_items)` (state=all, sort=updated desc), `fetch_updated_issues_since(since_iso, max_items)` for incremental sync.
  - **Per-issue:** `fetch_issue_comments(issue_number)`, `fetch_issue_events(issue_number)`, `fetch_issue_by_number(issue_number)`.
  - Token rotation and rate-limit handling (403/429), multiple tokens from DB or env.
- **`app/sync_service.py`**
  - **Incremental:** `run_sync_once(engine)` uses `SyncState.last_issue_updated_at`; if set, calls `fetch_updated_issues_since(since_iso)` (no full history).
  - **Initial:** When `last_issue_updated_at` is null, uses `fetch_all_issues(initial_sync_max_issues)`.
  - **Per issue:** `process_issue_payload` → `upsert_issue`, `replace_comments`, `replace_events`, then `derive_verdict_from_comments_and_events` → writes `verdict`, `duplicate_of_issue_number`, `verdict_source`, `verdict_reason` on `Issue`.
  - After sync: `rebuild_engine_index(db, engine)` to refresh in-memory classifier.
  - **Full-range** (optional): `run_full_range_sync` processes issues with number > max(Issue.number) only (resumable, no full re-download of existing).
- **Conclusion:** Existing sync is already incremental when state exists. No need to re-fetch full history; reuse `run_sync_once` and existing DB as source of truth.

---

## 2. PostgreSQL tables and fields

| Table | Purpose | Key fields |
|-------|---------|------------|
| **issues** | One row per GitHub issue | `id`, `github_id`, `number`, `state`, `title`, `body`, `labels` (JSON), `created_at`, `updated_at`, `closed_at`, `closed_by`, `verdict`, `duplicate_of_issue_number`, `verdict_confidence`, `verdict_source`, `verdict_reason`, `html_url`, `raw_json` |
| **issue_comments** | Comments on issues | `issue_id`, `github_comment_id`, `author_login`, `author_association`, `body`, `created_at`, `raw_json` |
| **issue_events** | Label/close events | `issue_id`, `event_type`, `actor_login`, `label` (JSON), `raw_json` |
| **sync_state** | Last sync cursor | `source`, `last_sync_at`, `last_issue_updated_at`, `status`, `details` |
| **inference_logs** | Predictions for analytics | `input_text`, `predicted_verdict`, `confidence`, `explanation`, `duplicate_of_issue_number`, `suggestions`, `top_matches`, `model_version` |
| **github_tokens** | API tokens | `token`, `is_active`, `last_limited_until` |

- **issues** already stores: open/closed state, labels, verdict (duplicate/invalid/valid/unknown), canonical duplicate target, verdict source and reason.
- **issue_comments** and **issue_events** hold the raw data used for disposition extraction; no separate `issue_labels` table (labels are on `issues.labels`).

---

## 3. Issue / comment / label / status data already stored

- **Issues:** Title, body, state, labels (JSON), timestamps, author, verdict fields. Enough for retrieval and display.
- **Comments:** Full body and author; used to derive verdict from maintainer comments.
- **Events:** Label and lifecycle events; used for label-based and event-based verdict.
- **Verdict derivation:** Done in `labeling.derive_verdict_from_comments_and_events`: maintainer comment (duplicate/invalid/valid) > label events > label-score fallback. Duplicate target from `github_client.extract_duplicate_reference` (regex: duplicate of #N or #N).

---

## 4. Current duplicate-checking and similarity logic

- **`app/ai_engine.py` – `IssueClassifierEngine`**
  - **Retrieval:** In-memory: TF-IDF (sklearn) and optionally OpenAI or SentenceTransformer embeddings; cosine similarity over stored issue text (title + body + label names).
  - **No DB-backed vector search:** Index is built from `Issue` rows with non-unknown verdict and passed to `rebuild_index` (reference_issues).
  - **Prediction:** Top-K by similarity → weighted vote by verdict (similarity-weighted); duplicate target = first duplicate among top matches. No reranking, no LLM classification.
- **`app/main.py` – `predict_postgresql_similarity`**
  - Uses PostgreSQL `similarity()` (pg_trgm) on `title || body` vs query; top 5; same weighted verdict aggregation.
- **Combined result:** GUI uses `result["combined"]` from the engine (TF-IDF or hybrid); PostgreSQL result is attached separately. No merging of TF-IDF + pg_trgm + embeddings into one decision.

---

## 5. Minimal schema changes for the new engine

- **Optional – vector store:** Add `pgvector` and an `issue_embeddings` (or `embeddings`) table (e.g. issue_id, model, embedding vector) to do semantic retrieval in DB. Not strictly required for v1 if we keep in-memory or single-process embedding index.
- **Optional – disposition evidence:** If we want to store per-signal evidence (e.g. which comment/event led to duplicate/invalid), add a small `disposition_signals` table; otherwise current `verdict_source` / `verdict_reason` on `issues` is enough.
- **No change required** to core tables for: incremental sync, disposition extraction, or using existing verdict/duplicate_of in the new engine. New engine can read from existing `issues` + `issue_comments` + `issue_events`.

---

## 6. What can be reused without full refetch

- **Data:** All existing `issues`, `issue_comments`, `issue_events`; reuse as-is.
- **Sync:** Keep `run_sync_once` (already incremental); do not add a “full historical fetch” job.
- **Labeling:** Extend `derive_verdict_from_comments_and_events` and `extract_duplicate_reference` with more patterns and optional LLM extraction; keep writing to `issues.verdict`, `duplicate_of_issue_number`, `verdict_source`, `verdict_reason`.
- **Retrieval baseline:** Keep TF-IDF and pg_trgm as lexical/fallback; add OpenAI embeddings + optional pgvector later.
- **API/GUI:** Keep existing `/analyze` and form; add new endpoints (e.g. `POST /analyze-issue`, `GET /issues/:number`, `GET /sync-status`) and enrich GUI (verdict badge, confidence, explanation, similar issues, comparison, admin/debug page).
