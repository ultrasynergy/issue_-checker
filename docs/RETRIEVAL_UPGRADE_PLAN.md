# Retrieval Upgrade Plan

## A. Files to change

| File | Changes |
|------|--------|
| `requirements.txt` | Add `pgvector` |
| `app/models.py` | Add `embedding` (Vector(1536)), `embedding_model` (str, optional), `fts_doc` (TSVECTOR, optional) to Issue; keep schema minimal |
| `app/database.py` or `app/main.py` | Ensure pgvector extension and new columns/indexes exist at startup (safe migration) |
| **New: `app/retrieval.py`** | Hybrid retrieval: `embed_issue_text()`, `semantic_search()`, `lexical_search()`, `merge_candidates()`, `hybrid_retrieve()`; embedding provider (OpenAI or SBERT) for query; diagnostics in returned matches |
| `app/embeddings.py` (new) or in retrieval | `get_embedding(text)`, `refresh_embeddings_incremental(db)` (only issues where `embedding IS NULL` or issue was updated), store in `issues.embedding` |
| `app/sync_service.py` | After upsert: set `issue.embedding = None` so incremental refresh will re-embed; optionally trigger fts_doc update; call to update fts_doc for the issue (raw SQL or column write); after sync optionally call refresh_embeddings_incremental for changed issues only |
| `app/main.py` | Analyze flow: call `hybrid_retrieve(db, issue_text)` as primary retrieval; build `combined` from merged candidates (weighted vote, duplicate target); keep `classifier_engine.predict_both` as fallback when hybrid returns no candidates; add retrieval diagnostics to response and to sync_status; ensure pgvector/FTS migration runs on startup |
| `app/templates/admin.html` | Section: retrieval diagnostics (embeddings_ready count, indexed count, semantic/lexical/both sample); show raw retrieval scores and source per candidate in debug table |

Optional: `app/ai_engine.py` — keep for fallback; no longer primary. TF-IDF remains in `predict_both` for when DB retrieval is empty or fails.

## B. Schema / index changes

1. **Extension** (run once): `CREATE EXTENSION IF NOT EXISTS vector;`
2. **issues table**:
   - `embedding` — `vector(1536)` nullable (OpenAI text-embedding-3-small). Populated by incremental refresh.
   - `embedding_model` — `varchar(64)` nullable, e.g. `text-embedding-3-small`. Used to know if we need to re-embed when model changes.
   - `fts_doc` — `tsvector` nullable. Populated on upsert/backfill: `to_tsvector('english', coalesce(title,'') || ' ' || coalesce(body,''))`. Not generated column so we can run on existing DB without rewriting table; we update it in app.
3. **Indexes**:
   - `CREATE INDEX idx_issues_embedding ON issues USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);` — only on rows where `embedding IS NOT NULL`. Optional: use HNSW for better recall (`lists` tuned for table size).
   - `CREATE INDEX idx_issues_fts_doc ON issues USING gin(fts_doc);` — for FTS.
4. **Safe migration**: Use `ADD COLUMN IF NOT EXISTS` (or check column existence) and `CREATE INDEX IF NOT EXISTS` so existing deployments don’t fail. No data loss; no refetch.

## C. Candidate merge scoring

- **Semantic**: For each candidate from pgvector query, score = `1 - (embedding <=> query_embedding)` (cosine distance → similarity). Top 15–20 kept, with `source: 'semantic'`.
- **Lexical**: For each candidate from FTS query, score = `ts_rank_cd(fts_doc, query)` normalized to [0,1] by dividing by max rank in the result set (or min-max). Top 15–20 kept, with `source: 'lexical'`.
- **Merge**: Key by `issue_number` (or `issue_id`). For each issue:
  - `score_semantic` = best semantic score if present else 0.
  - `score_lexical` = best lexical score if present else 0.
  - `source` = `'both'` if both, else `'semantic'` or `'lexical'`.
  - **Combined score**: `combined = w_semantic * score_semantic + w_lexical * score_lexical` with `w_semantic = 0.6`, `w_lexical = 0.4` (configurable). Normalize each stream to [0,1] before weighting: e.g. divide semantic scores by max semantic score in the candidate set, same for lexical, so both streams contribute on same scale.
- Sort merged list by `combined` descending; deduplicate by `issue_number`; return top-K (e.g. 20) with `issue_number`, `title`, `verdict`, `duplicate_of_issue_number`, `similarity` (combined), `score_semantic`, `score_lexical`, `source` for reranking and admin.

## D. Incremental embedding refresh

- **When**: On demand (e.g. POST `/admin/refresh-embeddings` or `/rebuild-embeddings`) and/or after each sync for “changed” issues only.
- **Who**: A function `refresh_embeddings_incremental(db, limit=None)` that:
  1. Selects issues where `verdict IN ('duplicate','invalid','valid')` and (`embedding IS NULL` OR `embedding_model IS NULL` OR `embedding_model != :current_model`). Optionally also where `updated_at > last_run` if we store last_run; for simplicity we only do “embedding IS NULL or model mismatch” and after sync we set `embedding = None` for the upserted issue.
  2. Builds text for each issue: same as indexing today — `title + "\n" + body + " " + label_names`.
  3. Batches embed (OpenAI or SBERT) and updates `issues.embedding` and `issues.embedding_model` for those rows. Commit in batches (e.g. 50).
- **Sync integration**: In `process_issue_payload`, after updating the issue, set `issue.embedding = None` (and optionally `issue.embedding_model = None`) so the next incremental refresh will re-embed that issue. No full refetch; no embedding of every issue on every sync — only changed ones get re-embedded on next refresh run.
- **Rebuild-embeddings**: Existing `/rebuild-embeddings` (or `/rebuild-index`) can call `refresh_embeddings_incremental(db)` so all NULL embeddings get filled; optionally clear all embeddings first for a full rebuild.
