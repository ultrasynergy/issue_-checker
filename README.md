# Issue Checker

This app ingests GitHub issues from `PlatformNetwork/bounty-challenge`, stores full issue/comment/event data in PostgreSQL, learns from maintainer triage outcomes, and predicts whether a new issue is `duplicate`, `invalid`, or `valid`.

## Recommended AI Approach

For this problem, a practical high-accuracy architecture is:

1. Retrieval model for historical similarity (semantic search over prior issues).
2. Triage classifier using labeled maintainer decisions (`duplicate`, `invalid`, `valid`).
3. Decision explainer that points to the strongest matching historical issues and maintainer rationale.

This implementation uses a deterministic TF-IDF similarity classifier as a baseline. In production, upgrade to:
- embedding retriever (`bge-large-en` or `text-embedding-3-large`),
- reranker (`cross-encoder/ms-marco` family),
- optional LLM judge constrained by retrieved evidence.

This app now supports an OpenAI embedding backend for deep model inference when `OPENAI_API_KEY` is set.

## Accuracy Note

`100%` accuracy is not achievable for open-ended bug reports due to ambiguous/novel issues and incomplete data. This system is designed to maximize practical precision/recall with explicit confidence and evidence.

## Features

- Incremental sync using `last_issue_updated_at` cursor (plus capped initial bootstrap).
- Full issue ingestion payload (`state=all`) with comments and events for fetched issues.
- Stores complete raw JSON plus normalized fields in PostgreSQL.
- Maintainer-comment/event-based triage label extraction.
- AI prediction endpoint and web GUI.
- Automatic sync every 3 minutes and model index rebuild.

## Setup

1. Create PostgreSQL DB:

```sql
CREATE DATABASE issue_checker;
```

2. Install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

3. Configure env:

```bash
cp .env.example .env
# set GITHUB_TOKEN (or GITHUB_TOKENS) and DATABASE_URL
# optional: set OPENAI_API_KEY for OpenAI deep embeddings
```

Token switching design:
- Use `GITHUB_TOKENS` as comma-separated PATs for auto-rotation.
- If one token is rate-limited, the client switches to the next available token.
- If all tokens are limited, the sync sleeps until the earliest reset and resumes automatically.
- Tokens are seeded into DB table `github_tokens` and mutated during sync (`is_active`, `last_limited_until`, `last_used_at`, `last_error`).

4. Run app:

```bash
uvicorn app.main:app --reload
```

5. Trigger sync manually:

```bash
curl -X POST http://127.0.0.1:8000/sync
```

Full-range sync (`#1` to latest):

```bash
curl -X POST http://127.0.0.1:8000/sync/full-range
```

Open http://127.0.0.1:8000

Tuning sync speed in `.env`:
- `INITIAL_SYNC_MAX_ISSUES` limits the first run workload.
- `SYNC_MAX_ISSUES_PER_RUN` limits each incremental run.

## First Test Version (MVP)

If you want a fast test without running the web server, use `demo.py`:

```bash
source .venv/bin/activate
python demo.py sync
python demo.py full-sync
python demo.py analyze --text "[BUG] Prompt editor opens behind quick chat overlay"
python demo.py smoke
```

This is useful in restricted environments where binding `uvicorn` ports is blocked.

## Data Model

- `issues`: complete issue metadata + triage verdict.
- `issue_comments`: full comments payload.
- `issue_events`: timeline events including labels.
- `sync_state`: sync status and timestamps.
- `inference_logs`: each GUI prediction and evidence.

## API

- `GET /health`: app/model status.
- includes sync status/cursor fields (`sync_status`, `last_sync_at`, `last_issue_updated_at`).
- includes token status counts (`token_total`, `token_active`).
- `POST /sync`: run ingestion + model refresh now.
- `POST /sync/full-range`: fetch issues by number from `1..latest` and ingest all.
- `POST /analyze`: classify user issue text.
- `GET /evaluate/similarity?limit=1000&min_history=50`: compare TF-IDF vs PostgreSQL similarity on historical labeled issues.
