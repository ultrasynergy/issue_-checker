#!/usr/bin/env bash
# Run the app on localhost only. Use this if you can't connect to 0.0.0.0:8000.
cd "$(dirname "$0")"
source .venv/bin/activate
echo "Starting on http://127.0.0.1:8080 — open this URL in your browser."
exec uvicorn app.main:app --host 127.0.0.1 --port 8080 --reload
