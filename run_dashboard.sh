#!/usr/bin/env bash
# Start FastAPI (backend) + Vite React (frontend)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

if [[ ! -f .env ]]; then
  echo "No .env found. Copying .env.example → .env"
  cp .env.example .env
  echo "Edit .env and set TWITTER_BEARER_TOKEN before live lookups."
fi

echo "Starting API on http://127.0.0.1:8000 ..."
python3 -m uvicorn api.main:app --reload --host 127.0.0.1 --port 8000 &
API_PID=$!

cleanup() {
  kill "$API_PID" 2>/dev/null || true
}
trap cleanup EXIT

cd frontend
if [[ ! -d node_modules ]]; then
  echo "Installing frontend dependencies..."
  npm install
fi

echo "Starting React UI on http://127.0.0.1:5173 ..."
npm run dev -- --host 127.0.0.1 --port 5173
