#!/usr/bin/env bash
# Startet die neue Web-UI: FastAPI-Backend (:8000) + Next.js-Frontend (:3000).
# Voraussetzungen: Docker (Virtuoso) läuft, KIT_API_KEY in .env, Profil + Index (ama-kbqa profile/index --kg kqapro).
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$HOME/.bun/bin:$PATH"

[ -d web/node_modules ] || (cd web && bun install)

uv run ama-kbqa-api &
API_PID=$!
trap 'kill $API_PID 2>/dev/null' EXIT

echo "→ UI: http://localhost:3000"
cd web && bun run dev
