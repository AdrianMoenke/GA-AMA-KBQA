# GA-AMA-KBQA web UI

Next.js (Bun) frontend for the D0-D3 cascade. It talks to the FastAPI backend
`ama-kbqa-api` (`ama_kbqa/api/server.py`), which streams the cascade's progress
(level, linked entities, LLM selection, D3 tool calls) as Server-Sent Events.

## Run

From the project root, with Virtuoso running, `KIT_API_KEY` in `.env` and a
profile + label index for the KG (`ama-kbqa profile --kg kqapro`,
`ama-kbqa index --kg kqapro`):

```bash
./start-web.sh          # backend on :8000, UI on http://localhost:3000
```

Or separately:

```bash
uv run ama-kbqa-api     # backend
cd web && bun run dev   # frontend
```

The backend URL can be changed with `NEXT_PUBLIC_API_URL` (default `http://localhost:8000`).
