# React Frontend + FastAPI Backend

This replaces the Streamlit UI with a real website: a terminal/CLI-styled React
frontend talking to a small FastAPI backend that wraps the EXISTING LangGraph
pipeline (`graph.supervisor.build_graph`). No agent/graph/db logic was changed —
`api_server.py` is a new file, and `frontend/` is a new directory. `app_ui.py`
(Streamlit) still works if you want it; this is an alternative front end, not a
replacement of the underlying system.

## 1. Backend

From the project root (same place you already run `streamlit run app_ui.py`):
```bash
pip install fastapi "uvicorn[standard]" python-multipart
uvicorn api_server:app --reload --port 8000
```
Confirm it's up:
```bash
curl http://localhost:8000/api/health
# {"status":"ok"}
```
This needs the same Postgres + Ollama setup as before — nothing about that changed.

## 2. Frontend

```bash
cd frontend
npm install
cp .env.example .env     # points the frontend at http://localhost:8000 by default
npm run dev
```
Open the URL Vite prints (typically `http://localhost:5173`).

## 3. Production build (optional)

```bash
cd frontend
npm run build
```
Outputs static files to `frontend/dist/` — serve these with any static host
(nginx, Vercel, `serve -s dist`, etc.), pointed at wherever `api_server.py` is
actually running (set `VITE_API_BASE` before building if it's not `localhost:8000`).

## What was tested

- **Backend**: started with a mocked graph (no live Postgres/Ollama needed) and
  hit every real endpoint with curl — `/api/upload` with a real CSV and a real
  2-sheet Excel file (correctly returned sheet names), and `/api/run`'s streaming
  NDJSON output for both a fresh run and a feedback-retry run.
- **Frontend**: a real `npm run build` production build succeeds with no errors.
  Beyond that, 5 component-level tests (`frontend/test/App.test.jsx`, run via
  `npx vitest run`) actually render the app and drive it: typing a request enables
  Run, uploading a CSV shows the `[OK]` confirmation, uploading a multi-sheet Excel
  file shows the sheet picker and correctly blocks Run until a sheet is selected,
  and a full run — streamed trace, final answer, download link, feedback retry
  with a corrected second answer — all render correctly against a mocked `fetch`.
- **What wasn't tested**: an actual visual screenshot in a real browser. This
  sandbox's network egress allowlist blocks Playwright's browser-binary download
  (`cdn.playwright.dev` isn't on the allowed domain list), so I could not capture
  a real rendered screenshot. Everything above was verified structurally and
  behaviorally instead. Run `npm run dev` locally and open it in your own browser
  to see the actual rendered look before relying on it further.

## Design notes

Every visual choice traces back to the design brief you provided: `#0a0a0a`
background, `#33ff00` primary / `#ffb000` secondary / `#1f521f` muted-and-border,
JetBrains Mono everywhere, 0px border radius, no drop shadows (only a phosphor
text-glow), bracket-style buttons (`[ RUN ]`), ASCII-bordered "window" panes,
a blinking block cursor, a character-by-character typewriter tagline, and
`[||||||....]`-style progress bars instead of any chart library. CSS lives
entirely in `frontend/src/index.css` as CSS custom properties, so retuning any
color or spacing is a one-line change there.
