"""
api_server.py
FastAPI backend for the React frontend. Wraps the EXISTING LangGraph pipeline
(graph.supervisor.build_graph) exactly as app_ui.py did — this file adds a web API
on top, it does not change any agent/graph/db logic. Nothing in graph/, agents/,
db_access/, or llm/ is modified to support this.

Protocol: /api/run streams newline-delimited JSON (NDJSON), one line per graph node
update, ending with one {"type": "final", ...} line. NDJSON (not textbook SSE) is
used deliberately — the frontend reads this with fetch()'s ReadableStream, not
EventSource, because EventSource can't send a POST body and the run request needs
one (request text, upload info, feedback, etc).

Run:
    uvicorn api_server:app --reload --port 8000
"""
import os
import re
import json
import traceback
from typing import Optional

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse
from pydantic import BaseModel

from graph.supervisor import build_graph
from db_access.csv_ingest import list_excel_sheets, IngestError

UPLOAD_DIR = "uploads"          # same directory app_ui.py already used
EXPORT_DIR = "exports"          # matches db_access/csv_export.py's EXPORT_DIR

app = FastAPI(title="Telecom Multi-Agent Data Assistant API")

# Dev-friendly CORS. Tighten allow_origins to your real frontend origin before
# deploying this anywhere other than your own machine.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_graph = None


def get_graph():
    """Compile the graph once and reuse it, same lazy-singleton pattern app_ui.py
    used via @st.cache_resource."""
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph


# ---------------------------------------------------------------- upload -----

@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...)):
    """Persist an uploaded CSV/Excel file to disk, mirroring app_ui.py's
    _save_upload(). If it's a multi-sheet Excel workbook, returns the sheet names
    so the frontend can render a picker BEFORE anything is ingested or analyzed —
    same "ask, don't guess" rule as the Streamlit version."""
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    dest = os.path.join(UPLOAD_DIR, file.filename)
    with open(dest, "wb") as f:
        f.write(await file.read())
    abs_path = os.path.abspath(dest)

    ftype = "excel" if file.filename.lower().endswith((".xlsx", ".xls")) else "csv"
    sheets = None
    if ftype == "excel":
        try:
            sheets = list_excel_sheets(abs_path)
        except IngestError as e:
            raise HTTPException(400, str(e))

    return {"path": abs_path, "file_type": ftype, "sheets": sheets}


# ------------------------------------------------------------------ run ------

class RunRequest(BaseModel):
    request: str
    upload_path: Optional[str] = None
    file_type: Optional[str] = None
    selected_sheets: Optional[list[str]] = None
    user_feedback: Optional[str] = None
    feedback_rounds: Optional[int] = 0


_SAFE_NOTEBOOK_NAME = re.compile(r"^session_[a-zA-Z0-9_]+\.ipynb$")


def _safe_download_meta(final_state: dict) -> dict:
    """Only expose a download URL for files that exist AND live where the pipeline
    is actually supposed to write them — same 'validate before trusting' rule the
    rest of this project applies to LLM output, applied here to file paths derived
    from graph state."""
    out = {"notebook_url": None, "csv_url": None}

    nb = final_state.get("answer_notebook")
    if nb:
        base = os.path.basename(nb)
        if _SAFE_NOTEBOOK_NAME.match(base) and os.path.exists(base):
            out["notebook_url"] = f"/api/download/notebook/{base}"

    dr = final_state.get("data_result") or {}
    csv_path = dr.get("csv")
    if csv_path:
        try:
            # must resolve to inside EXPORT_DIR — refuses anything else, no exceptions
            real = os.path.realpath(csv_path)
            export_root = os.path.realpath(EXPORT_DIR)
            if os.path.commonpath([real, export_root]) == export_root and os.path.exists(real):
                out["csv_url"] = f"/api/download/csv/{os.path.basename(real)}"
        except (ValueError, OSError):
            pass
    return out


def _stream_run(state: dict):
    """Generator: runs the graph exactly like app_ui.py's run_graph() did, yielding
    one NDJSON line per node update, then one final summary line."""
    graph = get_graph()
    final_state: dict = {}
    try:
        for event in graph.stream(state):
            for node_name, update in event.items():
                if isinstance(update, dict):
                    final_state.update(update)
                yield json.dumps({"type": "node", "node": node_name,
                                  "update": update if isinstance(update, dict) else None}) + "\n"
    except Exception as e:
        yield json.dumps({"type": "error", "message": str(e),
                          "trace": traceback.format_exc()}) + "\n"
        return

    downloads = _safe_download_meta(final_state)
    yield json.dumps({
        "type": "final",
        "answer": final_state.get("answer"),
        "ingest_result": final_state.get("ingest_result"),
        "sql_result": final_state.get("sql_result"),
        "data_result": final_state.get("data_result"),
        **downloads,
    }) + "\n"


@app.post("/api/run")
def run(req: RunRequest):
    """Streams the graph run as NDJSON. Mirrors exactly what app_ui.py sent into
    graph.stream(): request/upload_path/file_type/selected_sheets always; plus
    user_feedback/feedback_rounds when the frontend is retrying a rejected answer —
    same fields graph/supervisor.py's _feedback_note() and routing prompt read."""
    state: dict = {"request": req.request, "steps": 0}
    if req.upload_path:
        state["upload_path"] = req.upload_path
        state["file_type"] = req.file_type
        if req.selected_sheets:
            state["selected_sheets"] = req.selected_sheets
    if req.user_feedback:
        state["user_feedback"] = req.user_feedback
        state["feedback_rounds"] = req.feedback_rounds or 0

    return StreamingResponse(_stream_run(state), media_type="application/x-ndjson")


# ------------------------------------------------------------- downloads -----

@app.get("/api/download/notebook/{filename}")
def download_notebook(filename: str):
    if not _SAFE_NOTEBOOK_NAME.match(filename) or not os.path.exists(filename):
        raise HTTPException(404, "notebook not found")
    return FileResponse(filename, media_type="application/x-ipynb+json", filename=filename)


@app.get("/api/download/csv/{filename}")
def download_csv(filename: str):
    path = os.path.join(EXPORT_DIR, filename)
    real = os.path.realpath(path)
    export_root = os.path.realpath(EXPORT_DIR)
    if os.path.commonpath([real, export_root]) != export_root or not os.path.exists(real):
        raise HTTPException(404, "file not found")
    return FileResponse(real, media_type="text/csv", filename=filename)


@app.get("/api/health")
def health():
    return {"status": "ok"}
