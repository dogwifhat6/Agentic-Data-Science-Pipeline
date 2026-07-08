"""
graph/state.py
The shared State that travels through every node in the graph.

This is the single most important object in a LangGraph system. Each node reads
it and returns updates to it. LangGraph merges those updates and passes the new
state to the next node. Everything the system "remembers" mid-request lives here.
"""
from typing import TypedDict, Any


class AppState(TypedDict, total=False):
    # --- input ---
    request: str                 # the user's natural-language request
    upload_path: str             # optional: path to an uploaded CSV/Excel file (bypasses SQL)
    file_type: str                # 'csv' | 'excel' when an upload is used
    selected_sheets: list[str]   # Excel only: which sheet(s) the user picked, via the UI's
                                   # interactive picker — required whenever file_type=='excel'
                                   # and the workbook has more than one sheet. Used by both
                                   # ingest_node (storage) and _upload_prelude (analysis), so
                                   # the same selection drives whichever the supervisor routes to.

    # --- supervisor's decision ---
    route: str                   # which worker the supervisor chose: 'sql' | 'data' | 'ingest' | 'done'
    reason: str                  # WHY it routed there — inspectable, per the explicit-routing lesson

    # --- worker outputs (each worker writes its slice) ---
    sql_result: dict[str, Any]   # the SQLResult, as a dict
    data_result: dict[str, Any]  # the Data agent's result (cells, summary, notebook path)
    ingest_result: dict[str, Any]  # CSV->DB ingestion: {table, rows, columns} or {error}

    # --- final ---
    answer: str                  # the composed answer (the synthesizer will fill this)
    answer_notebook: str          # path to a .ipynb recording the request + results + answer —
                                   # written for EVERY request, not just data-agent runs

    # --- QA / verification (SQL) ---
    qa_ok: bool                  # did the last result pass verification?
    qa_feedback: str             # specific problems found, fed back to the agent on retry
    qa_retries: int              # how many regeneration attempts so far
    qa_exhausted: bool           # ran out of retries; result accepted but flagged unverified

    # --- QA / verification (Data agent) ---
    data_qa_ok: bool             # did the data result pass verification?
    data_qa_feedback: str        # specific problems, fed back to data agent on retry
    data_qa_retries: int         # how many data-agent regeneration attempts so far
    data_qa_exhausted: bool      # ran out of retries; result accepted but flagged unverified

    # --- control / safety ---
    steps: int                   # circuit breaker: how many supervisor hops so far
