"""
graph/supervisor.py
The supervisor graph, built with the low-level StateGraph API so every routing
decision is visible (not hidden inside a create_supervisor helper).

Flow:
    START -> supervisor -> (conditional) -> sql | data | ingest -> supervisor -> ... -> END

The supervisor classifies the request, routes to a worker, the worker runs and
writes its result back to state, control returns to the supervisor, which decides
whether more work is needed or we're done. A step counter caps the loop.
"""
from langgraph.graph import StateGraph, START, END
from llm import get_llm
from llm.agent_config import get_llm_for
from agents.sql_agent import run_sql_agent
from agents.data_agent import run_data_agent
from agents.ml_researcher import run_ml_researcher
from agents.critic import run_critic
from knowledge.problem_history import record_result, read_history
from tools.kernel import JupyterKernel
from tools.fixed_eda import eda_cells
from db_access.csv_export import export_query_to_csv
from tools.notebook_writer import write_notebook
from graph.state import AppState
from graph.qa import qa_node
from graph.data_qa import data_qa_node
from graph.synthesizer import synthesizer_node

MAX_STEPS = 5   # circuit breaker — the "most expensive mistake" guard. Never omit this.

# keywords that signal the user wants an uploaded file STORED in the database
_STORE_WORDS = ("store", "save", "ingest", "database", " db ", "into the table",
                "load it into", "load into", "put it in", "add to the db", "persist")

# The supervisor decides a route via a tool call, giving us a clean structured choice.
ROUTER_TOOL = [{
    "type": "function",
    "function": {
        "name": "route",
        "description": "Choose which specialist should handle the request, or finish.",
        "parameters": {
            "type": "object",
            "properties": {
                "destination": {
                    "type": "string",
                    "enum": ["sql", "data", "ingest", "done"],   # grows as we add workers (mongo...)
                    "description": ("'sql' for database questions; 'data' for analysis/EDA/ML on data; "
                                    "'ingest' to load a user-uploaded CSV into the database; "
                                    "'done' when fully answered."),
                },
                "reason": {"type": "string", "description": "one sentence: why this destination"},
            },
            "required": ["destination", "reason"],
        },
    },
}]

SUPERVISOR_SYS = """You are the supervisor of a telecom data team.
Look at the request and the work done so far, then route to the right specialist.

Specialists available:
- sql: answers questions about the relational database by querying its tables.
- data: does data science IN A NOTEBOOK — EDA, charts, preprocessing, training ML models.
        If a request needs data FROM the database first AND THEN analysis/modeling,
        route to 'sql' first; once the data is fetched, route to 'data'.
- ingest: loads a user-uploaded CSV file INTO the database as a new table. Use this
        only when the user wants their uploaded file STORED/SAVED in the database.
        After ingestion the new table is queryable by 'sql'.

If the request has already been fully answered by prior work, route to 'done'.
Route to exactly one destination by calling the route tool."""


def _wants_store(request: str) -> bool:
    """Did the user ask to store/save the uploaded file in the database?"""
    r = f" {request.lower()} "
    return any(w in r for w in _STORE_WORDS)


def _is_analysis_request(request: str) -> bool:
    """Decide if the user wants ANALYSIS (explore/visualize, no model) vs MODELING
    (train/predict). The supervisor LLM classifies — more robust than keywords."""
    # fast path: explicit modeling verbs almost always mean modeling
    r = request.lower()
    if any(w in r for w in ("train", "predict", "model", "classif", "regress", "forecast")):
        return False
    llm = get_llm_for("supervisor")
    resp = llm.generate([
        {"role": "system", "content":
         "Classify the user's data request as either 'analysis' (they want to explore, "
         "visualize, summarize, or understand the data — charts, EDA, correlations) or "
         "'modeling' (they want to train/build a predictive model). Reply with ONLY the "
         "single word: analysis OR modeling."},
        {"role": "user", "content": request},
    ])
    return (resp.text or "").strip().lower().startswith("analysis")


def _run_charts(kernel, target, run_name):
    """Run the deterministic core charts (analysis flow), returning the cells."""
    from agents.data_agent import Cell
    from tools.fixed_charts import chart_cells
    cells = []
    for phase, code in chart_cells(target):
        out = kernel.run(code)
        cells.append(Cell(code=code, phase=phase, output=out))
    return cells


def supervisor_node(state: AppState) -> dict:
    """Classify + route. Writes 'route' and 'reason' to state. Increments the step counter."""
    steps = state.get("steps", 0) + 1
    if steps > MAX_STEPS:                              # circuit breaker fires
        return {"route": "done", "reason": "max steps reached", "steps": steps}

    # --- Uploaded-file handling (intent-aware) -----------------------------------
    # Two distinct modes, detected from the typed request:
    #   (a) STORE -> ingest the file into the DB first, THEN answer the rest normally.
    #   (b) otherwise -> analyze/train on the file DIRECTLY (the data agent reads it).
    if state.get("upload_path"):
        wants_store = _wants_store(state["request"])
        ingested = state.get("ingest_result") is not None
        has_data = "data_result" in state

        if wants_store and not ingested:
            return {"route": "ingest",
                    "reason": "user wants the uploaded file stored in the database",
                    "steps": steps}

        if not wants_store:
            # pure analyze/train on the file — no DB involved
            if has_data:
                return {"route": "done", "reason": "uploaded-file analysis complete",
                        "steps": steps}
            return {"route": "data", "reason": "analyze the uploaded file directly",
                    "steps": steps}
        # else: wants_store AND already ingested -> fall through to LLM routing below,
        # which now sees the new table in the schema and decides query/analyze/done.

    llm = get_llm_for("supervisor")
    # summarize what's been done — INCLUDING whether each step actually succeeded.
    # (Reporting only "ran" let the supervisor advance on a FAILED sql_result.)
    done = []
    if state.get("ingest_result"):
        ir = state["ingest_result"]
        if ir.get("error"):
            done.append(f"Ingestion FAILED: {ir['error']}.")
        else:
            done.append(f"Ingestion succeeded: created table '{ir['table']}' "
                        f"({ir['rows']} rows). The SQL agent can now query it.")
    if "sql_result" in state:
        sql = state["sql_result"]
        if sql.get("error"):
            done.append(f"SQL agent FAILED: {sql['error']}. The data was NOT fetched — "
                        f"route to 'sql' to try again, do not proceed to analysis.")
        else:
            n = len(sql.get("rows") or [])
            done.append(f"SQL agent succeeded: fetched {n} rows.")
    if "data_result" in state:
        dr = state["data_result"]
        if dr.get("error"):
            done.append(f"Data agent had trouble: {dr['error']}.")
        else:
            done.append("Data agent succeeded (analysis/notebook complete).")
    done_so_far = "; ".join(done) if done else "Nothing yet."
    messages = [
        {"role": "system", "content": SUPERVISOR_SYS},
        {"role": "user", "content": f"Request: {state['request']}\n\nWork so far: {done_so_far}"},
    ]
    resp = llm.generate(messages, tools=ROUTER_TOOL)
    if not resp.wants_tool:                            # model didn't route -> be safe, finish
        return {"route": "done", "reason": "supervisor gave no route", "steps": steps}

    args = resp.tool_calls[0].arguments
    return {"route": args["destination"], "reason": args.get("reason", ""), "steps": steps}


def _combine_ingest_results(results: list[dict]) -> dict:
    """Merge per-sheet ingest outcomes into one ingest_result. Always keeps the full
    per-table detail under 'tables'; when there's exactly one entry (the normal CSV
    case, or a single selected Excel sheet), ALSO mirrors table/rows/columns/error at
    the top level so every existing single-table consumer (synthesizer.py,
    supervisor_node's own done-summary, app_ui.py) keeps working unchanged."""
    out = {"tables": results}
    ok = [r for r in results if not r.get("error")]
    failed = [r for r in results if r.get("error")]
    if len(results) == 1:
        out.update(results[0])
    elif ok and not failed:
        out["table"] = ", ".join(r["table"] for r in ok)
        out["rows"] = sum(r["rows"] for r in ok)
        out["columns"] = [c for r in ok for c in r["columns"]]
    elif failed and not ok:
        out["error"] = "; ".join(f"{r.get('sheet', '?')}: {r['error']}" for r in failed)
    # mixed success/failure: leave only 'tables' populated — callers checking plain
    # 'error'/'table' correctly see neither and should inspect 'tables' for detail.
    return out


def ingest_node(state: AppState) -> dict:
    """Load the uploaded file into Postgres as a new table (TRUSTED admin write), then
    control returns to the supervisor. The ingest tool GRANTs SELECT to the read-only
    agent role, so the SQL agent can immediately query the new table.
    CSV: ingests directly. Excel: ingests every sheet in state['selected_sheets'] (the
    UI is responsible for asking the user which sheet(s) when a workbook has more
    than one — this node does not guess). Before writing, a lightweight advisory call
    to agents.table_architect suggests a table name and column-type hints from a
    preview of the data; suggestions are only ever used after csv_ingest.py's own
    validation, the same trust boundary the SQL agent already uses for SQL."""
    import os
    import pandas as pd
    from db_access.csv_ingest import ingest_csv, ingest_excel
    from agents.table_architect import suggest_table_design

    path = state.get("upload_path")
    if not path:
        return {"ingest_result": {"error": "no uploaded file to ingest"}}
    ftype = state.get("file_type", "csv")

    def _advise(preview: "pd.DataFrame", sheet_name: str | None = None) -> dict:
        try:
            return suggest_table_design(
                source_name=os.path.basename(path),
                columns_and_types={c: str(dt) for c, dt in preview.dtypes.items()},
                sample_rows=preview.to_dict(orient="records"),
                sheet_name=sheet_name,
            )
        except Exception:
            return {"table_name": None, "column_type_overrides": {}, "note": ""}

    try:
        if ftype == "excel":
            sheets = state.get("selected_sheets") or []
            if not sheets:
                return {"ingest_result": {
                    "error": "this workbook has multiple sheets — select which sheet(s) "
                             "to store before ingesting"}}
            results = []
            for sheet in sheets:
                try:
                    preview = pd.read_excel(path, sheet_name=sheet, nrows=5)
                    hints = _advise(preview, sheet_name=sheet)
                    meta = ingest_excel(path, sheet, table=hints.get("table_name"),
                                         type_overrides=hints.get("column_type_overrides"))
                    meta["sheet"] = sheet
                    if hints.get("note"):
                        meta["advisor_note"] = hints["note"]
                    print(f"[ingest] sheet '{sheet}' -> table '{meta['table']}' "
                          f"({meta['rows']} rows)")
                    results.append(meta)
                except Exception as e:
                    results.append({"sheet": sheet, "error": str(e)})
            return {"ingest_result": _combine_ingest_results(results)}

        # CSV path
        try:
            preview = pd.read_csv(path, nrows=5)
            hints = _advise(preview)
        except Exception:
            hints = {"table_name": None, "column_type_overrides": {}, "note": ""}
        meta = ingest_csv(path, table=hints.get("table_name"),
                           type_overrides=hints.get("column_type_overrides"))
        if hints.get("note"):
            meta["advisor_note"] = hints["note"]
        print(f"[ingest] stored '{meta['table']}' ({meta['rows']} rows) — "
              f"SQL agent can now query it")
        return {"ingest_result": meta}
    except Exception as e:                             # IngestError or anything unexpected
        return {"ingest_result": {"error": str(e)}}


def sql_node(state: AppState) -> dict:
    """Wrap the existing SQL agent as a graph node. Writes its result into state.
    On a QA retry, passes the feedback so the agent knows what to fix."""
    feedback = state.get("qa_feedback") if not state.get("qa_ok", True) else None
    result = run_sql_agent(state["request"], feedback=feedback)
    return {"sql_result": result.__dict__}             # store the SQLResult as a dict


def _run_slug(request: str) -> str:
    """A unique, human-readable name for this run: first words of the request + a
    timestamp. Used to name the CSV and notebook so runs never overwrite each other
    (and a new problem can never silently reuse a stale CSV from an old one)."""
    import re
    from datetime import datetime
    words = re.findall(r"[a-z0-9]+", request.lower())[:4]
    base = "_".join(words)[:40] or "run"
    return f"{base}_{datetime.now().strftime('%m%d_%H%M%S')}"


def _upload_prelude(state: AppState, run_name: str) -> tuple[str, dict] | tuple[None, None]:
    """Upload -> Data handoff. The user provided a CSV or Excel file directly (no DB).
    Read it into the kernel as `df`. Returns (prelude_code, metadata).
    CSV: unchanged, single df. Excel: a workbook can have multiple sheets, so this
    loads every sheet in state['selected_sheets'] into its OWN dataframe (df_<sheet>),
    with `df` pointing at the first one for backward compatibility with code/EDA that
    assumes a single `df`. If the workbook has more than one sheet and none has been
    selected yet, this returns an error asking the UI to ask the user first — it never
    silently picks one sheet and drops the rest the way plain pd.read_excel() would."""
    import os
    import pandas as pd
    from db_access.csv_ingest import _safe_ident
    path = state.get("upload_path")
    if not path:
        return None, None
    if not os.path.exists(path):
        return None, {"error": f"uploaded file not found: {path}"}
    ftype = state.get("file_type") or ("excel" if path.lower().endswith((".xlsx", ".xls")) else "csv")

    if ftype != "excel":
        try:
            df = pd.read_csv(path)
        except Exception as e:
            return None, {"error": f"could not read uploaded file: {e}"}
        prelude = (
            "import pandas as pd\n"
            f"df = pd.read_csv(r'{path}')\n"
            "print('Loaded df from uploaded file:', df.shape)"
        )
        return prelude, {"path": os.path.abspath(path), "rows": len(df), "columns": list(df.columns)}

    # Excel: figure out which sheet(s) we're actually loading.
    try:
        all_sheets = pd.ExcelFile(path).sheet_names
    except Exception as e:
        return None, {"error": f"could not read Excel file: {e}"}
    sheets = state.get("selected_sheets") or None
    if not sheets:
        if len(all_sheets) > 1:
            return None, {"error": f"this workbook has {len(all_sheets)} sheets "
                                    f"{all_sheets} — select which sheet(s) to analyze first"}
        sheets = all_sheets   # single-sheet workbook: nothing to ask, just load it

    try:
        frames = {s: pd.read_excel(path, sheet_name=s) for s in sheets}
    except Exception as e:
        return None, {"error": f"could not read sheet(s) {sheets}: {e}"}

    # one python-safe variable per sheet (df_<sanitized_sheet_name>), de-duplicated the
    # same way csv_ingest.py de-dupes column names, so two oddly-named sheets can never
    # collide on the same variable.
    seen, var_of = {}, {}
    for s in sheets:
        base = f"df_{_safe_ident(s)}"
        if base in seen:
            seen[base] += 1
            base = f"{base}_{seen[base]}"
        else:
            seen[base] = 0
        var_of[s] = base

    lines = ["import pandas as pd"]
    for s, var in var_of.items():
        lines.append(f"{var} = pd.read_excel(r'{path}', sheet_name='{s}')")
    first_var = next(iter(var_of.values()))
    lines.append(f"df = {first_var}  # convenience alias to the first selected sheet")
    shapes = ", ".join(f"'{var}': {var}.shape" for var in var_of.values())
    lines.append(f"print('Loaded sheet(s):', {{{shapes}}})")
    prelude = "\n".join(lines)

    primary = frames[sheets[0]]
    return prelude, {
        "path": os.path.abspath(path),
        "rows": len(primary),
        "columns": list(primary.columns),
        "sheets": sheets,
        "sheet_variables": var_of,
    }


def _handoff_prelude(state: AppState, run_name: str) -> tuple[str, dict] | tuple[None, None]:
    """SQL -> Data handoff via CSV. The SQL agent's query result is exported to a
    full CSV file (no row cap), then the data agent's kernel reads that file.
    Returns (prelude_code, csv_metadata). The rows live only in the file + kernel,
    never in any LLM context. The CSV is uniquely named per run."""
    sql = state.get("sql_result")
    if not sql or sql.get("error") or not sql.get("sql"):
        return None, None
    try:
        meta = export_query_to_csv(sql["sql"], name=run_name)   # full result -> unique CSV
    except Exception as e:
        return None, {"error": f"CSV export failed: {e}"}

    # prelude: read the CSV into the kernel. df.info()/describe() come next (the agent's job).
    prelude = (
        "import pandas as pd\n"
        f"df = pd.read_csv(r'{meta['path']}')\n"
        "print('Loaded df from CSV:', df.shape)"
    )
    return prelude, meta


def _finalize_data_result(request, cells, summary, error, meta, prelude,
                          run_name, theory=None):
    """Write the (uniquely-named) notebook and build the data_result dict."""
    import os
    nb_path = write_notebook(request, cells, summary, f"session_{run_name}.ipynb")
    phases = list(dict.fromkeys(c.phase for c in cells if c.phase))
    all_code = "\n".join(c.code for c in cells)
    trained = ".fit(" in all_code and "train_test_split" in all_code
    # the REAL csv path comes from the export metadata (unique per run) — never a
    # hardcoded shared filename that a later run could overwrite or stale-read.
    csv_path = (meta or {}).get("path") if prelude else None

    dr = {
        "summary": summary, "n_cells": len(cells), "phases": phases,
        "trained_model": trained, "dataset_rows": meta.get("rows") if meta else None,
        "notebook": nb_path, "csv": csv_path, "had_data_handoff": prelude is not None,
        "error": error, "research_theory": theory,
    }
    if error is not None:
        dr["handoff_to_user"] = (
            f"The agent got stuck and stopped. You can take over: the data is at "
            f"{csv_path} and the notebook-so-far is at {os.path.abspath(nb_path)}. "
            f"Open the notebook, fix the failing step, and continue manually.")
    return dr


def _infer_target(request: str, columns: list[str]) -> str:
    """Figure out which column is the prediction target, generically (no hardcoding).
    Priority: (1) a column name explicitly in the request, (2) LLM pick from the column
    list, (3) last column as a last resort. Prefers exact word matches so 'predict the
    class column' picks 'class', not a loosely-related column."""
    import re
    req = request.lower()
    # 1a. exact whole-word column match in the request (strongest signal)
    for col in columns:
        if re.search(rf"\b{re.escape(col.lower())}\b", req):
            return col
    # 1b. substring match (weaker, but catches e.g. 'churn rate')
    for col in columns:
        if col.lower() in req:
            return col
    # 2. LLM fallback: which column is being predicted?
    try:
        llm = get_llm_for("supervisor")
        resp = llm.generate([
            {"role": "system", "content":
             "Given a user request and a list of dataframe columns, reply with ONLY the "
             "single column name (from the list) that is the prediction target. "
             "It MUST be one of the provided columns. No other text."},
            {"role": "user", "content": f"Request: {request}\nColumns: {columns}"},
        ])
        guess = (resp.text or "").strip().strip("'\"")
        if guess in columns:
            return guess
    except Exception:
        pass
    return columns[-1] if columns else "target"   # last resort


def _run_fixed_eda(kernel, target, prelude):
    """Run the deterministic EDA cells (no LLM) on the kernel. Returns
    (cells, eda_summary_dict). The prelude (data load) is recorded as cell 1 so the
    notebook stays reproducible. The last cell prints a JSON summary we parse out."""
    from agents.data_agent import Cell
    import json as _json
    cells = []
    # record the data-load prelude as the first visible cell (reproducibility)
    out = kernel.run(prelude)
    cells.append(Cell(code=prelude, phase="setup", output=out))

    summary = {}
    for phase, code in eda_cells(target):
        out = kernel.run(code)
        cells.append(Cell(code=code, phase=phase, output=out))
        # the final cell prints the JSON summary — capture it
        text = (out.stdout or "").strip()
        if text.startswith("{"):
            try:
                summary = _json.loads(text)
            except (ValueError, _json.JSONDecodeError):
                pass
    return cells, summary


def _table_from_sql(sql: str) -> str:
    """Extract the primary table name from a SELECT's FROM clause, for the history key.
    Handles schema-qualified names (public.insurance -> insurance) so the same table
    always produces the same key regardless of how the SQL agent wrote it."""
    import re
    # match optional schema prefix, capture the final table identifier
    m = re.search(r"\bfrom\s+(?:[a-zA-Z_][a-zA-Z0-9_]*\.)?([a-zA-Z_][a-zA-Z0-9_]*)",
                  sql or "", re.IGNORECASE)
    return m.group(1).lower() if m else "dataset"


def data_node(state: AppState) -> dict:
    """The Data agent as a graph node. For modeling tasks it runs a 3-phase flow on
    ONE shared kernel: EDA -> ML researcher -> guided modeling. The kernel keeps df
    and all EDA state alive across phases. For non-modeling tasks it runs once.
    On a data_qa retry, incorporates the verification feedback into the task."""
    run_name = _run_slug(state["request"])
    # If this is a retry triggered by data_qa, incorporate the feedback
    qa_feedback = state.get("data_qa_feedback") if not state.get("data_qa_ok", True) else None
    # Two front doors: an uploaded CSV/Excel file (no DB), or the SQL->CSV handoff.
    if state.get("upload_path"):
        prelude, meta = _upload_prelude(state, run_name)
    else:
        prelude, meta = _handoff_prelude(state, run_name)

    # If the export itself failed, STOP — do not let the agent run dataless and
    # invent data, and never fall back to a stale CSV from a previous run.
    if meta and meta.get("error"):
        return {"data_result": {
            "summary": f"Could not run analysis: {meta['error']}",
            "n_cells": 0, "notebook": None, "had_data_handoff": False,
            "error": meta["error"],
        }}

    sql = state.get("sql_result")
    if sql is not None and (sql.get("error") or not sql.get("sql")) and prelude is None:
        return {"data_result": {
            "summary": "Could not run analysis: the required data was not fetched.",
            "n_cells": 0, "notebook": None, "had_data_handoff": False,
            "error": "no input data",
        }}

    wants_model = any(w in state["request"].lower() for w in
                      ("train", "model", "predict", "classif", "regress"))

    # ---- ANALYSIS FLOW: explore + visualize, NO training (when intent is analysis) ----
    if prelude is not None and not wants_model and _is_analysis_request(state["request"]):
        target = _infer_target(state["request"], meta["columns"]) if meta.get("columns") else None
        k = JupyterKernel()
        try:
            # fixed EDA (reuses the deterministic profiler) + fixed core charts
            eda_cells_run, eda_summary = _run_fixed_eda(k, target, prelude)
            chart_cells_run = _run_charts(k, target, run_name)
            # a few LLM-chosen charts ON TOP (hybrid): let the data agent add custom views
            extra_task = (
                f"The DataFrame `df` is loaded and core charts already exist. Add 2-3 "
                f"ADDITIONAL insightful visualizations specific to THIS data "
                f"(columns: {meta['columns']}). Use matplotlib/seaborn. Do NOT train any "
                f"model. When done, finish.")
            extra = run_data_agent(extra_task, kernel=k, require_training=False)
            cells = eda_cells_run + chart_cells_run + extra.cells
            return {"data_result": _finalize_data_result(
                state["request"], cells, "Exploratory data analysis with visualizations.",
                extra.error, meta, prelude, run_name, None)}
        finally:
            k.shutdown()

    # ---- SPLIT FLOW: fixed EDA -> research -> guided modeling (modeling + data) ----
    if wants_model and prelude is not None:
        target = _infer_target(state["request"], meta["columns"])
        if state.get("upload_path"):
            import os
            dataset = os.path.splitext(os.path.basename(state["upload_path"]))[0].lower()
        else:
            dataset = _table_from_sql((state.get("sql_result") or {}).get("sql", ""))
        past = read_history(dataset, target)   # what we tried on this problem before
        k = JupyterKernel()
        try:
            # PHASE 1 — FIXED EDA (deterministic, NO LLM calls). Runs the standard
            # inspection cells and captures a structured JSON summary of the findings.
            eda_cells_run, eda_summary = _run_fixed_eda(k, target, prelude)

            # PHASE 2 — researcher reasons over the STRUCTURED findings + PAST attempts
            research = run_ml_researcher(state["request"], meta["columns"],
                                         eda_summary or "(EDA summary unavailable)",
                                         history=past)
            print("\n=== ML RESEARCHER GUIDANCE ===")
            print(research.guidance)
            print("\n=== THEORY (why these choices) ===")
            print(research.theory)
            print("(grounded in knowledge sections: "
                  + ", ".join(research.sections_used) + ")")
            if past:
                print("(informed by past attempts on this problem)")
            print()

            # PHASE 3 — guided modeling on the SAME kernel. The agent now has the POWER
            # to preprocess (drop columns, normalize, handle imbalance) based on the
            # findings — those are judgment calls, so the agent acts, guided by research.
            ttype = (eda_summary or {}).get("target_type", "classification")
            model_task = (
                f"The DataFrame `df` is already loaded and the fixed EDA has already run "
                f"(its findings are below). The target column to predict is '{target}'. "
                f"This is a {ttype.upper()} problem — use {ttype}-appropriate models and "
                f"metrics (if regression: regressors, RMSE/MAE/R^2; never classifiers).\n\n"
                f"EDA findings:\n{__import__('json').dumps(eda_summary, default=str)}\n\n"
                f"Expert guidance from the ML researcher:\n{research.guidance}\n\n"
                f"Now do the MODELING. You have full discretion to PREPROCESS first based "
                f"on the findings and guidance: drop unhelpful columns (e.g. high-cardinality "
                f"IDs), normalize/scale features if their ranges differ, encode categoricals, "
                f"and handle class imbalance. Then define X and y (y = the '{target}' column), "
                f"{'split with stratify=y' if ttype == 'classification' else 'split WITHOUT stratify (regression targets cannot be stratified)'}, "
                f"train the recommended scikit-learn models, tune the best, "
                f"and evaluate with the recommended metric.\n\n"
                f"CRITICAL — METRIC SCALE: if you transform the target (e.g. log-transform "
                f"'{target}'), you MUST inverse-transform the predictions (e.g. np.expm1) "
                f"BACK to the original units before computing and reporting the final "
                f"metric. The reported {('MAE/RMSE' if ttype == 'regression' else 'metric')} "
                f"must be in the target's ORIGINAL units (e.g. real dollars, not log-dollars), "
                f"so it is interpretable and comparable across runs. Report results.")
            model = run_data_agent(model_task, kernel=k, require_training=True, target=target)

            # PHASE 4 — CRITIC verifies the real result (not the agent's self-report),
            # then we RECORD the verified verdict to this problem's history so the next
            # run's researcher learns from it. This closes the learning loop.
            verdict = run_critic(eda_summary, model.cells)
            hist_path = record_result(dataset, target, verdict)
            print("=== CRITIC VERDICT (verified) ===")
            print(f"trained={verdict.trained} sound={verdict.sound} "
                  f"{verdict.metric_name}={verdict.metric_value}")
            print(verdict.assessment)
            print(f"(recorded to {hist_path})\n")

            cells = eda_cells_run + model.cells
            dr = _finalize_data_result(
                state["request"], cells, model.summary, model.error, meta, prelude,
                run_name, research.theory)
            dr["critic"] = {
                "trained": verdict.trained, "sound": verdict.sound,
                "metric": f"{verdict.metric_name}={verdict.metric_value}",
                "assessment": verdict.assessment,
            }
            return {"data_result": dr}
        finally:
            k.shutdown()

    # ---- SIMPLE FLOW: single pass (non-modeling, or no data handoff) ----
    task = state["request"]
    if prelude is not None:
        task = (f"The data is ALREADY LOADED in the kernel as a pandas DataFrame `df` "
                f"({meta['rows']} rows, columns: {meta['columns']}). DO NOT invent data. "
                f"Begin with df.shape, df.info(), df.describe().\n\nTask: {state['request']}")
    if qa_feedback:
        task += (f"\n\nIMPORTANT — PREVIOUS ATTEMPT FAILED VERIFICATION: {qa_feedback}\n"
                 f"Address these specific issues in this attempt.")
    result = run_data_agent(task, prelude=prelude)
    return {"data_result": _finalize_data_result(
        state["request"], result.cells, result.summary, result.error, meta, prelude,
        run_name)}


def route_decision(state: AppState) -> str:
    """Conditional edge: read state['route'], return the name of the next node.
    'done' goes to the synthesizer (compose the answer) before ending."""
    dest = state.get("route", "done")
    return dest if dest in ("sql", "data", "ingest") else "synthesizer"


def qa_decision(state: AppState) -> str:
    """Conditional edge after QA: retry the worker, or hand control back to supervisor.
    If QA failed AND retries remain, go back to 'sql'. Otherwise back to 'supervisor'."""
    if not state.get("qa_ok", True) and not state.get("qa_exhausted", False):
        return "sql"                                   # bounce back for a corrected attempt
    return "supervisor"                                # passed (or out of retries) -> reassess


def data_qa_decision(state: AppState) -> str:
    """Conditional edge after data_qa: retry the data agent, or hand back to supervisor.
    If data_qa failed AND retries remain, go back to 'data'. Otherwise to 'supervisor'."""
    if not state.get("data_qa_ok", True) and not state.get("data_qa_exhausted", False):
        return "data"                                  # bounce back for a corrected attempt
    return "supervisor"                                # passed (or out of retries) -> reassess


def build_graph():
    """Assemble nodes + edges into a compiled, runnable graph."""
    g = StateGraph(AppState)

    g.add_node("supervisor", supervisor_node)
    g.add_node("sql", sql_node)
    g.add_node("data", data_node)                      # the flagship data-science worker
    g.add_node("ingest", ingest_node)                  # user CSV -> database table
    g.add_node("qa", qa_node)                          # SQL result verification
    g.add_node("data_qa", data_qa_node)                # data result verification
    g.add_node("synthesizer", synthesizer_node)        # final answer composer

    g.add_edge(START, "supervisor")                    # entry: always start at the supervisor
    g.add_conditional_edges("supervisor", route_decision,
                            {"sql": "sql", "data": "data", "ingest": "ingest",
                             "synthesizer": "synthesizer"})
    g.add_edge("sql", "qa")                            # SQL results go through QA
    g.add_conditional_edges("qa", qa_decision, {"sql": "sql", "supervisor": "supervisor"})
    g.add_edge("data", "data_qa")                      # data results go through data_qa
    g.add_conditional_edges("data_qa", data_qa_decision,
                            {"data": "data", "supervisor": "supervisor"})
    g.add_edge("ingest", "supervisor")                 # after ingestion, reassess (then query it)
    g.add_edge("synthesizer", END)                     # synthesizer is the last stop

    return g.compile()


# a module-level compiled graph for convenience
app_graph = build_graph()
