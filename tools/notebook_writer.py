"""
tools/notebook_writer.py
Turn the Data agent's cell history into a real .ipynb file.

An .ipynb is just JSON: a list of cells, each with a type, source, and outputs.
We translate our Cell objects into that schema, embedding captured charts as
real image outputs so they render when you open the notebook.

No nbformat dependency needed — we build the (well-documented) v4 structure directly.
"""
import json
import uuid
from pathlib import Path


def _cell_id() -> str:
    return uuid.uuid4().hex[:8]


def _code_cell(code: str, output) -> dict:
    """Build one notebook code cell with its outputs (stdout, result text, images)."""
    outputs = []
    if output.stdout.strip():
        outputs.append({
            "output_type": "stream", "name": "stdout",
            "text": output.stdout.splitlines(keepends=True),
        })
    if output.result.strip():
        outputs.append({
            "output_type": "execute_result", "execution_count": None,
            "data": {"text/plain": output.result.splitlines(keepends=True)},
            "metadata": {},
        })
    for img_b64 in output.images:                       # embed each chart as a real image output
        outputs.append({
            "output_type": "display_data",
            "data": {"image/png": img_b64},
            "metadata": {},
        })
    if output.error:
        outputs.append({
            "output_type": "error", "ename": "Error", "evalue": "",
            "traceback": output.error.splitlines(),
        })
    return {
        "cell_type": "code", "execution_count": None, "id": _cell_id(),
        "metadata": {}, "source": code.splitlines(keepends=True),
        "outputs": outputs,
    }


def _markdown_cell(text: str) -> dict:
    return {"cell_type": "markdown", "id": _cell_id(), "metadata": {},
            "source": text.splitlines(keepends=True)}


def _result_cell(code: str, result_text: str) -> dict:
    """A lightweight code cell for results that didn't come from the live kernel
    (e.g. the actual SQL query the SQL agent ran). The result is baked in as a
    pre-computed execute_result output, so opening the notebook shows the real
    answer without needing to re-run the cell against a database the reader may
    not have credentials for."""
    outputs = [{
        "output_type": "execute_result", "execution_count": None,
        "data": {"text/plain": result_text.splitlines(keepends=True)},
        "metadata": {},
    }] if result_text else []
    return {"cell_type": "code", "execution_count": None, "id": _cell_id(),
            "metadata": {}, "source": code.splitlines(keepends=True), "outputs": outputs}


def write_answer_notebook(state: dict, answer: str, path: str) -> str:
    """Ensure EVERY request produces a downloadable notebook, not just the ones that
    went through the data agent's live kernel.
    - If data_node already wrote a real notebook (full EDA/modeling run, with actual
      executed cells), this just appends the final synthesized answer as a closing
      cell on top of it — no duplicate work, the real cells stay exactly as executed.
    - Otherwise (a SQL-only or ingest-only request, which today produces no notebook
      at all) this builds a lightweight one from scratch: the request, what was
      stored/queried, and the final answer.
    Called once, at the very end, from synthesizer_node — so the download button in
    app_ui.py has exactly one place to look regardless of which path the supervisor
    took."""
    data = state.get("data_result") or {}
    existing_nb_path = data.get("notebook")

    if existing_nb_path and Path(existing_nb_path).exists():
        notebook = json.loads(Path(existing_nb_path).read_text(encoding="utf-8"))
    else:
        notebook = {
            "cells": [_markdown_cell(f"# Data Assistant Session\n\n"
                                      f"**Request:** {state.get('request', '')}")],
            "metadata": {
                "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python"},
            },
            "nbformat": 4, "nbformat_minor": 5,
        }

        ingest = state.get("ingest_result")
        if ingest:
            if ingest.get("error"):
                notebook["cells"].append(_markdown_cell(f"## Database storage\n\n❌ {ingest['error']}"))
            else:
                tables = ingest.get("tables") or [ingest]
                lines = ["## Database storage\n"]
                for t in tables:
                    if t.get("error"):
                        lines.append(f"- ❌ sheet `{t.get('sheet', '?')}`: {t['error']}")
                    else:
                        note = f" — _{t['advisor_note']}_" if t.get("advisor_note") else ""
                        lines.append(f"- stored table **`{t['table']}`** ({t['rows']} rows){note}")
                notebook["cells"].append(_markdown_cell("\n".join(lines)))

        sql = state.get("sql_result")
        if sql:
            if sql.get("error"):
                notebook["cells"].append(_markdown_cell(f"## SQL query\n\n❌ {sql['error']}"))
            else:
                notebook["cells"].append(_markdown_cell("## SQL query"))
                rows = sql.get("rows") or []
                preview = "\n".join(str(dict(r)) for r in rows[:20])
                if len(rows) > 20:
                    preview += f"\n... ({len(rows) - 20} more rows not shown)"
                notebook["cells"].append(_result_cell(sql.get("sql", ""), preview or "(no rows returned)"))

    if answer:
        notebook["cells"].append(_markdown_cell(f"## Final answer\n\n{answer}"))

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(notebook, indent=1), encoding="utf-8")
    return path


def write_notebook(task: str, cells: list, summary: str, path: str) -> str:
    """Write the full session to `path` as a .ipynb. Returns the path.
    Filters out blocked cells (guard rejections) and truncates excessively long
    outputs so the notebook stays concise and readable."""
    MAX_STDOUT_LINES = 50  # truncate verbose stdout beyond this

    nb_cells = [_markdown_cell(f"# Data Agent Session\n\n**Task:** {task}")]

    last_phase = None
    for c in cells:
        # Skip blocked cells — these are guard rejections, not meaningful analysis
        if hasattr(c, 'output') and c.output.error and '[blocked by guard]' in (c.output.error or ''):
            continue
        if c.phase and c.phase != last_phase:           # a header when the phase changes
            nb_cells.append(_markdown_cell(f"## Phase: {c.phase}"))
            last_phase = c.phase
        # Truncate verbose stdout in cell outputs for readability
        if hasattr(c, 'output') and c.output.stdout:
            lines = c.output.stdout.splitlines(keepends=True)
            if len(lines) > MAX_STDOUT_LINES:
                c.output.stdout = ''.join(lines[:MAX_STDOUT_LINES]) + \
                    f"\n... ({len(lines) - MAX_STDOUT_LINES} more lines truncated)\n"
        nb_cells.append(_code_cell(c.code, c.output))

    if summary:
        nb_cells.append(_markdown_cell(f"## Summary\n\n{summary}"))

    notebook = {
        "cells": nb_cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4, "nbformat_minor": 5,
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(notebook, indent=1), encoding="utf-8")
    return path

