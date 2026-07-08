"""
graph/synthesizer.py
The final node. Turns raw worker results into one clean, grounded answer.

HARD RULE baked into the prompt: state ONLY what the data shows. No invented
numbers, no outside knowledge, no embellishment. A synthesizer that hallucinates
at the last step is worse than none — it undoes the QA work upstream.
"""
from llm import get_llm
from llm.agent_config import get_llm_for
from graph.state import AppState

SYNTH_SYS = """You write the final answer for a data assistant.
You are given the user's question and the raw results gathered by specialist agents.

Rules:
- Answer ONLY using the provided results. Do not invent or estimate any numbers.
- The SQL result rows are the ACTUAL data — if the answer is a value in those rows
  (e.g. a rate, count, or average), READ IT and report it. Do not say a value is
  missing if it appears in the result rows.
- If a file was stored in the database, confirm it plainly (table name + row count).
- Some results are labeled "VERIFIED" or "VERIFIED FACT" — these are derived from the
  actual code/data and OVERRIDE any "UNVERIFIED self-report". If a self-report claims
  something a verified fact contradicts, believe the VERIFIED fact and report honestly.
- Do not add outside knowledge, benchmarks, or industry comparisons.
- Be concise and direct. State the finding, with the actual figures from the data.
- If a result looks unverified or empty, say so plainly rather than guessing.
- Round long decimals sensibly (e.g. 0.42709... -> 42.7%)."""


def _format_results(state: AppState) -> str:
    """Collect whatever workers produced into a compact text block for the prompt."""
    parts = []

    ingest = state.get("ingest_result")
    if ingest:
        if ingest.get("error"):
            parts.append(f"Database ingestion error: {ingest['error']}")
        else:
            parts.append(f"VERIFIED: the uploaded file was stored in the database as table "
                         f"'{ingest['table']}' ({ingest['rows']} rows, columns: "
                         f"{ingest['columns']}). The SQL agent can now query this table.")

    sql = state.get("sql_result")
    if sql:
        if sql.get("error"):
            parts.append(f"SQL agent error: {sql['error']}")
        else:
            rows = sql.get("rows") or []
            parts.append(f"SQL query: {sql.get('sql')}")
            if rows:
                parts.append(f"Columns: {list(rows[0].keys())}")
                # SHOW THE ACTUAL VALUES. For an aggregate or small result these ARE
                # the answer. Rows are already capped upstream (guard LIMIT / fetchmany),
                # so context stays bounded; show up to 20 to keep the prompt compact.
                preview = rows[:20]
                parts.append("SQL result rows (the actual data — use these to answer):")
                for r in preview:
                    parts.append(f"  {dict(r)}")
                if len(rows) > len(preview):
                    parts.append(f"  ... ({len(rows) - len(preview)} more rows not shown)")
                parts.append("(If a full dataset was also exported for analysis, its true "
                             "total row count is reported below under the data agent — the "
                             "rows above may be only a preview, not the full count.)")
            else:
                parts.append("SQL query returned no rows.")
            if state.get("qa_exhausted"):
                parts.append("NOTE: this result did not pass verification — flag it as unverified.")

    data = state.get("data_result")
    if data:
        if data.get("error"):
            parts.append(f"Data agent could not complete: {data['error']}")
        else:
            parts.append(f"Data agent summary (UNVERIFIED self-report): {data.get('summary')}")
            if data.get("critic"):
                cr = data["critic"]
                parts.append(f"CRITIC VERDICT (VERIFIED — trust this over the self-report): "
                             f"trained={cr['trained']}, sound={cr['sound']}, {cr['metric']}. "
                             f"{cr['assessment']}")
            parts.append(f"Data agent ran {data.get('n_cells', 0)} notebook cells "
                         f"across phases: {', '.join(data.get('phases', [])) or 'n/a'}.")
            if data.get("dataset_rows"):
                parts.append(f"The analysis used the FULL dataset of {data['dataset_rows']} rows "
                             f"(not the 100-row preview).")
            if data.get("trained_model"):
                parts.append("VERIFIED: a model was actually trained (model.fit was called).")
            else:
                parts.append("VERIFIED FACT: NO model was trained (no model.fit in the code). "
                             "Do NOT claim a model was trained. Say analysis was done but "
                             "model training did not complete.")
            if data.get("notebook"):
                parts.append(f"Notebook saved to: {data['notebook']}")
            if data.get("csv"):
                parts.append(f"The dataset CSV is at: {data['csv']}")
            if data.get("handoff_to_user"):
                parts.append(f"IMPORTANT — TELL THE USER: {data['handoff_to_user']}")
            if state.get("data_qa_exhausted"):
                parts.append("NOTE: this data result did not pass automated verification — "
                             "flag it as unverified and mention that the user should double-check.")
    return "\n".join(parts) if parts else "No results were gathered."


def synthesizer_node(state: AppState) -> dict:
    """Compose the final answer from accumulated state, then write a downloadable
    notebook recording the request, what was done, and the answer — for EVERY
    request type, not just ones that went through the data agent's live kernel."""
    llm = get_llm_for("synthesizer")
    messages = [
        {"role": "system", "content": SYNTH_SYS},
        {"role": "user", "content":
            f"Question: {state['request']}\n\nResults gathered:\n{_format_results(state)}"},
    ]
    resp = llm.generate(messages)              # plain text generation, no tools
    answer = resp.text or "(no answer produced)"

    from graph.supervisor import _run_slug      # lazy import: supervisor.py imports
                                                  # THIS module, so this avoids a circular
                                                  # import at module load time
    from tools.notebook_writer import write_answer_notebook
    nb_path = write_answer_notebook(state, answer, f"session_{_run_slug(state['request'])}.ipynb")

    return {"answer": answer, "answer_notebook": nb_path}
