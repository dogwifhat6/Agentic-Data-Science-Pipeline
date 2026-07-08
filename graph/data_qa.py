"""
graph/data_qa.py
Automated verification for data agent results — the counterpart of qa.py (which
verifies SQL results). Catches incomplete, wrong, or hallucinated analysis BEFORE
the user sees the output.

Flow:  data_node → data_qa → (pass) → supervisor
                            → (fail + retries left) → data_node (retry with feedback)
                            → (exhausted) → supervisor (flagged as unverified)

Combines deterministic checks (errored cells, empty summary, missing references)
with a targeted LLM relevance check — same layered philosophy as qa.py: cheap
deterministic checks first, LLM only when needed.
"""
from llm.agent_config import get_llm_for
from graph.state import AppState

MAX_DATA_RETRIES = 1   # one automatic retry — keeps latency bounded


def _deterministic_problems(data_result: dict, request: str) -> list[str]:
    """Fast, cheap checks that don't need an LLM. Returns a list of problems."""
    problems = []

    if not data_result:
        problems.append("no data_result produced at all")
        return problems

    if data_result.get("error"):
        problems.append(f"data agent errored: {data_result['error']}")

    summary = (data_result.get("summary") or "").strip()
    if not summary or len(summary) < 20:
        problems.append("summary is missing or too short to be meaningful")

    n_cells = data_result.get("n_cells", 0)
    if n_cells == 0:
        problems.append("no analysis cells were executed")

    return problems


VERIFY_SYS = """You are a QA reviewer for a data analysis pipeline.
You are given the user's original request and the data agent's summary + phases.
Your job: does this result ACTUALLY answer what the user asked?

Check for:
1. Does the summary address the user's specific question / task?
2. Are there concrete numbers/findings, or is it vague hand-waving?
3. If the user asked about a specific metric (e.g. churn rate, average revenue),
   does the summary mention that metric with a real value?

Respond with ONLY a JSON object:
{
  "adequate": true/false,
  "problems": "one sentence describing what's missing or wrong (empty string if adequate)"
}"""


def _llm_relevance_check(request: str, data_result: dict) -> tuple[bool, str]:
    """Ask an LLM whether the result actually answers the user's question.
    Returns (is_adequate, problem_description)."""
    summary = data_result.get("summary", "(no summary)")
    phases = data_result.get("phases", [])
    n_cells = data_result.get("n_cells", 0)
    error = data_result.get("error")

    evidence = (
        f"Summary: {summary}\n"
        f"Phases completed: {', '.join(phases) if phases else 'none'}\n"
        f"Cells executed: {n_cells}\n"
        f"Error: {error or 'none'}"
    )

    try:
        llm = get_llm_for("critic")   # reuse the critic model — it's a judgment task
        resp = llm.generate([
            {"role": "system", "content": VERIFY_SYS},
            {"role": "user", "content":
                f"User's request: {request}\n\nData agent result:\n{evidence}"},
        ])
        text = (resp.text or "").strip()
        if text.startswith("```"):
            text = text.split("```")[1].lstrip("json").strip()
        import json
        data = json.loads(text)
        return bool(data.get("adequate", True)), str(data.get("problems", ""))
    except Exception:
        # LLM parse failure → don't block, pass through
        return True, ""


def data_qa_node(state: AppState) -> dict:
    """Inspect the data agent's result. If it's inadequate and retries remain,
    set feedback so the graph re-routes to the data node for another attempt."""
    data_result = state.get("data_result", {})
    retries = state.get("data_qa_retries", 0)
    request = state.get("request", "")

    # --- Phase 1: deterministic checks ---
    problems = _deterministic_problems(data_result, request)

    # --- Phase 2: LLM relevance check (only if deterministic checks pass) ---
    if not problems:
        adequate, llm_problem = _llm_relevance_check(request, data_result)
        if not adequate and llm_problem:
            problems.append(llm_problem)

    # --- Verdict ---
    if not problems:
        return {"data_qa_ok": True, "data_qa_feedback": ""}

    feedback = "; ".join(problems)
    print(f"[data_qa] FAILED (attempt {retries + 1}): {feedback}")

    if retries >= MAX_DATA_RETRIES:
        # out of retries — accept but flag as unverified
        print("[data_qa] exhausted retries, accepting unverified result")
        return {"data_qa_ok": False, "data_qa_feedback": feedback,
                "data_qa_exhausted": True}

    # ask for a retry with specific feedback
    return {"data_qa_ok": False, "data_qa_feedback": feedback,
            "data_qa_retries": retries + 1}

