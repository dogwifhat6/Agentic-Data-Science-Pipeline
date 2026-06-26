"""
agents/sql_agent.py
The first real worker. English question -> validated SQL -> results.

Flow:
  1. fetch the live schema (context engineering)
  2. ask the LLM for SQL (provider-agnostic via get_llm)
  3. guard the SQL (deterministic safety) BEFORE executing
  4. execute as the limited agent_user role
  5. return a structured result the synthesizer / UI can use
"""
import re
from dataclasses import dataclass
from llm import get_llm
from llm.agent_config import get_llm_for
from db_access.postgres import run_select, get_schema_text
from db_access.sql_guard import guard, UnsafeSQLError


def _tables_in_schema(schema: str) -> list[str]:
    """Extract table names from the schema text (lines like 'TABLE: name')."""
    # schema text lists each table; capture names after a 'TABLE'/'table_name' marker.
    names = set(re.findall(r"(?:TABLE|Table|table)\s*[:\-]?\s*([a-zA-Z_][a-zA-Z0-9_]*)", schema))
    # fallback: also grab tokens that look like 'public.<name>' if present
    names |= set(re.findall(r"\bpublic\.([a-zA-Z_][a-zA-Z0-9_]*)", schema))
    return [n for n in names if n]


def _named_table(question: str, tables: list[str]) -> str | None:
    """If the request explicitly names one of the real tables, return it."""
    q = question.lower()
    for t in tables:
        if re.search(rf"\b{re.escape(t.lower())}\b", q):
            return t
    return None


SYSTEM_TEMPLATE = """You are a PostgreSQL expert. You answer questions by querying
the database whose schema is given below. Do not assume any domain — work only from
the actual tables and columns in the schema.

Rules:
- SELECT queries only. Never modify data.
- Use only the tables and columns in the schema below.
- Choose the table(s) that best match what the question asks for. If the question
  names a table or a column, use THAT table — do not substitute a different one.
- Use JOINs via the listed foreign keys only when the answer genuinely spans tables.
- The request may also mention analysis, EDA, charts, or model training. That is
  NOT your job — IGNORE those parts. Your ONLY job is to fetch the relevant data.
  If the task is to train a model, return the FULL per-row data (all relevant
  columns from the right table), NOT an aggregate summary.
- ALWAYS return your query by calling the emit_sql tool. Never reply with prose or
  a markdown code block — only the tool call.

SCHEMA:
{schema}
"""

# The model returns SQL through this tool, giving us a clean structured string.
SQL_TOOL = [{
    "type": "function",
    "function": {
        "name": "emit_sql",
        "description": "Return the single PostgreSQL SELECT query that answers the question.",
        "parameters": {
            "type": "object",
            "properties": {
                "sql": {"type": "string", "description": "a single SELECT statement"},
                "explanation": {"type": "string", "description": "one sentence on what it does"},
            },
            "required": ["sql"],
        },
    },
}]


@dataclass
class SQLResult:
    """Structured output. Either rows (success) or an error string (handled failure)."""
    question: str
    sql: str | None = None
    explanation: str | None = None
    rows: list[dict] | None = None
    error: str | None = None


def run_sql_agent(question: str, provider: str | None = None, feedback: str | None = None) -> SQLResult:
    llm = get_llm(provider) if provider else get_llm_for("sql_agent")
    schema = get_schema_text()                           # 1. live schema context
    user_content = question
    if feedback:                                         # a QA retry: tell the model what was wrong
        user_content += (f"\n\nYour previous attempt had these problems: {feedback}. "
                         f"Fix them. Re-check column values and the calculation logic.")
    messages = [
        {"role": "system", "content": SYSTEM_TEMPLATE.format(schema=schema)},
        {"role": "user", "content": user_content},
    ]

    # 2. ask for SQL via tool call
    resp = llm.generate(messages, tools=SQL_TOOL)
    if not resp.wants_tool:
        return SQLResult(question, error=f"Model did not produce SQL. Said: {resp.text}")

    call = resp.tool_calls[0]
    raw_sql = call.arguments.get("sql", "")
    explanation = call.arguments.get("explanation")

    # 2b. DETERMINISTIC TABLE TARGETING: if the request explicitly named a real table
    # but the generated SQL doesn't reference it, the model picked the wrong table
    # (e.g. defaulting to a familiar schema). Don't trust it — force one retry that
    # must use the named table. Verify, don't instruct.
    wanted = _named_table(question, _tables_in_schema(schema))
    if wanted and not re.search(rf"\b{re.escape(wanted)}\b", raw_sql, re.IGNORECASE):
        retry_msgs = messages + [
            {"role": "assistant", "content": f"(generated SQL that did not use '{wanted}')"},
            {"role": "user", "content":
             f"Your query did not use the '{wanted}' table, but the request explicitly "
             f"refers to it. Re-write the query to select FROM the '{wanted}' table. "
             f"Use ONLY that table unless a JOIN is truly required."},
        ]
        resp = llm.generate(retry_msgs, tools=SQL_TOOL)
        if resp.wants_tool:
            call = resp.tool_calls[0]
            raw_sql = call.arguments.get("sql", "")
            explanation = call.arguments.get("explanation")

    # 3. GUARD before executing — this can raise, and that's the safe path
    try:
        safe_sql = guard(raw_sql)
    except UnsafeSQLError as e:
        return SQLResult(question, sql=raw_sql, error=f"Blocked by guard: {e}")

    # 4. execute as the limited role
    try:
        rows = run_select(safe_sql)
    except Exception as e:
        return SQLResult(question, sql=safe_sql, error=f"Execution error: {e}")

    # 5. structured success
    return SQLResult(question, sql=safe_sql, explanation=explanation, rows=rows)
