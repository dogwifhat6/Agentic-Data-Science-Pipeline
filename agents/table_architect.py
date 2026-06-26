"""
agents/table_architect.py
ADVISORY-ONLY agent for the ingestion path. Looks at a source's columns, naive
inferred types, and a few sample rows, and suggests:
  - a clean, descriptive table name
  - column type OVERRIDES for cases the naive pandas-dtype guess gets wrong
    (e.g. a zip code or account ID that looks numeric but must stay TEXT or it
    loses leading zeros; a 0/1 flag that should be BOOLEAN, not BIGINT)
  - which sheet looks like the "real" data, when an Excel workbook is ambiguous

WHY THIS STAYS ADVISORY, NOT EXECUTIVE:
db_access/csv_ingest.py is the project's one privileged WRITE path, and its whole
design point is that the LLM never writes the DDL — only fixed, code-controlled SQL
runs against the database. Letting an LLM agent generate and execute its own
CREATE TABLE would break that boundary for the sake of this feature. So instead:
  1. this agent NEVER touches the database and NEVER constructs SQL;
  2. it returns a small dict of *suggestions*;
  3. db_access/csv_ingest.py re-validates every suggestion before using it — an
     unknown column name is ignored, a type string outside ALLOWED_PG_TYPES is
     ignored, exactly the same "LLM proposes, code disposes" pattern the SQL
     agent already uses with the SQL guard.
On any failure (model unreachable, bad/garbage response, anything) this returns a
safe empty suggestion — ingestion always works the old way as a fallback; this
agent can only ever make naming/typing nicer, never block a store.
"""
import json
from llm import get_llm
from llm.agent_config import get_llm_for

# Mirrors _pg_type()'s vocabulary in db_access/csv_ingest.py — kept in sync deliberately.
# A suggestion for any type outside this set is dropped before it ever reaches a query.
ALLOWED_PG_TYPES = {"BIGINT", "DOUBLE PRECISION", "BOOLEAN", "TIMESTAMP", "TEXT", "DATE"}

ADVISOR_TOOL = [{
    "type": "function",
    "function": {
        "name": "suggest_table_design",
        "description": "Suggest a table name and any column type overrides for ingesting this data.",
        "parameters": {
            "type": "object",
            "properties": {
                "table_name": {
                    "type": "string",
                    "description": "short, descriptive snake_case table name",
                },
                "column_type_overrides": {
                    "type": "object",
                    "description": ("map of column_name -> ONE of BIGINT / DOUBLE PRECISION / "
                                     "BOOLEAN / TIMESTAMP / TEXT / DATE. Include a column ONLY "
                                     "if the naive guess shown would be wrong (e.g. a zip/postal "
                                     "code or ID with leading zeros that looks numeric but must "
                                     "stay TEXT, or a 0/1 flag that should be BOOLEAN)."),
                },
                "note": {
                    "type": "string",
                    "description": "one short sentence of reasoning, or empty string",
                },
            },
            "required": ["table_name"],
        },
    },
}]

SYSTEM_TEMPLATE = """You are advising a deterministic database-ingestion tool. You do NOT
write SQL and you do NOT execute anything — the ingestion code makes the final call on
every suggestion you give. Your only job is to suggest:
1. A short, descriptive snake_case table name for this data.
2. Column type overrides, ONLY for columns where the naive guess below is likely wrong —
   most columns need NO override. Common cases worth overriding: an ID/zip/phone column
   that looks numeric but has (or could have) leading zeros -> TEXT; a column of only
   0/1 or true/false values that was guessed as a number -> BOOLEAN.
If nothing needs overriding, return an empty column_type_overrides object — that is the
expected answer most of the time.

Source: {source_name}{sheet_note}
Columns and naive inferred types: {columns_and_types}
Sample rows: {sample_rows}

Call suggest_table_design with your suggestion."""


def suggest_table_design(source_name: str, columns_and_types: dict[str, str],
                          sample_rows: list[dict], sheet_name: str | None = None,
                          provider: str | None = None) -> dict:
    """Returns {"table_name": str | None, "column_type_overrides": dict, "note": str}.
    NEVER raises — on any failure this returns a safe empty suggestion, so a caller can
    always do `hints = suggest_table_design(...)` and pass the result straight into
    ingest_csv()/ingest_excel() without any extra error handling on its end."""
    fallback = {"table_name": None, "column_type_overrides": {}, "note": ""}
    try:
        llm = get_llm(provider) if provider else get_llm_for("table_architect")
        sheet_note = f"\nSheet being ingested: {sheet_name}" if sheet_name else ""
        prompt = SYSTEM_TEMPLATE.format(
            source_name=source_name, sheet_note=sheet_note,
            columns_and_types=json.dumps(columns_and_types),
            sample_rows=json.dumps(sample_rows[:5], default=str))

        resp = llm.generate([{"role": "system", "content": prompt}], tools=ADVISOR_TOOL)
        if not resp.wants_tool:
            return fallback

        args = resp.tool_calls[0].arguments
        raw_overrides = args.get("column_type_overrides") or {}

        # DETERMINISTIC validation — same trust boundary as the SQL guard: an LLM
        # suggestion only survives if it names a column that's actually there AND a
        # type that's actually in our vocabulary. Anything else is silently dropped,
        # never raised, so a bad suggestion degrades to "no override" rather than
        # failing the whole ingest.
        safe_overrides = {
            col: str(t).upper()
            for col, t in raw_overrides.items()
            if col in columns_and_types and str(t).upper() in ALLOWED_PG_TYPES
        }

        table_name = args.get("table_name")
        if not isinstance(table_name, str) or not table_name.strip():
            table_name = None

        return {
            "table_name": table_name,
            "column_type_overrides": safe_overrides,
            "note": args.get("note", "") if isinstance(args.get("note"), str) else "",
        }
    except Exception:
        return fallback
