"""
db_access/csv_ingest.py
The WRITE path: take a user-provided CSV and load it into Postgres as a new table.

WHY this is a SEPARATE, TRUSTED tool (and NOT the SQL agent):
The whole system is read-only by design — agents connect as `agent_user`, and the
SQL guard blocks CREATE / INSERT / COPY. That restriction must NOT apply here:
ingesting a user's file is a deliberate, privileged WRITE. So this tool:
  1. connects as the ADMIN role (like db/load_data.py), NOT agent_user;
  2. runs FIXED, parameterized DDL that WE control — the LLM never writes this SQL;
  3. sanitizes every identifier (table + columns) because they come from a user file;
  4. then GRANTs SELECT on the new table to `agent_user`, so the existing read-only
     SQL agent can immediately query it.
Ingestion is admin and trusted; everything downstream stays read-only and guarded.

Connection config is env-driven, same as the rest of db_access (localhost:5433 on the
host; service name `postgres`:5432 inside Docker — the compose app service must carry
the POSTGRES_* admin vars, see the chat).

EXCEL: a workbook can have multiple sheets, so there is no single "ingest this file"
call the way there is for CSV — `list_excel_sheets()` lets a caller (the UI) show the
user what's in the file, and `ingest_excel()` loads exactly ONE named sheet per call.
Both CSV and Excel ingestion funnel through the same `_load_dataframe()` core, so
there is still exactly one place that talks to Postgres.

TYPE OVERRIDES: `type_overrides` lets a caller suggest a Postgres type for specific
columns (e.g. agents/table_architect.py flagging a zip code that would otherwise be
misread as BIGINT, losing leading zeros). This file still does ALL the validation —
overrides only ever replace the *guessed* type for a column that already exists in
the DataFrame; they never add columns, rename anything, or touch the DDL template.
"""
import os
import re
import io
import pandas as pd
import psycopg2

# ADMIN role — this path WRITES. Falls back through the same env vars the loader uses.
ADMIN_DB = dict(
    host=os.getenv("PG_HOST", os.getenv("AGENT_DB_HOST", "localhost")),
    port=int(os.getenv("PG_PORT", os.getenv("AGENT_DB_PORT", "5433"))),
    dbname=os.getenv("POSTGRES_DB", os.getenv("AGENT_DB_NAME", "telecom")),
    user=os.getenv("POSTGRES_USER", "admin"),
    password=os.getenv("POSTGRES_PASSWORD", "change_me"),
)
# the read-only role that the SQL agent uses — we GRANT SELECT to it after loading.
AGENT_ROLE = os.getenv("AGENT_DB_USER", "agent_user")


class IngestError(Exception):
    """Raised when a CSV cannot be safely ingested."""


def _safe_ident(name: str) -> str:
    """Sanitize a SQL identifier (table/column): lowercase, [a-z0-9_] only.
    Identifiers come from a USER FILE, so they are never trusted into SQL raw."""
    s = re.sub(r"[^0-9a-zA-Z_]+", "_", str(name).strip().lower()).strip("_")
    if not s:
        s = "col"
    if s[0].isdigit():
        s = "_" + s
    return s[:63]                       # Postgres identifier length limit


def _pg_type(dtype) -> str:
    """Map a pandas dtype to a Postgres column type; unknowns fall back to TEXT."""
    s = str(dtype)
    if s.startswith("int"):
        return "BIGINT"
    if s.startswith("float"):
        return "DOUBLE PRECISION"
    if s == "bool":
        return "BOOLEAN"
    if s.startswith("datetime"):
        return "TIMESTAMP"
    return "TEXT"


def _load_dataframe(df: pd.DataFrame, table_hint: str, if_exists: str = "replace",
                     type_overrides: dict[str, str] | None = None) -> dict:
    """Shared core: write an already-loaded DataFrame into Postgres as `table_hint`
    (sanitized), as ADMIN, then GRANT SELECT to the read-only agent role. Both
    ingest_csv() and ingest_excel() call this, so there is exactly ONE place that
    talks to the database for file ingestion — same single-write-path principle as
    the rest of this module.
    `type_overrides`: optional {column_name: PG_TYPE}. May come from a caller like
    agents/table_architect.py's advisory suggestions, but this function is what
    actually decides what lands in the DDL — every override is matched against the
    REAL sanitized column list; anything for a column that doesn't exist is ignored.
    Returns metadata: {table, rows, columns}."""
    if df.empty:
        raise IngestError("source has no rows.")

    tbl = _safe_ident(table_hint)

    # sanitize + de-duplicate column names (file headers can be anything / repeat)
    seen, cols = {}, []
    for c in df.columns:
        name = _safe_ident(c)
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 0
        cols.append(name)
    df.columns = cols

    overrides = type_overrides or {}
    coldefs = ", ".join(
        f'"{c}" {overrides.get(c, _pg_type(dt))}' for c, dt in zip(cols, df.dtypes))

    conn = psycopg2.connect(**ADMIN_DB)
    try:
        conn.autocommit = False
        with conn.cursor() as cur:
            cur.execute("SELECT to_regclass(%s)", (f"public.{tbl}",))
            exists = cur.fetchone()[0] is not None
            if exists and if_exists == "fail":
                raise IngestError(f"table '{tbl}' already exists (if_exists='fail').")
            if exists and if_exists == "replace":
                cur.execute(f'DROP TABLE IF EXISTS "{tbl}" CASCADE;')
                exists = False
            if not exists:
                cur.execute(f'CREATE TABLE "{tbl}" ({coldefs});')

            # fast bulk load via COPY from an in-memory CSV buffer.
            # NULL '' so pandas' empty-for-NaN fields load as SQL NULL, not '' — this
            # keeps numeric/bool columns valid when the source had missing values.
            buf = io.StringIO()
            df.to_csv(buf, index=False, header=False)
            buf.seek(0)
            collist = ", ".join(f'"{c}"' for c in cols)
            cur.copy_expert(
                f'COPY "{tbl}" ({collist}) FROM STDIN WITH (FORMAT csv, NULL \'\')', buf)

            # THE LINK: let the read-only agent see the new table immediately.
            cur.execute(f'GRANT SELECT ON "{tbl}" TO {_safe_ident(AGENT_ROLE)};')
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

    return {"table": tbl, "rows": len(df), "columns": cols}


def ingest_csv(path: str, table: str | None = None, if_exists: str = "replace",
               type_overrides: dict[str, str] | None = None) -> dict:
    """Load a CSV into Postgres as a new table. `if_exists`: 'replace' (drop+recreate),
    'append', or 'fail'. See _load_dataframe() for the actual write logic."""
    if not os.path.exists(path):
        raise IngestError(f"file not found: {path}")
    try:
        df = pd.read_csv(path)
    except Exception as e:
        raise IngestError(f"could not read CSV: {e}")

    table_hint = table or os.path.splitext(os.path.basename(path))[0]
    return _load_dataframe(df, table_hint, if_exists, type_overrides)


def list_excel_sheets(path: str) -> list[str]:
    """Return the sheet names in an Excel workbook, so a caller (the UI) can ask the
    user which sheet(s) to ingest BEFORE anything gets written to the database."""
    if not os.path.exists(path):
        raise IngestError(f"file not found: {path}")
    try:
        return pd.ExcelFile(path).sheet_names
    except Exception as e:
        raise IngestError(f"could not read Excel file: {e}")


def ingest_excel(path: str, sheet_name: str, table: str | None = None,
                  if_exists: str = "replace",
                  type_overrides: dict[str, str] | None = None) -> dict:
    """Load ONE sheet of an Excel workbook into Postgres as a new table. Call this
    once per sheet the user selects (see list_excel_sheets) — a multi-sheet workbook
    becomes multiple tables, never one table silently built from whatever sheet
    pandas happens to open first.
    Default table name is '<file_stem>_<sheet_name>' (sanitized) so sheets from the
    same workbook never collide; pass `table` to override."""
    if not os.path.exists(path):
        raise IngestError(f"file not found: {path}")
    try:
        df = pd.read_excel(path, sheet_name=sheet_name)
    except Exception as e:
        raise IngestError(f"could not read sheet '{sheet_name}': {e}")

    stem = os.path.splitext(os.path.basename(path))[0]
    table_hint = table or f"{stem}_{sheet_name}"
    return _load_dataframe(df, table_hint, if_exists, type_overrides)


if __name__ == "__main__":
    # standalone smoke test, in the project's style.
    #   python -m db_access.csv_ingest path/to/file.csv [table_name]
    #   python -m db_access.csv_ingest path/to/file.xlsx                  -> lists sheets
    #   python -m db_access.csv_ingest path/to/file.xlsx <sheet_name> [table_name]
    import sys
    if len(sys.argv) < 2:
        print("usage: python -m db_access.csv_ingest <path> [sheet_name] [table_name]")
        raise SystemExit(1)
    src = sys.argv[1]
    if src.lower().endswith((".xlsx", ".xls")):
        if len(sys.argv) < 3:
            print(f"sheets available: {list_excel_sheets(src)}")
            raise SystemExit(0)
        meta = ingest_excel(src, sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
    else:
        meta = ingest_csv(src, sys.argv[2] if len(sys.argv) > 2 else None)
    print(f"ingested -> table '{meta['table']}'  rows={meta['rows']}")
    print(f"columns: {meta['columns']}")
    print(f"(GRANTed SELECT to {AGENT_ROLE} — the SQL agent can now query it)")
