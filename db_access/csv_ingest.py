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


def ingest_csv(path: str, table: str | None = None, if_exists: str = "replace") -> dict:
    """Load a CSV into Postgres as a new table (as ADMIN), then GRANT SELECT to the
    read-only agent role. Returns metadata: {table, rows, columns}.
    `if_exists`: 'replace' (drop+recreate), 'append', or 'fail'."""
    if not os.path.exists(path):
        raise IngestError(f"file not found: {path}")
    try:
        df = pd.read_csv(path)
    except Exception as e:
        raise IngestError(f"could not read CSV: {e}")
    if df.empty:
        raise IngestError("CSV has no rows.")

    # table name from arg or file stem — always sanitized
    tbl = _safe_ident(table or os.path.splitext(os.path.basename(path))[0])

    # sanitize + de-duplicate column names (CSV headers can be anything / repeat)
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

    coldefs = ", ".join(f'"{c}" {_pg_type(dt)}' for c, dt in zip(cols, df.dtypes))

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


if __name__ == "__main__":
    # standalone smoke test, in the project's style: ingest a CSV, print metadata.
    #   python -m db_access.csv_ingest path/to/file.csv [table_name]
    import sys
    if len(sys.argv) < 2:
        print("usage: python -m db_access.csv_ingest <csv_path> [table_name]")
        raise SystemExit(1)
    meta = ingest_csv(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
    print(f"ingested -> table '{meta['table']}'  rows={meta['rows']}")
    print(f"columns: {meta['columns']}")
    print(f"(GRANTed SELECT to {AGENT_ROLE} — the SQL agent can now query it)")
