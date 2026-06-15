"""
db/load_insurance.py  --  load the Medical Insurance Cost CSV into Postgres.
Run once. Works from any directory (finds the CSV next to this script).

A REGRESSION dataset: target 'charges' is continuous. Used to test the system's
classification-vs-regression handling on a genuine regression problem.

Expects: db/insurance.csv
Standard Kaggle file (mirichoi0218/insurance) has columns:
    age, sex, bmi, children, smoker, region, charges
If your downloaded file has a different name, change CSV_NAME below.
"""
import os
import pandas as pd
from sqlalchemy import create_engine, text

CSV_NAME = "insurance.csv"          # <-- change if your downloaded file is named differently
TABLE = "insurance"

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, CSV_NAME)

if not os.path.exists(CSV):
    raise SystemExit(
        f"{CSV_NAME} not found at {CSV}\n"
        f"Download the Medical Insurance Cost dataset from Kaggle "
        f"(e.g. kaggle.com/datasets/mirichoi0218/insurance), and place the CSV in db/.\n"
        f"If your file has a different name, edit CSV_NAME at the top of this script.")

df = pd.read_csv(CSV)
df.columns = [c.lower() for c in df.columns]
print("read CSV:", df.shape, "| columns:", list(df.columns))

engine = create_engine("postgresql+psycopg2://admin:admin_pw@localhost:5433/telecom")
df.to_sql(TABLE, engine, if_exists="replace", index=False)
print(f"loaded {len(df)} rows into the '{TABLE}' table")

# GRANT must come AFTER to_sql — if_exists='replace' drops the table and its grants.
# (This is the exact bug that made the fraud table invisible to agent_user.)
with engine.connect() as conn:
    conn.execute(text(f"GRANT SELECT ON {TABLE} TO agent_user;"))
    conn.commit()
print(f"granted SELECT on {TABLE} to agent_user")
print("\nDone. Test with:")
print(f'  python test_supervisor.py "using the {TABLE} table, train a model to predict charges"')
