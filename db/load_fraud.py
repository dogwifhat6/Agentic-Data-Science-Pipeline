# load_fraud.py  (put in db/, run once)
import pandas as pd
from sqlalchemy import create_engine
df = pd.read_csv('db/creditcard.csv')
df.columns = [c.lower() for c in df.columns]   # class, amount, time, v1..v28
engine = create_engine('postgresql+psycopg2://admin:admin_pw@localhost:5433/telecom')
df.to_sql('transactions', engine, if_exists='replace', index=False)
print('loaded', len(df), 'rows into transactions table')