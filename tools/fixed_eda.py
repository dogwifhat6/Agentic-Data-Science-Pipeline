"""
tools/fixed_eda.py
Deterministic EDA — the operations we run on EVERY dataset, no LLM needed.

WHY: EDA on a fresh dataframe is the same handful of operations every time
(shape, dtypes, nulls, target distribution, stats, cardinality, correlations).
Generating those via ~10 LLM calls is wasteful, slow, non-deterministic, and the
exact place the agent keeps fumbling. We hardcode them instead.

DATASET-AGNOSTIC: nothing here assumes column names. The only variable is the
target column, slotted in by the caller. Works on fraud (V1..V28/class), telecom,
or any tabular dataset.

The block ends by building a JSON dict of findings -> that becomes the structured
input the ML researcher reasons over (it never sees the raw rows).
"""


def eda_cells(target: str) -> list[tuple[str, str]]:
    """Return a list of (phase, code) cells that perform fixed EDA on `df` for the
    given target column. These are injected into the notebook as real, runnable
    cells — readable by a human, and reproducible (no hidden state)."""
    t = target
    return [
        ("eda", f"""# --- Fixed EDA: shape & types ---
print("shape:", df.shape)
print("\\ndtypes:")
print(df.dtypes)
df.info()"""),

        ("eda", f"""# --- Fixed EDA: missing values ---
nulls = df.isnull().sum()
print("missing values per column (non-zero only):")
print(nulls[nulls > 0] if (nulls > 0).any() else "none")"""),

        ("eda", f"""# --- Fixed EDA: target distribution ('{t}') ---
print("target '{t}' value counts:")
print(df['{t}'].value_counts())
print("\\ntarget '{t}' proportions:")
print(df['{t}'].value_counts(normalize=True).round(4))"""),

        ("eda", f"""# --- Fixed EDA: numeric summary ---
print(df.describe())"""),

        ("eda", f"""# --- Fixed EDA: categorical cardinality ---
cat_cols = df.select_dtypes(include=['object', 'category']).columns
if len(cat_cols):
    print("categorical columns and their distinct-value counts:")
    print(df[cat_cols].nunique().sort_values(ascending=False))
else:
    print("no categorical (object) columns")"""),

        ("eda", f"""# --- Fixed EDA: top correlations with target '{t}' ---
import pandas as pd
_num = df.select_dtypes(include='number').copy()
# include the target as numeric if it isn't already (e.g. boolean/category)
if '{t}' not in _num.columns:
    try:
        _num['{t}'] = df['{t}'].astype('category').cat.codes
    except Exception:
        pass
if '{t}' in _num.columns and _num.shape[1] > 1:
    _corr = _num.corr()['{t}'].drop('{t}').abs().sort_values(ascending=False)
    print("top features correlated with '{t}':")
    print(_corr.head(10).round(3))
else:
    print("not enough numeric columns for correlation")"""),

        ("eda", f"""# --- Fixed EDA: data quality checks (duplicates, constant cols, skew) ---
import pandas as pd, numpy as np
_dups = int(df.duplicated().sum())
print("duplicate rows:", _dups)
_num = df.select_dtypes(include='number')
_const = [c for c in df.columns if df[c].nunique(dropna=False) <= 1]
print("constant/near-constant columns:", _const if _const else "none")
if _num.shape[1]:
    _skew = _num.skew(numeric_only=True).abs().sort_values(ascending=False)
    print("\\nmost-skewed numeric features (|skew|):")
    print(_skew.head(8).round(2))"""),

        ("eda", f"""# --- Fixed EDA: multicollinearity (highly correlated feature pairs) ---
import numpy as np, pandas as pd
_numf = df.select_dtypes(include='number').drop(columns=['{target}'], errors='ignore')
if _numf.shape[1] >= 2:
    _cm = _numf.corr().abs()
    _upper = _cm.where(np.triu(np.ones(_cm.shape), k=1).astype(bool))
    _pairs = [(a, b, round(_upper.loc[a, b], 3))
              for a in _upper.index for b in _upper.columns
              if pd.notnull(_upper.loc[a, b]) and _upper.loc[a, b] > 0.9]
    print("highly correlated feature pairs (>0.9):")
    print(_pairs if _pairs else "none")
else:
    print("not enough numeric features for multicollinearity check")"""),

        ("eda", f"""# --- Fixed EDA: target type (classification vs regression signal) ---
_t = df['{t}']
_n_unique = _t.nunique()
if _t.dtype == bool or _t.dtype == object or str(_t.dtype).startswith('category'):
    _ttype = "classification (categorical target)"
elif _n_unique <= 15:
    _ttype = f"likely classification ({{_n_unique}} distinct values)"
else:
    _ttype = f"likely regression (continuous, {{_n_unique}} distinct values)"
print("target type:", _ttype)"""),

        ("eda", f"""# --- Fixed EDA: target distribution chart ---
import matplotlib.pyplot as plt
plt.figure(figsize=(5, 3))
df['{t}'].value_counts().plot(kind='bar')
plt.title("Distribution of target: {t}")
plt.xlabel('{t}'); plt.ylabel('count'); plt.tight_layout()
plt.show()"""),

        ("eda", f"""# --- Fixed EDA: build structured summary (for the ML researcher) ---
import json, numpy as np
_nulls = df.isnull().sum()
_cat = df.select_dtypes(include=['object', 'category']).columns
_numf = df.select_dtypes(include='number').drop(columns=['{t}'], errors='ignore')
# feature-feature multicollinearity
_corr_pairs = []
if _numf.shape[1] >= 2:
    _cm = _numf.corr().abs()
    _u = _cm.where(np.triu(np.ones(_cm.shape), k=1).astype(bool))
    _corr_pairs = [[a, b, round(float(_u.loc[a, b]), 3)]
                   for a in _u.index for b in _u.columns
                   if pd.notnull(_u.loc[a, b]) and _u.loc[a, b] > 0.9]
# top correlations WITH the target (numeric features only) — a key signal for the researcher
_target_corr = {{}}
_numall = df.select_dtypes(include='number')
if '{t}' in _numall.columns and _numall.shape[1] > 1:
    _tc = _numall.corr()['{t}'].drop('{t}').abs().sort_values(ascending=False)
    _target_corr = {{k: round(float(v), 3) for k, v in _tc.head(10).items()}}
_skew = df.select_dtypes(include='number').skew(numeric_only=True).abs()
_skewed = [c for c in _skew.index if _skew[c] > 1.0]
# target type
_nu = df['{t}'].nunique()
if df['{t}'].dtype in (bool, object) or str(df['{t}'].dtype).startswith('category') or _nu <= 15:
    _ttype = "classification"
else:
    _ttype = "regression"
eda_summary = {{
    "n_rows": int(df.shape[0]),
    "n_columns": int(df.shape[1]),
    "columns": list(df.columns),
    "dtypes": {{c: str(dt) for c, dt in df.dtypes.items()}},
    "target": "{t}",
    "target_type": _ttype,
    "duplicate_rows": int(df.duplicated().sum()),
    "constant_columns": [c for c in df.columns if df[c].nunique(dropna=False) <= 1],
    "columns_with_missing": {{c: int(n) for c, n in _nulls.items() if n > 0}},
    "categorical_columns": list(_cat),
    "high_cardinality_categoricals": [c for c in _cat if df[c].nunique() > 20],
    "highly_correlated_feature_pairs": _corr_pairs,
    "top_correlations_with_target": _target_corr,
    "skewed_features": _skewed,
}}
# target description depends on the problem type — DON'T dump every value for regression
if _ttype == "classification":
    _vc = df['{t}'].value_counts(normalize=True)
    eda_summary["n_classes"] = int(_nu)
    eda_summary["class_distribution"] = _vc.round(4).to_dict()
    eda_summary["imbalance_ratio"] = round(float(_vc.min() / _vc.max()), 4) if len(_vc) > 1 else 1.0
else:
    _ts = df['{t}'].describe()
    eda_summary["target_stats"] = {{
        "min": round(float(_ts['min']), 2), "max": round(float(_ts['max']), 2),
        "mean": round(float(_ts['mean']), 2), "std": round(float(_ts['std']), 2),
        "skew": round(float(df['{t}'].skew()), 3),
    }}
print(json.dumps(eda_summary, indent=2, default=str))"""),
    ]
