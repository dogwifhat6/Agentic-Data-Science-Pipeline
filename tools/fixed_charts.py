"""
tools/fixed_charts.py
Deterministic core visualizations for the ANALYSIS flow (explore/charts requests).

Same philosophy as fixed_eda.py: the standard charts you'd make for ANY dataset are
fixed code (no LLM) — distributions, a correlation heatmap, categorical breakdowns,
and (if a target is named) target-vs-feature views. The agent can add a few
LLM-chosen charts ON TOP, but these core ones always run, reliably.

Dataset-agnostic: nothing assumes column names. `target` is optional (analysis
doesn't require a prediction target).
"""


def chart_cells(target: str | None = None) -> list[tuple[str, str]]:
    """Return (phase, code) cells for the standard EDA visualizations on `df`.
    Uses seaborn; falls back gracefully if a chart can't be drawn for this data."""
    cells = [
        ("charts", """# --- Setup plotting ---
import matplotlib.pyplot as plt
try:
    import seaborn as sns
    sns.set_theme(style='whitegrid')
    HAS_SNS = True
except Exception:
    HAS_SNS = False
    print('seaborn not available; using matplotlib only')"""),

        ("charts", """# --- Distributions of numeric features ---
import matplotlib.pyplot as plt
_num = df.select_dtypes(include='number')
if _num.shape[1]:
    n = min(_num.shape[1], 9)
    cols = list(_num.columns[:n])
    rows = (n + 2) // 3
    fig, axes = plt.subplots(rows, 3, figsize=(14, 3.2 * rows))
    axes = axes.flatten() if hasattr(axes, 'flatten') else [axes]
    for i, c in enumerate(cols):
        axes[i].hist(df[c].dropna(), bins=30, color='steelblue', edgecolor='white')
        axes[i].set_title(f'Distribution: {c}')
    for j in range(len(cols), len(axes)):
        axes[j].axis('off')
    plt.tight_layout(); plt.show()
else:
    print('no numeric features to plot')"""),

        ("charts", """# --- Correlation heatmap (numeric features) ---
import matplotlib.pyplot as plt
_num = df.select_dtypes(include='number')
if _num.shape[1] >= 2:
    corr = _num.corr()
    fig, ax = plt.subplots(figsize=(min(1.1 * len(corr) + 2, 12), min(1.0 * len(corr) + 2, 10)))
    if HAS_SNS:
        sns.heatmap(corr, annot=(len(corr) <= 12), fmt='.2f', cmap='coolwarm',
                    center=0, ax=ax, cbar_kws={'shrink': 0.8})
    else:
        im = ax.imshow(corr, cmap='coolwarm', vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=90)
        ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.columns)
        fig.colorbar(im)
    ax.set_title('Correlation heatmap'); plt.tight_layout(); plt.show()
else:
    print('not enough numeric features for a correlation heatmap')"""),

        ("charts", """# --- Categorical feature breakdowns ---
import matplotlib.pyplot as plt
_cat = [c for c in df.select_dtypes(include=['object', 'category']).columns
        if df[c].nunique() <= 15]   # skip high-cardinality (e.g. IDs)
if _cat:
    n = min(len(_cat), 6)
    cols = _cat[:n]
    rows = (n + 1) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(13, 3.5 * rows))
    axes = axes.flatten() if hasattr(axes, 'flatten') else [axes]
    for i, c in enumerate(cols):
        vc = df[c].value_counts().head(10)
        axes[i].bar(vc.index.astype(str), vc.values, color='darkseagreen')
        axes[i].set_title(f'Counts: {c}'); axes[i].tick_params(axis='x', rotation=45)
    for j in range(len(cols), len(axes)):
        axes[j].axis('off')
    plt.tight_layout(); plt.show()
else:
    print('no low-cardinality categorical features to plot')"""),
    ]

    if target:
        cells.append(
            ("charts", f"""# --- Target views: how features relate to '{target}' ---
import matplotlib.pyplot as plt
_t = df['{target}']
_num = df.select_dtypes(include='number').drop(columns=['{target}'], errors='ignore')
if _t.dtype == bool or _t.dtype == object or _t.nunique() <= 15:
    # categorical target -> show its distribution + a numeric feature split by it
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    _t.value_counts().plot(kind='bar', ax=axes[0], color='indianred')
    axes[0].set_title(f'Distribution of target: {target}')
    if _num.shape[1] and HAS_SNS:
        feat = _num.columns[0]
        sns.boxplot(x=_t.astype(str), y=df[feat], ax=axes[1])
        axes[1].set_title(f'{{feat}} by {target}')
    else:
        axes[1].axis('off')
    plt.tight_layout(); plt.show()
else:
    # continuous target -> scatter vs the most-correlated numeric feature
    if _num.shape[1]:
        corrs = _num.corrwith(_t).abs().sort_values(ascending=False)
        feat = corrs.index[0]
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.scatter(df[feat], _t, alpha=0.4, color='slateblue')
        ax.set_xlabel(feat); ax.set_ylabel('{target}')
        ax.set_title(f'{target} vs {{feat}} (most correlated feature)')
        plt.tight_layout(); plt.show()
    else:
        print('no numeric features to relate to the target')"""))

    return cells
