"""
agents/ml_researcher.py
The ML researcher. Turns LOOKING into ADVICE — now GROUNDED, not free-associating.

Knowledge comes from three places, in priority order:
  1. STATIC knowledge base (knowledge/ml_knowledge.md) — the settled taxonomy of
     techniques (beginner -> advanced) per problem type. Sections are retrieved
     SELECTIVELY based on the EDA findings + the problem, so prompts stay small.
  2. EDA findings — what THIS data actually shows (structured dict from fixed EDA).
  3. WEB research — current practice, via the search tool (degrades gracefully).

Every synthesis is appended to knowledge/research_cache.md (the DYNAMIC file) so
findings accumulate and the researcher can also be used standalone, side by side
with a developer's own notebook (see research.py).
"""
import json
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass, field
from llm import get_llm
from llm.agent_config import get_llm_for
from tools.web_search import search_summary

KNOWLEDGE_DIR = Path(__file__).resolve().parent.parent / "knowledge"
STATIC_KB = KNOWLEDGE_DIR / "ml_knowledge.md"
DYNAMIC_CACHE = KNOWLEDGE_DIR / "research_cache.md"


@dataclass
class ResearchResult:
    guidance: str = ""                          # -> fed into the data agent's modeling phase
    theory: str = ""                            # -> shown to the user
    queries: list[str] = field(default_factory=list)
    search_used: bool = False
    sections_used: list[str] = field(default_factory=list)   # which KB sections grounded this


# ---------------- static knowledge retrieval ----------------

def _load_kb_sections() -> dict[str, str]:
    """Parse the static knowledge base into {section_name: text}. Empty dict if missing."""
    if not STATIC_KB.exists():
        return {}
    text = STATIC_KB.read_text(encoding="utf-8")
    sections = {}
    current, buf = None, []
    for line in text.splitlines():
        if line.startswith("## SECTION:"):
            if current:
                sections[current] = "\n".join(buf).strip()
            current, buf = line.split(":", 1)[1].strip(), []
        elif current:
            buf.append(line)
    if current:
        sections[current] = "\n".join(buf).strip()
    return sections


def _pick_sections(problem: str, eda) -> list[str]:
    """Deterministically choose which KB sections are relevant (max 4, for token
    economy). Driven by the EDA's target_type/imbalance and problem keywords."""
    p = problem.lower()
    eda = eda if isinstance(eda, dict) else {}
    picks = []

    # modality / problem-type (first slot)
    if any(w in p for w in ("image", "vision", "photo")):
        picks.append("image_vision")
    elif any(w in p for w in ("audio", "speech", "sound")):
        picks.append("audio")
    elif any(w in p for w in ("text", "nlp", "sentiment", "review")):
        picks.append("text_nlp")
    elif any(w in p for w in ("forecast", "time series", "time-series")):
        picks.append("time_series")
    elif "cluster" in p or "segment" in p or eda.get("target") is None and "unsupervised" in p:
        picks.append("clustering_unsupervised")
    elif eda.get("target_type") == "regression" or "regress" in p:
        picks.append("tabular_regression")
    else:
        picks.append("tabular_classification")

    # data-condition sections
    if eda.get("imbalance_ratio") is not None and eda["imbalance_ratio"] < 0.5:
        picks.append("imbalanced_data")
    if (eda.get("skewed_features") or eda.get("columns_with_missing")
            or eda.get("high_cardinality_categoricals") or eda.get("highly_correlated_pairs")):
        picks.append("feature_engineering_preprocessing")

    # always useful
    picks += ["evaluation_metrics", "hyperparameter_tuning"]
    # dedupe, cap at 4
    seen, out = set(), []
    for s in picks:
        if s not in seen:
            seen.add(s); out.append(s)
    return out[:4]


def _append_cache(problem: str, queries: list[str], guidance: str, theory: str):
    """Append this synthesis to the dynamic research file. Never let logging fail a run."""
    try:
        KNOWLEDGE_DIR.mkdir(exist_ok=True)
        entry = (f"\n### {datetime.now().strftime('%Y-%m-%d %H:%M')} | {problem[:90]}\n"
                 f"Queries: {queries}\n\nGuidance:\n{guidance}\n\nTheory:\n{theory}\n\n---\n")
        with open(DYNAMIC_CACHE, "a", encoding="utf-8") as f:
            f.write(entry)
    except Exception:
        pass


# ---------------- prompts ----------------

QUERY_SYS = """You plan web research for a machine-learning problem.
Given the task, the columns, and the EDA findings, output 2-3 SHORT web search
queries (3-7 words each) that would find current best practices for THIS specific
situation. Respond with ONLY a JSON array of query strings, nothing else."""

SYNTH_SYS = """You are a senior ML researcher advising a data scientist.
You are given: the task, the EDA findings for the actual data, an excerpt from an
authoritative KNOWLEDGE BASE (tiered beginner->advanced techniques), and snippets
from web research.

Ground your recommendations in the KNOWLEDGE BASE and the EDA findings first; use
the web snippets only for current/extra practice. Match technique difficulty to the
data (don't recommend deep learning for 2k tabular rows). If the EDA says the
target is regression, recommend regressors and regression metrics, NOT classifiers.

Produce a JSON object with these keys:
- "models": list of 2-4 specific models to try, with key arguments
- "preprocessing": list of concrete steps justified by the EDA findings (reference
  actual column names from the findings; do not invent columns)
- "metric": the single most appropriate evaluation metric and WHY (one sentence)
- "optimizations": list of tuning/optimization steps
- "theory": 3-5 plain-English sentences tying the data's characteristics to the
  recommended approach.

Respond with ONLY the JSON object, no preamble."""


def _llm_json(llm, system: str, user: str, fallback):
    resp = llm.generate([{"role": "system", "content": system},
                          {"role": "user", "content": user}])
    text = (resp.text or "").strip()
    if text.startswith("```"):
        text = text.split("```")[1].lstrip("json").strip() if "```" in text else text
    try:
        return json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return fallback


# ---------------- main entry ----------------

def run_ml_researcher(problem: str, columns: list[str], eda_summary,
                      provider: str | None = None, history: str = "") -> ResearchResult:
    """Research how best to model this problem. `eda_summary` may be the structured
    dict from the fixed EDA (preferred) or a plain string. `history` is the verified
    record of PAST attempts on this exact problem (from the critic) — used to repeat
    what worked and avoid what didn't. Returns grounded guidance + theory."""
    llm = get_llm(provider) if provider else get_llm_for("ml_researcher")

    # pick + load static knowledge BEFORE stringifying the EDA (we need the dict)
    section_names = _pick_sections(problem, eda_summary)
    kb = _load_kb_sections()
    kb_excerpt = "\n\n".join(f"[{s}]\n{kb[s]}" for s in section_names if s in kb)
    if not kb_excerpt:
        kb_excerpt = "[knowledge base not found — advise from general best practice]"

    eda_text = (json.dumps(eda_summary, indent=2, default=str)
                if isinstance(eda_summary, dict) else str(eda_summary))
    context = (f"Task: {problem}\n"
               f"Columns: {columns}\n"
               f"EDA findings:\n{eda_text}")
    # PAST ATTEMPTS on this exact problem (verified by the critic) — strongest signal:
    # repeat what worked, avoid what the critic flagged.
    if history:
        context += (f"\n\nPAST VERIFIED ATTEMPTS on this problem (repeat what worked, "
                    f"avoid what was flagged):\n{history}")

    # STEP 1 — decide what to search for
    queries = _llm_json(llm, QUERY_SYS, context, fallback=[f"{problem} best model"])
    if not isinstance(queries, list) or not queries:
        queries = [f"{problem} best machine learning model"]
    queries = [str(q) for q in queries[:3]]

    # STEP 2 — web research (deterministic; degrades gracefully)
    blocks, search_used = [], False
    for q in queries:
        summary = search_summary(q, max_results=4)
        if not summary.startswith("[search unavailable"):
            search_used = True
        blocks.append(f"Query: {q}\n{summary}")
    research_text = "\n\n".join(blocks)

    # STEP 3 — synthesize: EDA + static knowledge + web -> structured guidance
    synth = _llm_json(
        llm, SYNTH_SYS,
        f"{context}\n\nKNOWLEDGE BASE (authoritative excerpt):\n{kb_excerpt}\n\n"
        f"Web research results:\n{research_text}",
        fallback={})

    # LLMs don't reliably return the exact shape we asked for: a "models" list may
    # come back as strings, OR as dicts ({"name":..., "params":...}), OR nested.
    # Coerce ANY shape into readable text so assembly never crashes.
    def _as_lines(value) -> str:
        if value is None:
            return ""
        if isinstance(value, str):
            return value
        if isinstance(value, dict):
            # join the dict's values (e.g. {"name":"RF","params":"balanced"} -> "RF, balanced")
            return ", ".join(str(v) for v in value.values())
        if isinstance(value, (list, tuple)):
            return "; ".join(_as_lines(v) for v in value)
        return str(value)

    g = []
    if synth.get("models"):
        g.append("Models to try: " + _as_lines(synth["models"]))
    if synth.get("preprocessing"):
        g.append("Preprocessing: " + _as_lines(synth["preprocessing"]))
    if synth.get("metric"):
        g.append("Primary metric: " + _as_lines(synth["metric"]))
    if synth.get("optimizations"):
        g.append("Optimizations: " + _as_lines(synth["optimizations"]))
    guidance = "\n".join(g) if g else "No specific guidance produced; use standard practice."
    theory = _as_lines(synth.get("theory")) or "(no theory produced)"

    _append_cache(problem, queries, guidance, theory)   # the DYNAMIC file grows

    return ResearchResult(guidance=guidance, theory=theory, queries=queries,
                          search_used=search_used, sections_used=section_names)
