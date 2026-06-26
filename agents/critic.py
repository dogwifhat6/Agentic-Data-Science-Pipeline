"""
agents/critic.py
The model critic — verifies the modeling result instead of trusting the agent's claim.

The data agent will report success it didn't earn (we've seen it call a 0.47 score
"good"). The critic reads the ACTUAL executed cell outputs from the notebook, extracts
the real metric, and judges whether the result is sound for the problem type. Its
verdict feeds (a) the honest final report and (b) the per-problem history memory, so
next run the researcher knows what was tried and whether to avoid it.

It judges from REAL outputs (executed numbers in the cells), never re-running or
trusting a self-report — same "verify, don't trust" principle as the rest of the system.
"""
import json
from dataclasses import dataclass, field
from llm import get_llm
from llm.agent_config import get_llm_for


@dataclass
class CriticVerdict:
    trained: bool = False                  # did a model actually train? (deterministic check)
    metric_name: str = ""                  # e.g. "MAE", "F1", "accuracy"
    metric_value: float | None = None      # the extracted real value
    models_tried: list[str] = field(default_factory=list)
    sound: bool = False                    # is the result meaningful for this problem?
    assessment: str = ""                   # plain-English judgment for the report
    avoid_next_time: str = ""              # guidance fed to the researcher next run


JUDGE_SYS = """You are a critical reviewer of a machine-learning result. You are given
the problem's EDA findings and the ACTUAL executed cells (code + their real outputs)
from a modeling notebook. Judge the result HONESTLY — do not assume success.

Assess:
1. Which models were actually trained (look for .fit and reported scores in outputs).
2. The primary metric and its real value (read it from the outputs, do not invent).
3. Whether the result is SOUND for this problem type. Watch for:
   - classification on an imbalanced target reporting only ACCURACY (misleading —
     a trivial model scores high; recall/F1/PR-AUC on the minority class is what matters)
   - a metric that indicates the target is essentially unpredictable / near-random
   - a model evaluated on the wrong kind of metric for its task type
4. If the result is weak or the approach was flawed, what should be tried DIFFERENTLY
   next time (specific, e.g. "use class_weight and evaluate on F1, not accuracy").

Respond with ONLY a JSON object:
{
  "trained": true/false,
  "metric_name": "...",
  "metric_value": number or null,
  "models_tried": ["...", "..."],
  "sound": true/false,
  "assessment": "2-3 sentence honest judgment a human can read",
  "avoid_next_time": "specific guidance for next run, or empty string if the result was good"
}"""


def run_critic(eda_summary, cells, provider: str | None = None) -> CriticVerdict:
    """Judge the modeling result from the real notebook cells."""
    # DETERMINISTIC pre-check: did a model actually train? (don't trust the LLM for this)
    all_code = "\n".join(getattr(c, "code", "") for c in cells)
    really_trained = ".fit(" in all_code

    # gather code + real outputs for the modeling cells (the evidence)
    evidence = []
    for c in cells:
        code = getattr(c, "code", "")
        out = c.output.summary_for_model() if hasattr(c, "output") else ""
        if ".fit(" in code or "score" in code.lower() or "metric" in code.lower() \
           or "mean_" in code.lower() or "report" in code.lower():
            evidence.append(f"CODE:\n{code}\nOUTPUT:\n{out}")
    evidence_text = "\n---\n".join(evidence)[:4000] or "(no modeling cells found)"

    if isinstance(eda_summary, dict):
        eda_summary = json.dumps(eda_summary, default=str)

    llm = get_llm(provider) if provider else get_llm_for("critic")
    resp = llm.generate([
        {"role": "system", "content": JUDGE_SYS},
        {"role": "user", "content": f"EDA findings:\n{eda_summary}\n\n"
                                     f"Executed modeling cells:\n{evidence_text}"},
    ])
    text = (resp.text or "").strip()
    if text.startswith("```"):
        text = text.split("```")[1].lstrip("json").strip()
    try:
        data = json.loads(text)
    except (ValueError, json.JSONDecodeError):
        data = {}

    # the deterministic check OVERRIDES the LLM on the binary "did it train" question
    return CriticVerdict(
        trained=really_trained,
        metric_name=str(data.get("metric_name", "")),
        metric_value=data.get("metric_value"),
        models_tried=data.get("models_tried", []) if isinstance(data.get("models_tried"), list) else [],
        sound=bool(data.get("sound", False)) and really_trained,
        assessment=str(data.get("assessment", "")) or ("No model was actually trained."
                                                        if not really_trained else "No assessment."),
        avoid_next_time=str(data.get("avoid_next_time", "")),
    )
