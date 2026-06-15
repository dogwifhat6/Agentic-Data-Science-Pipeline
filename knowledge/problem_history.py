"""
knowledge/problem_history.py
Per-problem experiment memory. Each distinct problem (dataset + target) gets its own
history file recording what was tried and how it did — VERIFIED by the critic, not
self-reported. Next run, the researcher reads this so it can repeat what worked or
avoid what didn't.

Key = "<dataset>__<target>", e.g. "transactions__class". A file at
knowledge/history/<key>.md accumulates one entry per run.
"""
import os
import re
from datetime import datetime

HISTORY_DIR = os.path.join("knowledge", "history")


def _safe_key(dataset: str, target: str) -> str:
    """Build a filesystem-safe problem key."""
    raw = f"{dataset}__{target}".lower()
    return re.sub(r"[^a-z0-9_]+", "_", raw)


def record_result(dataset: str, target: str, verdict, models_guidance: str = "") -> str:
    """Append a verified result entry to this problem's history file.
    `verdict` is a CriticVerdict. Returns the file path."""
    os.makedirs(HISTORY_DIR, exist_ok=True)
    key = _safe_key(dataset, target)
    path = os.path.join(HISTORY_DIR, f"{key}.md")

    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [
        f"## Run {stamp}",
        f"- Models tried: {', '.join(verdict.models_tried) or 'unknown'}",
        f"- Metric: {verdict.metric_name} = {verdict.metric_value}",
        f"- Trained: {verdict.trained} | Sound: {verdict.sound}",
        f"- Assessment: {verdict.assessment}",
    ]
    if verdict.avoid_next_time:
        lines.append(f"- AVOID NEXT TIME: {verdict.avoid_next_time}")
    lines.append("- Satisfaction: pending")   # you mark this via feedback later
    lines.append("")

    with open(path, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return path


def read_history(dataset: str, target: str, max_chars: int = 2000) -> str:
    """Return this problem's past-attempt history (most recent last), or '' if none.
    This is what the researcher reads to decide repeat-vs-explore."""
    key = _safe_key(dataset, target)
    path = os.path.join(HISTORY_DIR, f"{key}.md")
    if not os.path.exists(path):
        return ""
    text = open(path, encoding="utf-8").read()
    # keep it compact for the researcher's prompt — last max_chars
    return text[-max_chars:]
