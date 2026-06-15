"""
research.py  --  use the ML researcher STANDALONE, alongside your own notebook.

    python research.py "how should I model highly imbalanced fraud data"
    python research.py "which models for audio classification with little data"

It retrieves the relevant knowledge-base sections, does live web research,
prints grounded guidance + theory, and appends the findings to
knowledge/research_cache.md — the same dynamic file the in-pipeline researcher
uses, so everything you research accumulates in one place.
"""
import sys
from agents.ml_researcher import run_ml_researcher


def main():
    question = " ".join(sys.argv[1:])
    if not question:
        print('Usage: python research.py "your ML question here"')
        return
    print(f"Researching: {question}\n" + "-" * 60)
    res = run_ml_researcher(
        problem=question, columns=[],
        eda_summary="(no dataset loaded — advise generally for this problem)")
    print("Knowledge sections used:", ", ".join(res.sections_used))
    print("Web search used:", res.search_used, "| queries:", res.queries)
    print("\n=== GUIDANCE ===\n" + res.guidance)
    print("\n=== THEORY ===\n" + res.theory)
    print("\n(logged to knowledge/research_cache.md)")


if __name__ == "__main__":
    main()
