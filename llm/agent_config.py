"""
llm/agent_config.py
Per-agent local-model routing, layered on top of the existing llm/providers.py
factory — NOTHING in providers.py or __init__.py changes. get_llm() already takes
a `model` kwarg and forwards it straight to OllamaProvider/OpenAIProvider; this file
just answers "which model should THIS agent use", so every agent keeps calling the
same get_llm() factory while quietly running its own dedicated local model.

WHY split by agent at all: a single global model is a bad fit here. The SQL agent
benefits from a code-tuned model that gets exact column names right; the data agent
needs solid code-gen across an iterative loop; the supervisor's classification calls
happen on every single hop, so a small/fast model keeps the system responsive; the
critic and synthesizer are doing closer-to-pure-reasoning tasks. One model size does
not serve all of those well.

DEFAULTS BELOW ARE A STARTING POINT, NOT A GUARANTEE — run `ollama list` and adjust
to match what's actually pulled on this machine before relying on this. Two ways to
change them, in priority order:
  1. Per-agent env var (no code change, no restart of other agents):
       AGENT_MODEL_SQL_AGENT=qwen2.5-coder:14b
       AGENT_PROVIDER_SQL_AGENT=openai          # e.g. fall one agent back to a cloud
                                                  # model while everything else stays local
  2. Edit AGENT_DEFAULTS below.
To go back to the old "one model for everything" behavior for a single call, pass an
explicit `provider=` argument into any run_*() function the way the codebase already
supports — that always wins over both of the above.
"""
import os
from llm import get_llm

# agent_name -> {"provider": ..., "model": ...}
AGENT_DEFAULTS: dict[str, dict[str, str]] = {
    # routing/intent classification — called on every supervisor hop, so prioritize
    # speed over depth; the task itself is a short multiple-choice classification.
    "supervisor": {"provider": "ollama", "model": "llama3.2:3b"},

    # natural-language -> SQL: a code-tuned model is noticeably more reliable about
    # exact column/table names than a general chat model.
    "sql_agent": {"provider": "ollama", "model": "qwen2.5-coder:7b"},

    # the iterative notebook-cell loop (write code -> run -> react to real output) —
    # needs solid code generation sustained across many turns.
    "data_agent": {"provider": "ollama", "model": "mistral:7b"},

    # judges real executed notebook output for soundness — closer to a reasoning/
    # judgment task than a generation task.
    "critic": {"provider": "ollama", "model": "llama3.1:8b"},

    # synthesizes EDA + static knowledge base + live web research into modeling
    # guidance — benefits from a larger-context, stronger-reasoning model.
    "ml_researcher": {"provider": "ollama", "model": "llama3.1:8b"},

    # composes the final natural-language answer from everything gathered.
    "synthesizer": {"provider": "ollama", "model": "llama3.1:8b"},

    # ADVISORY ONLY (see agents/table_architect.py): suggests a table name + column
    # type hints for ingestion. Similar profile to the SQL agent — a code/structured-
    # output-leaning model does better at this than a general chat model.
    "table_architect": {"provider": "ollama", "model": "qwen2.5:7b"},
}

# fallback for any agent name not listed above (shouldn't normally happen)
_FALLBACK = {"provider": "ollama", "model": "llama3.2:3b"}


def get_llm_for(agent_name: str):
    """Resolve and return the LLMProvider configured for `agent_name`.
    Lookup order: per-agent env var override > AGENT_DEFAULTS entry > _FALLBACK.
    This never raises for an unknown agent_name — it just falls back, so a typo'd
    agent_name degrades gracefully instead of crashing the whole request."""
    defaults = AGENT_DEFAULTS.get(agent_name, _FALLBACK)
    key = agent_name.upper().replace("-", "_")
    provider = os.getenv(f"AGENT_PROVIDER_{key}", defaults["provider"])
    model = os.getenv(f"AGENT_MODEL_{key}", defaults["model"])
    return get_llm(provider, model=model)
