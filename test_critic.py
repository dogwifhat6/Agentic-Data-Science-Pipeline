"""
test_critic.py  --  standalone test for the critic + per-problem history.

Runs the REAL critic (real LLM) against a saved notebook's cells, then writes and
reads back the per-problem history. Run on your machine where the LLM is reachable.

Usage:
    python test_critic.py <path-to-notebook.ipynb> <dataset> <target>
Example:
    python test_critic.py session_using_the_insurance_table_0615_152749.ipynb insurance charges
"""
import sys
import json
from dataclasses import dataclass


# minimal stand-in for the data agent's Cell, so the critic can read a saved notebook
@dataclass
class _Out:
    stdout: str = ""
    def summary_for_model(self):
        return self.stdout or "(no output)"

@dataclass
class _Cell:
    code: str
    output: _Out


def cells_from_notebook(path):
    """Rebuild lightweight cells (code + text output) from a saved .ipynb."""
    nb = json.load(open(path, encoding="utf-8"))
    cells = []
    for c in nb["cells"]:
        if c["cell_type"] != "code":
            continue
        code = "".join(c["source"])
        outs = []
        for o in c.get("outputs", []):
            if o.get("output_type") == "stream":
                outs.append("".join(o.get("text", [])))
            elif o.get("output_type") == "execute_result":
                outs.append("".join(o.get("data", {}).get("text/plain", [])))
        cells.append(_Cell(code=code, output=_Out(stdout=" ".join(outs))))
    return cells


def main():
    if len(sys.argv) < 4:
        print("usage: python test_critic.py <notebook.ipynb> <dataset> <target>")
        return
    nb_path, dataset, target = sys.argv[1], sys.argv[2], sys.argv[3]

    cells = cells_from_notebook(nb_path)
    print(f"loaded {len(cells)} code cells from {nb_path}")

    from agents.critic import run_critic
    # Detect target_type HONESTLY from the notebook's own data, not a hardcoded guess.
    # Look for the EDA summary the fixed-EDA cell printed (it contains target_type).
    eda = {"target": target}
    for c in cells:
        out = c.output.stdout
        if '"target_type"' in out:
            try:
                start = out.find("{")
                eda = json.loads(out[start:])
                break
            except (ValueError, json.JSONDecodeError):
                pass
    # fallback if no EDA summary found in the notebook: infer from distinct values
    if "target_type" not in eda:
        # crude: if the target column name suggests a count/amount it's likely regression,
        # but really we just mark unknown and let the critic judge from the cells.
        eda["target_type"] = "unknown (not found in notebook EDA)"
    print(f"target_type detected from notebook: {eda.get('target_type')}")
    print("\nrunning critic (real LLM)...")
    v = run_critic(eda, cells)

    print("\n=== CRITIC VERDICT ===")
    print("trained:        ", v.trained)
    print("metric:         ", v.metric_name, "=", v.metric_value)
    print("models tried:   ", v.models_tried)
    print("sound:          ", v.sound)
    print("assessment:     ", v.assessment)
    print("avoid next time:", v.avoid_next_time or "(nothing — result was good)")

    from knowledge.problem_history import record_result, read_history
    path = record_result(dataset, target, v)
    print(f"\nrecorded to: {path}")
    print("\n=== history the researcher would read next run ===")
    print(read_history(dataset, target))


if __name__ == "__main__":
    main()
