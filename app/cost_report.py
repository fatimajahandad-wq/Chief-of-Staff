"""Turn real token counts from a run into the cost numbers DECISIONS.md asks for.

Run after `pytest -s`:   python -m app.cost_report
(or point it at the live API's log:  python -m app.cost_report data/traces.jsonl)
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

from app.config import cost_usd

FLAGSHIP = "gpt-4.1"


def main(path: Path) -> None:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    rows = [r for r in rows if r.get("usage_by_node")]
    if not rows:
        sys.exit(f"No LLM workflows found in {path}. Run the live eval first (pytest -s with OPENAI_API_KEY).")

    by_intent = defaultdict(list)
    tiered_total = flagship_total = 0.0
    for r in rows:
        tiered = sum(cost_usd(u["model"], u["input_tokens"], u["output_tokens"]) for u in r["usage_by_node"])
        flagship = sum(cost_usd(FLAGSHIP, u["input_tokens"], u["output_tokens"]) for u in r["usage_by_node"])
        tin = sum(u["input_tokens"] for u in r["usage_by_node"])
        tout = sum(u["output_tokens"] for u in r["usage_by_node"])
        by_intent[r["intent"]].append((tin, tout, tiered, flagship, r["observability"]["latency_ms"]))
        tiered_total += tiered
        flagship_total += flagship

    n = len(rows)
    print(f"\nWorkflows analysed: {n}   (source: {path})\n")
    print(f"{'intent':<18}{'n':>3}{'avg in':>9}{'avg out':>9}{'avg tiered $':>15}{'avg gpt-4.1 $':>16}{'avg ms':>9}")
    for intent, xs in sorted(by_intent.items()):
        k = len(xs)
        print(f"{intent:<18}{k:>3}{sum(x[0] for x in xs)/k:>9.0f}{sum(x[1] for x in xs)/k:>9.0f}"
              f"{sum(x[2] for x in xs)/k:>15.6f}{sum(x[3] for x in xs)/k:>16.6f}{sum(x[4] for x in xs)/k:>9.0f}")
    per_tiered, per_flag = tiered_total / n, flagship_total / n
    print(f"\nAverage cost per workflow   tiered: ${per_tiered:.6f}   all-gpt-4.1: ${per_flag:.6f}")
    print(f"Projected for 10,000 msgs   tiered: ${per_tiered*10_000:.2f}      all-gpt-4.1: ${per_flag*10_000:.2f}"
          f"   ({per_flag/per_tiered:.1f}x more expensive)\n")


if __name__ == "__main__":
    default = Path(__file__).resolve().parent.parent / "tests" / "_eval_data" / "traces.jsonl"
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else default)
