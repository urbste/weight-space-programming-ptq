"""Audit of a Claude command-line run (llm/run_cli.sh): token usage incl. thinking tokens and any sign of tool use.

python llm/audit_cli.py runs/<run>   -> runs/<run>/audit.json (its existence marks a finished run)

Every turn is one `claude -p --output-format json` call with --tools "". A tool call would show up as an agentic loop
of more than one model iteration within a turn (usage.iterations; num_turns > 1 with a single iteration is an API
retry and is only listed), as a permission denial, or as a server tool request; all are counted.
The schema matches llm/audit_codex.py.
"""
import json
import sys
from pathlib import Path


def main(run):
    run = Path(run)
    files = sorted(run.glob("turn*.json")) + sorted(run.glob("summary.json"))
    usage = {"input_tokens": 0, "cached_input_tokens": 0, "cache_write_input_tokens": 0, "output_tokens": 0,
             "reasoning_output_tokens": 0}
    tool_calls, errors, cost, retried = 0, [], 0.0, []
    for f in files:
        d = json.loads(f.read_text(encoding="utf-8"))
        u = d.get("usage", {})
        cached = u.get("cache_read_input_tokens", 0)
        written = u.get("cache_creation_input_tokens", 0)
        usage["input_tokens"] += u.get("input_tokens", 0) + cached + written
        usage["cached_input_tokens"] += cached
        usage["cache_write_input_tokens"] += written
        usage["output_tokens"] += u.get("output_tokens", 0)
        usage["reasoning_output_tokens"] += (u.get("output_tokens_details") or {}).get("thinking_tokens", 0)
        st = u.get("server_tool_use") or {}
        tool_calls += sum(v for v in st.values() if isinstance(v, int))
        tool_calls += len(d.get("permission_denials") or [])
        # a tool call needs a second model iteration within the turn; num_turns alone also counts API retries
        its = u.get("iterations") or [None]
        tool_calls += max(0, len(its) - 1)
        if int(d.get("num_turns", 1)) > 1:
            retried.append(f.stem)
        cost += d.get("total_cost_usd", 0.0)
        if d.get("is_error"):
            errors.append({"turn": f.stem, "message": str(d.get("result"))[:300]})
    out = {"turns": len(files), "tool_calls": tool_calls, "tools": [], "usage": usage,
           "cost_usd": round(cost, 2), "errors": errors,
           "turns_with_num_turns_gt1_but_one_iteration": retried}
    (run / "audit.json").write_text(json.dumps(out, indent=1))
    print(run.name, json.dumps(out))


if __name__ == "__main__":
    main(sys.argv[1])
