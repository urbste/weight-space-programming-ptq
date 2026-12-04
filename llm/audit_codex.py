"""Audit the JSONL event logs of a Codex run (llm/run_codex.sh) for tool calls and sum token usage.

python llm/audit_codex.py runs/<protocol>_<tag>

Every item that is not an agent message or a reasoning item counts as a tool call (command executions, file
changes, MCP or web calls, ...). Writes <run>/audit.json and prints a one-line summary.
"""
import json
import sys
from collections import Counter
from pathlib import Path

PASSIVE = {"agent_message", "reasoning", "error"}


def main():
    run = Path(sys.argv[1])
    tools, kinds, errors = [], Counter(), []
    usage = Counter()
    turns = 0
    for f in sorted(run.glob("turn*.jsonl")):
        turns += 1
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if e.get("type") == "turn.completed":
                usage.update({k: v for k, v in (e.get("usage") or {}).items() if isinstance(v, int)})
            it = e.get("item") or {}
            if e.get("type") != "item.completed" or not it:
                continue
            kinds[it.get("type")] += 1
            if it.get("type") == "error":
                errors.append({"turn": f.stem, "message": it.get("message", "")[:200]})
            elif it.get("type") not in PASSIVE:
                tools.append({"turn": f.stem, "item": {k: str(v)[:200] for k, v in it.items()}})
    out = {"turns": turns, "tool_calls": len(tools), "tools": tools, "item_types": dict(kinds),
           "errors": errors, "usage": dict(usage)}
    (run / "audit.json").write_text(json.dumps(out, indent=1))
    print(f"audit {run.name}: {turns} turns, {len(tools)} tool calls, usage {dict(usage)}")


if __name__ == "__main__":
    main()
