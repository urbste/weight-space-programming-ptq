"""Recover chunk answers whose JSONL event log was damaged during a run, and rebuild reply.txt from the turn files.

python llm/recover_turns.py runs/<run> N

Used once, for p2_gpt-6.2-sol_high (chunk 9) and p4_gpt-6.2-sol_high (chunk 14): a second runner process started by
mistake truncated those two log files while the real turn was still writing to them, so the log gained a run of
NUL bytes and the turn's text file came out empty. The model's answer itself is intact in the log. For every turn
whose .txt is empty, this rewrites it from the last agent message in its JSONL (NUL bytes removed), then rebuilds
reply.txt exactly as llm/run_codex.sh writes it (each chunk answer followed by a newline). No answer is edited.
"""
import json
import sys
from pathlib import Path


def last_message(path):
    msg = ""
    for line in path.read_text(encoding="utf-8", errors="replace").replace("\x00", "").splitlines():
        try:
            e = json.loads(line)
        except ValueError:
            continue
        it = e.get("item") or {}
        if e.get("type") == "item.completed" and it.get("type") == "agent_message":
            msg = it.get("text", "")
    return msg


def main(run, n):
    run = Path(run)
    for k in range(1, n + 1):
        txt, js = run / f"turn{k:02d}.txt", run / f"turn{k:02d}.jsonl"
        if txt.read_text(encoding="utf-8", errors="replace").strip():
            continue
        msg = last_message(js)
        if msg:
            txt.write_text(msg + "\n", encoding="utf-8")
            print(f"recovered {txt.name}: {len(msg)} chars")
        else:
            print(f"!! {txt.name} is empty and its log has no message")
    reply = "".join(
        (run / f"turn{k:02d}.txt").read_text(encoding="utf-8", errors="replace") + "\n" for k in range(1, n + 1))
    (run / "reply.txt").write_text(reply, encoding="utf-8")
    print("rebuilt", run / "reply.txt")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
