"""Run one protocol (P1-P4) of the paper on DeepSeek V4 Pro through the DeepSeek API, without tools.

    python llm/run_deepseek.py p2                      # model deepseek-v4-pro, effort high
    python llm/run_deepseek.py p1 --tag deepseek-v4-pro_high_run2
    continue after an interruption: python llm/run_deepseek.py p2 --resume   (starts at the first chunk without answer)

Needs DEEPSEEK_API_KEY in the environment. Same task texts and chunk files as llm/run_codex.sh (the "No tools" rule
is kept, chunks are delivered one per message in one conversation). The request defines no tools at all, so the model
cannot call any; every response is checked for tool calls anyway. DeepSeek returns its reasoning text, which is saved
next to each answer (turnNN.reasoning.txt) but never sent back.

Output: runs/<protocol>_<tag>/  task.txt, turnNN.txt, turnNN.reasoning.txt, turnNN.json (usage, finish reason),
        reply.txt, summary.txt, audit.json (its existence marks a finished run)
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import requests

try:  # verify TLS against the operating system's certificate store (as curl does on Windows)
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

ROOT = Path(__file__).resolve().parents[1]
API = "https://api.deepseek.com/chat/completions"
TASKS = {"p1": ("llm/prompts/int4.txt", None, 0), "p2": ("llm/layerwise/int4/task.txt", "llm/layerwise/int4", 11),
         "p3": ("llm/fp32_direct/task.txt", "llm/fp32_direct", 19), "p4": ("llm/fp32_bn/task.txt", "llm/fp32_bn", 19)}


def task_text(proto):
    """The exact first message, built as in llm/run_codex.sh."""
    path, _, n = TASKS[proto]
    t = (ROOT / path).read_text()
    if proto == "p1":
        return t
    t = re.sub(r"- No tools:.*?\n(?:  .*\n)*",
               "- No tools: no code execution, no calculator, no files, no internet. Do every computation in your own\n"
               "  reasoning and write the numbers directly.\n", t, count=1)
    t = t.split("\nDELIVERY IN CHUNKS")[0] + "\n"
    what = ("the edit lines for the rows of that chunk (nothing between the two lines if you make no edits)"
            if proto == "p2" else "the ROW lines for ALL rows of that chunk")
    return t + f"""DELIVERY IN CHUNKS
The weight dump is delivered in {n} messages, one chunk per message, after this one. For EACH chunk message, write
{what} as plain text between a line "BEGIN CHUNK <k>" and a line "END CHUNK <k>", and nothing else. You may use
everything you have seen so far. After the last chunk I will ask for a short summary. Now reply only with the word
READY.
"""


def ask(messages, model, effort, max_tokens, retries=4):
    """One streamed chat completion -> (content, reasoning, usage, finish_reason, tool_calls)."""
    body = {"model": model, "messages": messages, "reasoning_effort": effort, "max_tokens": max_tokens,
            "stream": True, "stream_options": {"include_usage": True}}
    head = {"Authorization": f"Bearer {os.environ['DEEPSEEK_API_KEY']}", "Content-Type": "application/json"}
    for attempt in range(retries):
        try:
            content, reasoning, usage, finish, tools = [], [], {}, None, 0
            with requests.post(API, json=body, headers=head, stream=True, timeout=(30, 900)) as r:
                if r.status_code != 200:
                    raise RuntimeError(f"HTTP {r.status_code}: {r.text[:500]}")
                for line in r.iter_lines(decode_unicode=True):
                    if not line or not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    ev = json.loads(data)
                    if ev.get("usage"):
                        usage = ev["usage"]
                    for ch in ev.get("choices", []):
                        d = ch.get("delta") or {}
                        content.append(d.get("content") or "")
                        reasoning.append(d.get("reasoning_content") or "")
                        tools += len(d.get("tool_calls") or [])
                        finish = ch.get("finish_reason") or finish
            return "".join(content), "".join(reasoning), usage, finish, tools
        except (requests.RequestException, RuntimeError, json.JSONDecodeError) as ex:
            print(f"  attempt {attempt + 1} failed: {ex}", flush=True)
            time.sleep(30 * (attempt + 1))
    raise SystemExit("!! request failed after retries")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("protocol", choices=sorted(TASKS))
    ap.add_argument("--model", default="deepseek-v4-pro")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--tag")
    ap.add_argument("--max-tokens", type=int, default=384000)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    _, chunk_dir, n = TASKS[a.protocol]
    out = ROOT / "runs" / f"{a.protocol}_{a.tag or f'{a.model}_{a.effort}'}"
    out.mkdir(parents=True, exist_ok=True)
    task = task_text(a.protocol)
    (out / "task.txt").write_text(task, encoding="utf-8")
    msgs = [("task", "00", task)]
    msgs += [(f"chunk {k}/{n}", f"{k:02d}", (ROOT / chunk_dir / f"chunk{k:02d}.txt").read_text()) for k in range(1, n + 1)]
    if n:
        msgs.append(("summary", "99", "All chunks are done. Give a short summary of what you did and why. "
                                       "Do not repeat the edit or ROW lines."))
    history = []
    print(f"protocol {a.protocol}  model {a.model}  effort {a.effort}  -> {out}", flush=True)
    for label, nn, text in msgs:
        history.append({"role": "user", "content": text})
        done = out / f"turn{nn}.txt"
        if a.resume and done.exists() and done.read_text(encoding="utf-8").strip():
            history.append({"role": "assistant", "content": done.read_text(encoding="utf-8")})
            continue
        print(f"== {label}", flush=True)
        t0 = time.time()
        content, reasoning, usage, finish, tools = ask(history, a.model, a.effort, a.max_tokens)
        done.write_text(content, encoding="utf-8")
        (out / f"turn{nn}.reasoning.txt").write_text(reasoning, encoding="utf-8")
        (out / f"turn{nn}.json").write_text(json.dumps({"usage": usage, "finish_reason": finish, "tool_calls": tools,
                                                        "seconds": round(time.time() - t0)}, indent=1))
        print(f"   {finish}, {usage.get('completion_tokens')} output tokens, {round(time.time() - t0)} s; "
              + content[:200].replace("\n", " | "), flush=True)
        if not content.strip():
            raise SystemExit(f"!! {label} returned no answer (finish {finish})")
        history.append({"role": "assistant", "content": content})
    turns = sorted(out.glob("turn*.txt"))
    body = [p for p in turns if not p.name.endswith(".reasoning.txt") and p.stem not in ("turn99",)]
    if n == 0:
        (out / "reply.txt").write_text((out / "turn00.txt").read_text(encoding="utf-8"), encoding="utf-8")
    else:
        (out / "reply.txt").write_text("".join((out / f"turn{k:02d}.txt").read_text(encoding="utf-8") + "\n\n"
                                               for k in range(1, n + 1)), encoding="utf-8")
        (out / "summary.txt").write_text((out / "turn99.txt").read_text(encoding="utf-8"), encoding="utf-8")
    usage = {"input_tokens": 0, "cached_input_tokens": 0, "cache_write_input_tokens": 0, "output_tokens": 0,
             "reasoning_output_tokens": 0}
    calls, finishes = 0, []
    for j in sorted(out.glob("turn*.json")):
        d = json.loads(j.read_text())
        u = d["usage"]
        usage["input_tokens"] += u.get("prompt_tokens", 0)
        usage["cached_input_tokens"] += u.get("prompt_cache_hit_tokens", 0)
        usage["output_tokens"] += u.get("completion_tokens", 0)
        usage["reasoning_output_tokens"] += (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
        calls += d["tool_calls"] + (d["finish_reason"] == "tool_calls")
        finishes.append(d["finish_reason"])
    audit = {"turns": len(list(out.glob("turn*.json"))), "tool_calls": calls, "tools": [], "usage": usage,
             "finish_reasons": finishes, "errors": []}
    (out / "audit.json").write_text(json.dumps(audit, indent=1))
    print("audit", json.dumps(audit), flush=True)
    print(f"done. score: python llm/score.py {a.protocol} {out / 'reply.txt'}", flush=True)
    _ = body


if __name__ == "__main__":
    sys.exit(main())
