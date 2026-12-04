#!/usr/bin/env bash
# Run one protocol (P1-P4) of the paper on an OpenAI GPT model through the Codex CLI, without working tools.
#
#   PROTOCOL=p2 MODEL=gpt-6.2-sol ./llm/run_codex.sh
#   PROTOCOL=p1 MODEL=gpt-6.2-astra EFFORT=high ./llm/run_codex.sh
#   continue after an interruption:  PROTOCOL=p2 MODEL=... SID=<thread id> START=7 ./llm/run_codex.sh
#
# Same task texts and chunk files as llm/run_cli.sh (Claude). Differences:
#  - Tools: the user config is ignored (no plugins, no MCP servers) and every tool feature is switched off,
#    including the code-mode host, so a tool call fails closed; the sandbox is read-only and the working
#    directory is an empty folder. The "No tools" rule of the task text is kept. Every turn is logged as
#    JSONL (turnNN.jsonl) and llm/audit_codex.py lists any tool call found in them.
#  - All chunks go into ONE Codex thread (codex exec, then codex exec resume <thread id>).
#
# Output:  runs/<protocol>_<tag>/reply.txt (all answers in order), turnNN.txt, turnNN.jsonl, task.txt, summary.txt
# Score:   python llm/score.py <protocol> runs/<protocol>_<tag>/reply.txt
set -euo pipefail
export PYTHONIOENCODING=utf-8   # model text may contain characters outside the Windows code page
cd "$(dirname "$0")/.."
ROOT=$(pwd)
PROTOCOL="${PROTOCOL:?set PROTOCOL=p1|p2|p3|p4|p2dw}"
MODEL="${MODEL:-gpt-6.2-sol}"
EFFORT="${EFFORT:-high}"            # model_reasoning_effort: low|medium|high|xhigh|max
LIMIT="${LIMIT:-5400}"              # seconds per turn
TAG="${TAG:-${MODEL}_${EFFORT}}"
START="${START:-1}"
SID="${SID:-}"
case "$PROTOCOL" in
  p1) TASK=llm/prompts/int4.txt;        N=0  ;;
  p2) TASK=llm/layerwise/int4/task.txt; D=llm/layerwise/int4; N=11 ;;
  p3) TASK=llm/fp32_direct/task.txt;    D=llm/fp32_direct;    N=19 ;;
  p4) TASK=llm/fp32_bn/task.txt;        D=llm/fp32_bn;        N=19 ;;
  p2dw) TASK=llm/dwsep/int4/task.txt; D=llm/dwsep/int4;     N=12 ;;   # depthwise-separable net, P2
  *) echo "unknown PROTOCOL $PROTOCOL"; exit 1 ;;
esac
OUT=$ROOT/runs/${PROTOCOL}_${TAG}
WORK=$ROOT/runs/.codex_empty_cwd
mkdir -p "$OUT" "$WORK"

CX=(codex exec --ignore-user-config --skip-git-repo-check -s read-only --json
    -m "$MODEL" -c "model_reasoning_effort=\"$EFFORT\"" -c 'web_search="disabled"'
    --disable shell_tool --disable unified_exec --disable apps --disable plugins --disable browser_use
    --disable browser_use_external --disable computer_use --disable sleep_tool --disable tool_suggest
    --disable skill_search --disable code_mode_host --disable multi_agent --disable goals
    --disable image_generation --disable view_image)
echo "protocol $PROTOCOL  model $MODEL  effort $EFFORT  -> $OUT"

# the exact first message: the task text, with file-reading delivery replaced by message delivery
python - "$PROTOCOL" "$TASK" "$N" <<'PY' > "$OUT/task.txt"
import re, sys
proto, path, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
t = open(path).read()
if proto == "p1":
    print(t)
    sys.exit()
t = re.sub(r"- No tools:.*?\n(?:  .*\n)*",
           "- No tools: no code execution, no calculator, no files, no internet. Do every computation in your own\n"
           "  reasoning and write the numbers directly.\n", t, count=1)
t = t.split("\nDELIVERY IN CHUNKS")[0] + "\n"
what = ("the edit lines for the rows of that chunk (nothing between the two lines if you make no edits)"
        if proto.startswith("p2") else "the ROW lines for ALL rows of that chunk")
t += f"""DELIVERY IN CHUNKS
The weight dump is delivered in {n} messages, one chunk per message, after this one. For EACH chunk message, write
{what} as plain text between a line "BEGIN CHUNK <k>" and a line "END CHUNK <k>", and nothing else. You may use
everything you have seen so far. After the last chunk I will ask for a short summary. Now reply only with the word
READY.
"""
print(t)
PY

last_msg() {  # last agent message of a JSONL event log
  python - "$1" <<'PY'
import json, sys
msg = ""
for line in open(sys.argv[1], encoding="utf-8", errors="replace"):
    try:
        e = json.loads(line)
    except ValueError:
        continue
    it = e.get("item") or {}
    if e.get("type") == "item.completed" and it.get("type") == "agent_message":
        msg = it.get("text", "")
print(msg)
PY
}

turn() {  # turn <label> <NN> <message file> [resume]
  local label="$1" nn="$2" msg="$3" mode="${4:-}"
  echo "== $label"
  local js="$OUT/turn$nn.jsonl"
  if [ "$mode" = resume ]; then
    (cd "$WORK" && timeout "$LIMIT" "${CX[@]}" resume "$SID" - < "$msg" > "$js" 2> "$OUT/turn$nn.err") || {
      echo "!! $label failed or timed out"; tail -c 1500 "$OUT/turn$nn.err"; exit 1; }
  else
    (cd "$WORK" && timeout "$LIMIT" "${CX[@]}" - < "$msg" > "$js" 2> "$OUT/turn$nn.err") || {
      echo "!! $label failed or timed out"; tail -c 1500 "$OUT/turn$nn.err"; exit 1; }
    SID=$(python -c "import json,sys
for l in open(sys.argv[1],encoding='utf-8',errors='replace'):
    try: e=json.loads(l)
    except ValueError: continue
    if e.get('type')=='thread.started': print(e['thread_id']); break" "$js")
    echo "thread $SID"; echo "$SID" > "$OUT/session.txt"
  fi
  last_msg "$js" > "$OUT/turn$nn.txt"
  [ -s "$OUT/turn$nn.txt" ] || { echo "!! $label returned no message"; tail -c 1500 "$js"; exit 1; }
}

if [ "$START" -le 1 ]; then
  turn "task" 00 "$OUT/task.txt"
  cat "$OUT/turn00.txt"
  if [ "$N" -eq 0 ]; then cp "$OUT/turn00.txt" "$OUT/reply.txt"; else : > "$OUT/reply.txt"; fi
else
  [ -n "$SID" ] || { echo "set SID to continue"; exit 1; }
  echo "continuing thread $SID at chunk $START"
fi
for k in $(seq -w "$START" "$N"); do
  [ "$N" -eq 0 ] && break
  turn "chunk $k/$N" "$k" "$ROOT/$D/chunk$k.txt" resume
  cat "$OUT/turn$k.txt" >> "$OUT/reply.txt"
  echo >> "$OUT/reply.txt"
  head -c 300 "$OUT/turn$k.txt"; echo " ..."
done
if [ "$N" -gt 0 ]; then
  echo "All chunks are done. Give a short summary of what you did and why. Do not repeat the edit or ROW lines." > "$OUT/summary_prompt.txt"
  turn "summary" 99 "$OUT/summary_prompt.txt" resume
  cp "$OUT/turn99.txt" "$OUT/summary.txt"
  cat "$OUT/summary.txt"
fi
python llm/audit_codex.py "$OUT"
echo "done. score: python llm/score.py $PROTOCOL $OUT/reply.txt"
