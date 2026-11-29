#!/bin/sh
# Inkling-2 loop layouts on the CPU backend, no GPU needed:
#   - the engine's layout and llama.cpp's converter layout (inkling2_loop: loop.count/start/end, blk.N.loop_msg_query)
#     carrying the same weights give identical logits;
#   - a file with loop tensors but no loop metadata, and a file with loop.varying set, are refused.
#   sh tools/check_inkling_loop_layouts.sh [BUILD_DIR]     (default: build; needs BUILD_DIR/ie-run)
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
B=${1:-build}
D=$B/loop-layouts
RUN=$B/ie-run
[ -x "$RUN" ] || RUN=$B/ie-run.exe
PY=${PYTHON:-python}
TOKENS=5,200,17,42,299,256
mkdir -p "$D"
"$PY" tools/make_tiny_inkling_gguf.py "$D/native.gguf" >/dev/null
"$PY" tools/make_tiny_inkling_gguf.py --llamacpp "$D/llamacpp.gguf" >/dev/null
"$PY" tools/make_tiny_inkling_gguf.py --omit-loop-keys "$D/nokeys.gguf" >/dev/null
"$PY" tools/make_tiny_inkling_gguf.py --llamacpp --varying "$D/varying.gguf" >/dev/null

"$RUN" "$D/native.gguf" --backend cpu --tokens $TOKENS --n 8 --dump-logits "$D/native.logits" >/dev/null 2>"$D/native.err"
"$RUN" "$D/llamacpp.gguf" --backend cpu --tokens $TOKENS --n 8 --dump-logits "$D/llamacpp.logits" >/dev/null 2>"$D/llamacpp.err"
cmp "$D/native.logits" "$D/llamacpp.logits" || { echo "FAIL: the llama.cpp layout's logits differ from the engine layout's"; exit 1; }
grep -q "inkling2: loop 3x over layers 2..6 (16 layer visits, 8 physical)" "$D/llamacpp.err" ||
  { echo "FAIL: the llama.cpp layout did not report its loop"; cat "$D/llamacpp.err"; exit 1; }

if "$RUN" "$D/nokeys.gguf" --backend cpu --tokens $TOKENS --n 1 >/dev/null 2>"$D/nokeys.err"; then
  echo "FAIL: loop tensors without loop metadata were accepted"; exit 1
fi
grep -q "loop tensors" "$D/nokeys.err" || { echo "FAIL: wrong refusal for a loop-less file"; cat "$D/nokeys.err"; exit 1; }
if "$RUN" "$D/varying.gguf" --backend cpu --tokens $TOKENS --n 1 >/dev/null 2>"$D/varying.err"; then
  echo "FAIL: loop.varying was accepted"; exit 1
fi
grep -q "variable-depth loop" "$D/varying.err" || { echo "FAIL: wrong refusal for loop.varying"; cat "$D/varying.err"; exit 1; }
echo "inkling2 loop layouts: ok (engine and llama.cpp layouts agree; loop-less and varying files refused)"
