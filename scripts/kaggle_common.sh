#!/usr/bin/env bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
if [ -z "$PA4_DATA" ]; then
  LOCK=$(find /kaggle/input -name local_source_revisions.json 2>/dev/null | head -n 1)
  [ -n "$LOCK" ] && export PA4_DATA=$(dirname "$LOCK")
fi
echo "PA4_DATA=$PA4_DATA"
mkdir -p logs results/data
if [ -n "$PREV" ]; then
  for d in outputs results logs; do [ -d "$PREV/$d" ] && cp -rn "$PREV/$d" ./; done
fi
[ -n "$PA4_DATA" ] && cp "$PA4_DATA/local_source_revisions.json" results/data/ 2>/dev/null
watch_jobs() {
  while [ -n "$(jobs -rp)" ]; do
    sleep "${1:-300}"
    date
    for f in "${@:2}"; do echo "$f: $(grep -a -v -i 'warn\|deprecat\|absl\|cudart' "$f" | tail -n 1)"; done
  done
}
