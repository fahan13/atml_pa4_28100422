#!/usr/bin/env bash
source scripts/kaggle_common.sh
python -m scripts.check_environment --out results/env/kaggle_task2.json || exit 1
python -c "from huggingface_hub import snapshot_download; from common.utils import revisions; snapshot_download('Qwen/Qwen2.5-1.5B-Instruct', revision=revisions()['model_target'])"
python -m task2_attn.mqar --part check > logs/task2_mqar_check.log 2>&1
tail -n 1 logs/task2_mqar_check.log
( CUDA_VISIBLE_DEVICES="" python -m task2_attn.mqar --part streams > logs/task2_streams.log 2>&1 ) &
( export CUDA_VISIBLE_DEVICES=0
  python -m task2_attn.part_a
  python -m task2_attn.mqar --part train --seeds 6304,6305 ) >> logs/task2_gpu0.log 2>&1 &
( export CUDA_VISIBLE_DEVICES=1
  python -m task2_attn.kvcache --part all
  python -m task2_attn.mqar --part train --seeds 6306
  python -m task2_attn.mqar --part sweep ) >> logs/task2_gpu1.log 2>&1 &
watch_jobs 600 logs/task2_gpu0.log logs/task2_gpu1.log logs/task2_streams.log
for f in logs/task2_*.log; do echo "== $f"; grep -a -i "error\|traceback\|^\[\|checks ok" "$f" | tail -n 15; done
