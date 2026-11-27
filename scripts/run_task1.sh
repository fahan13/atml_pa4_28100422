#!/usr/bin/env bash
source scripts/kaggle_common.sh
python -m scripts.check_environment --out results/env/kaggle_task1.json || exit 1
python -c "from huggingface_hub import snapshot_download; from common.utils import revisions; snapshot_download('Qwen/Qwen2.5-1.5B', revision=revisions()['model_base'])"
CUDA_VISIBLE_DEVICES=0 python -m tests.sanity_task1 > logs/task1_sanity.log 2>&1
tail -n 3 logs/task1_sanity.log
P="baseline,mag_s25,mag_s50,mag_s75,wanda_s25,wanda_s50,wanda_s75,wanda_24"
Q="q1_b8,q1_b4,q1_b3,awq_b8,awq_b4,awq_b3"
( CUDA_VISIBLE_DEVICES=0 python -m task1_compress.run --conditions $P >> logs/task1_prune.log 2>&1
  CUDA_VISIBLE_DEVICES=0 python -m task1_compress.select p3 >> logs/task1_prune.log 2>&1
  CUDA_VISIBLE_DEVICES=0 python -m task1_compress.run --conditions p3_s50,p3_s75 >> logs/task1_prune.log 2>&1 ) &
( CUDA_VISIBLE_DEVICES=1 python -m task1_compress.select q3 >> logs/task1_quant.log 2>&1
  CUDA_VISIBLE_DEVICES=1 python -m task1_compress.run --conditions $Q,q3_int4,q3_int3 >> logs/task1_quant.log 2>&1 ) &
watch_jobs 300 logs/task1_prune.log logs/task1_quant.log
for f in logs/task1_prune.log logs/task1_quant.log; do echo "== $f"; grep -a "^\[\|Error\|error" "$f" | tail -n 30; done
