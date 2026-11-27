#!/usr/bin/env bash
source scripts/kaggle_common.sh
python -m scripts.check_environment --out results/env/kaggle_task3.json || exit 1
python -c "
from huggingface_hub import snapshot_download
from common.utils import revisions
r = revisions()
snapshot_download('Qwen/Qwen2.5-1.5B-Instruct', revision=r['model_target'])
snapshot_download('Qwen/Qwen2.5-0.5B-Instruct', revision=r['model_draft'])"
CUDA_VISIBLE_DEVICES=0 python -m tests.sanity_task3 > logs/task3_sanity.log 2>&1
tail -n 2 logs/task3_sanity.log
( CUDA_VISIBLE_DEVICES="" python -m task3_spec.toy_test > logs/task3_toy.log 2>&1 ) &
( export CUDA_VISIBLE_DEVICES=0
  python -m task3_spec.banks teacher original_draft
  python -m task3_spec.distill --method off --seed 6304
  python -m task3_spec.distill --method off --seed 6305
  python -m task3_spec.banks student_off_6304 student_off_6305
  python -m task3_spec.speceval --drafts original,off_6304,off_6305 --tag A ) >> logs/task3_gpu0.log 2>&1 &
( export CUDA_VISIBLE_DEVICES=1
  python -m task3_spec.banks exact_spec_original_gamma4
  python -m task3_spec.distill --method on --seed 6304
  python -m task3_spec.distill --method on --seed 6305
  python -m task3_spec.banks student_on_6304 student_on_6305
  python -m task3_spec.speceval --drafts on_6304,on_6305 --tag B ) >> logs/task3_gpu1.log 2>&1 &
watch_jobs 600 logs/task3_gpu0.log logs/task3_gpu1.log
( CUDA_VISIBLE_DEVICES=0 python -m task3_spec.align >> logs/task3_align.log 2>&1 ) &
( export CUDA_VISIBLE_DEVICES=1
  python -m task3_spec.speceval --drafts "" --extras
  python -m task3_spec.quality ) >> logs/task3_extras.log 2>&1 &
watch_jobs 600 logs/task3_align.log logs/task3_extras.log
for f in logs/task3_*.log; do echo "== $f"; grep -a -i "error\|traceback\|done\|^\[" "$f" | tail -n 12; done
