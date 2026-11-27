# Efficient Inference: Compression, Attention and Context Memory, Speculative Decoding

Programming Assignment 4 — EE-5102 / CS-6304, Advanced Topics in Machine Learning
Fahan Hassan Khan (28100422), LUMS

| Task | Topic | Models / data |
|------|-------|---------------|
| 1 | Pruning (magnitude, Wanda, non-uniform Wanda, 2:4) and weight-only quantization (RTN, AWQ-style, mixed precision) | Qwen2.5-1.5B (base); C4, WikiText-2, HellaSwag |
| 2 | Exact attention operators; MQAR with dense / sliding-window / dilated / linear attention; KV-cache eviction, quantization and hybrid retention | synthetic Q/K/V; course MQAR streams; Qwen2.5-1.5B-Instruct with the course retrieval prompts |
| 3 | Exact speculative sampling; off-policy and on-policy draft distillation | Qwen2.5-1.5B-Instruct (target), Qwen2.5-0.5B-Instruct (draft); GSM8K, course short-form prompts |

Seed 6304 everywhere unless a task prescribes additional seeds. Every number in the report is read from a file under `results/`.

## 1. Repository layout

```
common/          shared helpers (config, seeding, IO, timing, bootstrap)
task1_compress/  data.py, model.py (eligible projections, storage accounting), calib.py (layer-wise calibration),
                 prune.py, quant.py, methods.py (magnitude / Wanda / 2:4 / RTN / AWQ-style), select.py (P3 and Q3
                 sensitivity probes and allocation), evaluate.py (perplexity, HellaSwag), resources.py, run.py
task2_attn/      ops.py (dense / tiled online-softmax / SDPA attention), part_a.py (correctness, backends, timing),
                 mqar.py (MQAR models: dense, sliding window, dilated, ELU+1 linear, gated hybrid; training, evaluation,
                 resource sweep), kvquant.py (group-64 KV quantisation and bit packing), kvcache.py (FP16 reference,
                 sink+recent and question-aware eviction, INT4 token-wise and channel-K/token-V, FP16+INT2 hybrid)
task3_spec/      lm.py (KV-cache wrappers), sampler.py (exact speculative sampling), toy_test.py (Markov chi-square check),
                 lora.py, distill.py (off- and on-policy forward-KL distillation), banks.py (prefix banks), align.py
                 (KL / TV / acceptance on banks), speceval.py (speculative vs target-only timing, cost model), quality.py
tests/           unit tests on a tiny random Qwen2 and GPU sanity checks (outputs in results/sanity/)
scripts/         environment check and Kaggle run scripts
report/          figure and table scripts
results/         machine-readable results per task
logs/            console logs of every run
```

Model weights and other large outputs go to `outputs/` and are not committed. Raw datasets are not committed.
The final MQAR checkpoints (`outputs/task2/ckpt/*.pt`, 42 files), the Task 3 LoRA adapters and merged drafts
(`outputs/task3/`) are preserved in the outputs of the Kaggle notebooks that produced them.

## 2. Environment and data

GPU runs: Kaggle notebooks, 2× Tesla T4 (15 GB). Local work: Windows laptop (conda, Python 3.13, RTX 4060).

```bash
pip install -r requirements.txt          # pins transformers==4.57.1, huggingface_hub==0.36.2
git clone https://github.com/AbDu11aHHH/atml-pa4-datasets data/atml-pa4-datasets
python data/atml-pa4-datasets/scripts/setup_data.py --public
python -m scripts.check_environment
```

The upstream dataset and model revisions resolved by the course script are saved in
`results/data/local_source_revisions.json`; every model is loaded at the recorded revision.

## 3. Reproducing each task

### Task 1

```bash
python -m tests.sanity_task1                                   # enumeration, tied weights, AWQ rescaling identity
python -m task1_compress.run --conditions baseline,mag_s25,mag_s50,mag_s75,wanda_s25,wanda_s50,wanda_s75,wanda_24
python -m task1_compress.select p3                             # sensitivity probes + allocation chosen on the dev set
python -m task1_compress.select q3
python -m task1_compress.run --conditions p3_s50,p3_s75,q1_b8,q1_b4,q1_b3,awq_b8,awq_b4,awq_b3,q3_int4,q3_int3
```

`scripts/run_task1.sh` runs all of the above on two GPUs.

### Task 2

```bash
python -m task2_attn.part_a                         # A1-A3
python -m task2_attn.mqar --part check              # generator invariants, frozen test/dev validation, resource counts
python -m task2_attn.mqar --part train              # 14 configurations x seeds 6304, 6305, 6306
python -m task2_attn.mqar --part sweep              # forward-only kernel sweep, T = 256 ... 8192
python -m task2_attn.kvcache --part all             # C1 validation, C2-C5 on all 180 prompts, packed-cache systems benchmark
```

`scripts/run_task2.sh` runs all of the above on two GPUs.

### Task 3

```bash
python -m task3_spec.toy_test                       # 100,000-sample chi-square check and negative control
python -m task3_spec.banks teacher original_draft exact_spec_original_gamma4
python -m task3_spec.distill --method off --seed 6304   # also 6305; --method on for on-policy
python -m task3_spec.banks student_off_6304 student_off_6305 student_on_6304 student_on_6305
python -m task3_spec.speceval --drafts original,off_6304,off_6305,on_6304,on_6305
python -m task3_spec.speceval --drafts "" --extras  # fixed-64 throughput, unmerged adapter, cost model
python -m task3_spec.align
python -m task3_spec.quality
```

`scripts/run_task3.sh` runs all of the above on two GPUs.

### Figures and tables

```bash
python -m report.analysis_task1     # also analysis_task2, analysis_task3
```

These read only `results/` and write `report/figures/*.pdf|png`, `report/tables/*.tex` and `results/analysis/*.json`
(paired bootstrap intervals with 2,000 resamples).

## 4. Implementation notes and deviations

- All GPU work ran on Kaggle Tesla T4 (sm75): FlashAttention and cuDNN SDPA backends are unavailable there; the default
  SDPA kernel is the memory-efficient (cutlass) kernel. Pruned and quantised models run as dense FP16 tensors; packed
  sizes are computed from the stated formats.
- Task 3 prefix banks are generated with this repository's sampler (temperature 1, no top-k, no repetition penalty) using
  the course prompts, seed formula and position recipe, because the Qwen2.5-Instruct generation config applies a
  repetition penalty of 1.1 by default and the GPU step of the course script did not run.
- Task 1 Q3 selection keeps only non-uniform allocations as candidates; the uniform block-level knapsack solution is
  logged in `results/task1/selection/`.
- Task 2C question-aware selection is a simplified fixed SnapKV-style policy: one position set shared across layers and
  heads, scores from FP32 attention of the question-suffix queries (max-pooled, kernel 7).

## 5. Attribution

- Course data repository `AbDu11aHHH/atml-pa4-datasets` (data preparation, MQAR generator, retrieval prompts).
- HellaSwag prompt formatting and the `acc_norm` convention follow EleutherAI lm-evaluation-harness.
- Wanda (Sun et al., 2024), AWQ (Lin et al., 2024) and OWL (Yin et al., 2024) are re-implemented from the papers.
