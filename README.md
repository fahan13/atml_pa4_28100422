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
task2_attn/      (Task 2)
task3_spec/      (Task 3)
tests/           unit tests on a tiny random Qwen2 and GPU sanity checks (outputs in results/sanity/)
scripts/         environment check and Kaggle run scripts
report/          figure and table scripts
results/         machine-readable results per task
logs/            console logs of every run
```

Model weights and other large outputs go to `outputs/` and are not committed. Raw datasets are not committed.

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

## 4. Attribution

- Course data repository `AbDu11aHHH/atml-pa4-datasets` (data preparation, MQAR generator, retrieval prompts).
- HellaSwag prompt formatting and the `acc_norm` convention follow EleutherAI lm-evaluation-harness.
- Wanda (Sun et al., 2024), AWQ (Lin et al., 2024) and OWL (Yin et al., 2024) are re-implemented from the papers.
