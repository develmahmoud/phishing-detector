# Prompt sensitivity and cross-source robustness in LLM phishing-email detection

Course project, Cybersecurity Threats and Countermeasures, Kocaeli University (Mahmoud Sani).
Working title: *Evaluating Prompt Sensitivity and Cross-Source Robustness in Text-Only LLM-Based Phishing Email Detection*.

## Status (2026-12-17)
- Protocol v1 accepted, deviations 1 to 15 logged (`docs/deviation_15.md`).
- Sources A (Nazario + SpamAssassin) and B (E-PhishLLM) cleaned.
- Sources A and C extended to 1,000 pairs per class (candidate files `source_A_final_v2.csv`, `source_C_final_v2.csv`, not yet frozen).
- Next: rewrite audit, extend Source B and find source D, development data, detector pilots.

## Contents
- `src/extend_source_c.py`: resumable Mistral-7B rewriting of extra Source A emails, plus rules v3 selection. Steps: `draw`, `rewrite`, `select`.
- `notebooks/02_generate_source_C.ipynb`: original Colab notebook, outputs cleared (they contained email text).
- `docs/`: protocol, deviations and pipeline notes (copy from the Claude project; see below).

## Detector pilot (development data only)
```
# 1. development emails for Sources A and C (kept out of the test pool)
python src/extend_source_c.py draw    --dev --n-legit 80 --n-phish 80
python src/extend_source_c.py rewrite --dev
# 2. build the pilot set (about 100 emails per source); Source B from a leftover pool with columns text,y
python src/make_pilot_set.py --b-pool data_clean/pilot_B.csv --n-per-class 50
# 3. one checkpoint at a time
python src/pilot_detector.py run --model qwen35_27b --pilot-set data_clean/pilot_set.csv
python src/pilot_detector.py summary --file outputs/pilot_qwen35_27b.csv
```
Models are listed in `src/models.json`. Prompts P1 to P6 are in `src/prompts.py` and are drafts until frozen.
The Inkling 2 Mini (llama.cpp) backend is not implemented yet.

## Not in this repository
The email data, rewrites and detector outputs. Their redistribution terms differ (Nazario CC BY 4.0; SpamAssassin terms to confirm; E-PhishLLM states no licence) and some contain personal data. They stay in the private Drive folder `phishing_study/`.

## Running the rewrite
```
pip install torch transformers accelerate bitsandbytes pandas
export HF_TOKEN=...            # Mistral is gated; never commit the token
export PHISHING_ROOT=~/phishing_study
python src/extend_source_c.py draw --wave 1 --n-legit 1300 --n-phish 1400
python src/extend_source_c.py rewrite --wave 1
python src/extend_source_c.py select --target 1000
```


## Inkling 2 Mini (llama.cpp, run before the backend exists)

Model card: https://huggingface.co/orcarouter/Inkling-2-Mini-abliterated-GGUF (Apache-2.0, text-only GGUF, chat template inside the file).
It needs llama.cpp release **b12633 or newer**; older builds may not load it. It runs through the prebuilt `llama-server` program,
not through Python bindings, so the conda environment is not touched.

1. Download the Windows CUDA 12.x build of llama.cpp (release b12633) and unzip it outside the repo, for example `E:\llama.cpp-b12633`.
2. Download the model (15.7 GB; the 12 GB build is the fallback):
   `python -c "from huggingface_hub import hf_hub_download as d; print(d('orcarouter/Inkling-2-Mini-abliterated-GGUF','Inkling-2-Mini-abliterated-Mix-16G.gguf',local_dir=r'E:\inkling-gguf'))"`
3. Start the server in a second terminal and leave it running:
   `E:\llama.cpp-b12633\llama-server.exe -m E:\inkling-gguf\Inkling-2-Mini-abliterated-Mix-16G.gguf -c 4096 -ngl 99 --jinja --port 8080`
4. In the first terminal: `python src\probe_llamacpp.py` and send the whole output back.

## Source B: extend to 1,000 per class and build a development pool

Uses the raw E-PhishLLM file (commit 3ff53fb) and the cleaning rules of the data preparation notebook.
Existing files needed in `data_clean/`: `source_B.csv` (the 500 per class test emails) and `pilot_B.csv`.

```
pip install langdetect scikit-learn
$env:PHISHING_ROOT = "E:\phishing-study"
mkdir E:\phishing-study\data_raw\ephishllm -Force
curl.exe -L -o E:\phishing-study\data_raw\ephishllm\ephishLLM.json https://raw.githubusercontent.com/pajola/e-phishGen/3ff53fb/ephishLLM.json
python src\extend_source_b.py --raw E:\phishing-study\data_raw\ephishllm\ephishLLM.json
```

Writes `data_clean\source_B_final_v2.csv` (2,000 test emails), `data_clean\dev_B_pool.csv` (1,000 development emails)
and `protocol\source_B_v2_report.txt`. The script stops with a message if the first 500 per class do not match
`source_B.csv`. No GPU needed; it takes about a minute.

## Rewrite audit (100 pairs per class, two reviewers)

Needs `pip install openpyxl`. Files go to `PHISHING_ROOT\audit\` (outside the repository; they contain emails).

```
$env:PHISHING_ROOT = "E:\phishing-study"
python src\rewrite_audit.py make --a data_clean\source_A_final_v2.csv --c data_clean\source_C_final_v2.csv --quote-flags data_clean\pairs_quote_flags_v2.csv
```
Give `audit_reviewer1.xlsx` and `audit_reviewer2.xlsx` to two different people. Each fills the Score column (0, 1 or 2) alone.
Keep `audit_key.csv` to yourself. Then:
```
python src\rewrite_audit.py kappa      # agreement, and audit_adjudication.csv with the disagreements
# settle each disagreement: fill the column final (0, 1 or 2) and a short reason
python src\rewrite_audit.py final      # acceptable share per class against the 95% target
```

## Leakage check and test-pool freeze

Run after the rewrite audit has passed. Needs `pip install scikit-learn`. Looks in `PHISHING_ROOT\data_clean`.

```
python src\freeze_test_pool.py check     # exact and near-duplicate overlap, shape, A-C pairing; writes protocol\leakage_report.txt
python src\freeze_test_pool.py freeze    # same checks, then protocol\test_pool_manifest.json with SHA-256 hashes
python src\freeze_test_pool.py verify    # later: have the frozen files changed?
```
`freeze` refuses when a test email also appears in a development or training file. Near duplicates are only reported.

## Full test run

Only after the rewrite audit, `freeze_test_pool.py freeze` and the prompt freeze:
```
python src\run_test.py freeze-prompts          # once; records the six prompt hashes
python src\run_test.py run --model mistral_small_32   # resumable; refuses if the pool or prompts changed
python src\run_test.py status                  # progress and hours left per checkpoint
python src\pilot_detector.py summary --file outputs\test_mistral_small_32.csv
```
The Inkling server must be running for `inkling2_mini_abl` (see the Inkling setup section).

### Memory check and run order (supervisor, 2026-12-21)
```
$env:GPU_CAP_GIB = "24"                     # the plan targets a 24 GB card; the machine has 32 GB, so the allocator is capped
python src\memory_check.py --model gemma4_31b      # longest dev emails + 3,000-character worst cases, six prompts
python src\run_test.py plan                        # priority order and estimated hours
python src\run_test.py run --model qwen35_27b --sources A,C
```

## Partitions and selection bias
```
python src\selection_bias.py          # accepted vs rejected rewrites; writes outputs\selection_bias_report.txt
python src\make_partitions.py         # cluster-disjoint dev-fit, dev-threshold, train; test_clusters.csv for the cluster bootstrap
```
