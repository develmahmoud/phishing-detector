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
