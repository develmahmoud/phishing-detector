# Deviation 15: Source A and C extended to 1,000 pairs per class (2026-12-17)

Extends protocol_v1.md, section 11. Drafted by Claude at Mahmoud Sani's request on 2026-12-17, following the supervisor's revised plan (Mahmoud (1).pdf). Written before the detector was run on any test email. To be confirmed by Mahmoud when the protocol is next revised.

## Change

The sample for Sources A and C goes from 500 to 1,000 pairs per class (1,000 legitimate and 1,000 phishing). The first 500 pairs per class (frozen files source_A_final.csv and source_C_final.csv) are kept unchanged. The other 500 per class come from two further rewriting waves. Rewriter, prompt, decoding settings and post-processing rules v3 are unchanged.

## What was done

| Item | Wave 1 | Wave 2 | Total new |
| --- | --- | --- | --- |
| Base emails drawn (legitimate / phishing) | 1,300 / 1,400 | 100 / 80 | 1,400 / 1,480 |
| base_id range | 2700 to 5399 | 5400 to 5579 | 2700 to 5579 |
| Rewrites made | 2,700 | 180 | 2,880 |
| Batch size | 8 for all | 8 for all | no fallback to 1 |

- Base emails were drawn from the Source A leftovers (baseline_train_v2.csv minus every email already in a base), seed 42, exact-text duplicates excluded.
- Pool of unused Source A emails before wave 1: 2,320 legitimate and 4,469 phishing. After wave 2: 920 legitimate and 2,989 phishing (data_clean/baseline_train_after_w2.csv). This is the pool for baseline training and development data.
- Passing the rules v3 checks, over all 5,580 base emails: 1,008 of 2,700 legitimate and 1,021 of 2,880 phishing. Of the 2,880 new base emails, 505 of 1,400 legitimate (36.1%) and 517 of 1,480 phishing (34.9%) passed (derived by subtracting the 503 and 504 that passed in the first run).
- Selection: all 1,000 existing pairs still pass the rules; 500 further pairs per class were taken in seed-42 order from the passing pool. Only 8 legitimate and 21 phishing passing pairs were spare, so the final set is almost every pair that passed.
- Result: 1,000 legitimate and 1,000 phishing pairs. Files: data_clean/source_A_final_v2.csv, source_C_final_v2.csv, pairs_quote_flags_v2.csv, outputs/rewrites_all_checked_v2.csv.
- The selection order depends on the passing pool at the time of selection. Adding wave 2 changed the order of the new pairs, so wave 1 alone would have chosen a different set. The first 500 pairs per class are fixed.

## Environment change

The extension was run with src/extend_source_c.py (repository develmahmoud/phishing-detector, commit 4247f3d) on a lecturer's computer, not on the Colab T4 used for the first 2,700 rewrites.

- GPU: NVIDIA GeForce RTX 5090, driver 576.88, CUDA 12.9, Windows. Library versions: see env_versions.txt (to be attached).
- Hugging Face kernels were switched off at model loading (use_kernels=False), because the triton package needed by the default kernels does not exist on Windows. The standard layers are used, as on Colab.
- The functions that tidy and check the rewrites, and the rewriting prompt, were compared with the notebook text and are identical.
- Speed: about 1.2 s per email (estimated from timestamps), against 12.3 s on the T4. Peak GPU memory 8.4 GiB.
- Greedy outputs can differ slightly across GPUs, drivers and library versions, as with batching (protocol section 3). The new rewrites were not compared with Colab outputs. This is recorded as a limitation.

## Figures to report

- Link share ([URL]): 85.8% in the final set against 89.6% in the full base (3.8 points lower). Previously 87.3% against 88.8%. The rewriter loses links more often in link-bearing emails, so surviving pairs have fewer links.
- Quoted-reply markers: Source A, 532 of 1,000 legitimate against 3 of 1,000 phishing; Source C, 130 of 1,000 legitimate against 0 phishing. The quoting sensitivity set (same quoting status in A and C) has 554 legitimate and 997 phishing pairs, replacing the 280 and 499 in implementation_pipeline.md (deviation 13).
- 29 of the final pairs were rewritten at batch size 1 (deviation 12). All come from the first run.

## Effects on other documents

- Protocol sections 1 and 5 (sample size 500), implementation_pipeline.md decision D2 (settled: 1,000 per class), and the sample table need updating.
- Source B must also be extended to 1,000 per class (to do).
- The v2 files are candidates. They are not frozen until the rewrite audit is done and the test pool is frozen with file hashes.
