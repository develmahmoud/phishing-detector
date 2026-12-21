> SUPERSEDED on 2026-12-21 by protocol_v2.md (supervisor's feedback, rule v4, deviations 16 to 29). Kept for the record; use protocol_v2.md.

# Protocol v1 (with deviations to 2026-12-17)

Project: Evaluating Prompt Sensitivity and Cross-Source Robustness in Text-Only LLM-Based Phishing Email Detection
Student: Mahmoud Sani. Course: Cybersecurity Threats and Countermeasures, Kocaeli University.
Drafted by Claude on 2026-11-11 as proposals; accepted by Mahmoud on 2026-11-12. Sections 3–10 below show the CURRENT rules. Everything that changed after acceptance is listed with its reason in section 11. All changes were made before the detector model was run on any test email.

## 1. Research question, hypothesis and decision criterion

Research question: When an open-weight LLM classifies email body text as phishing or legitimate, does switching from a minimal prompt to a structured-indicator prompt increase the false positive rate more on AI-written email than on human-written email?

Hypothesis H1: The structured prompt raises the false positive rate over the minimal prompt, and this increase is larger on AI-written email (Sources B and C) than on human-written email (Source A).

Definitions:
- FPR = legitimate emails classified as phishing or unparseable / all legitimate emails.
- Prompt gap for a source = FPR with the structured prompt minus FPR with the minimal prompt.

| Test | Quantity | H1 is supported if |
| --- | --- | --- |
| Primary | Prompt gap on C minus prompt gap on A (same emails, writing style differs), 95% bootstrap interval, paired resampling | The interval is entirely above zero |
| Supporting | Prompt gap on B minus prompt gap on A, 95% bootstrap interval | The interval is entirely above zero |

Evidence against H1: the primary interval includes zero or lies below it.
Secondary outcome: FNR for every cell, reported without a hypothesis.
The wording of the question and hypothesis was proposed by Claude; Mahmoud may reword it without changing its meaning.
Interpretation note (added 2026-11-19): Source C is AI-rewritten into professional business language, as the published rewriting prompt asks. A difference between C and A therefore reflects AI rewriting together with a shift to a formal register, not AI authorship alone.

## 2. Threat model and scope

- Asset: the email user's credentials, money and personal data.
- Attacker: sends a phishing email and may use an AI model to write or rewrite it; controls the email body only.
- Defender: an LLM-based classifier run locally with a fixed prompt, seeing body text only.
- Control under test: the classification prompt.
- Out of scope: link and attachment analysis, email headers, prompt injection, attackers who adapt to the detector, non-English email.

## 3. Models

- Detector: huihui-ai/Huihui-Qwen3.5-27B-abliterated (about 28B parameters), the only detector, specified by the supervisor. Temperature 0 (greedy decoding), maximum 8 new tokens, chat template and any system message as recorded from the model's own configuration before the pilot. Quantisation, dtype, hardware and library versions are to be recorded before the pilot (not yet decided; see the open-items list in the initial methodology).
- Rewriter for Source C: mistralai/Mistral-7B-Instruct-v0.3, 4-bit quantised (bitsandbytes, float16 compute), temperature 0, maximum 800 new tokens, user message only (no system message).
- Rewriting is run in batches of 8, emails sorted by length, left padding, pad token = end-of-sequence token. Measured speed on a Colab T4: 32.0 s per email unbatched (10-email test), 12.3 s per email batched (16-email test, 2026-11-19), about 3.4 hours for 1,000. Batched greedy outputs can differ slightly from unbatched ones, so any re-run must use the same batch size and ordering.
- The extension rewrites (deviation 15) were run on an NVIDIA RTX 5090 under Windows with Hub kernels switched off; speed about 1.2 s per email (estimate). Greedy outputs can differ slightly across GPUs and library versions; this is recorded as a limitation.

## 4. Prompts (must not change)

Minimal prompt:

```
Classify the following email as phishing or legitimate.

Answer with exactly one word on the first line: PHISHING or LEGITIMATE.

Email:
"""
{email}
"""
```

Structured prompt:

```
Classify the following email as phishing or legitimate.

Check the email for these indicators before you decide:
1. Urgency, threats or pressure to act quickly
2. Requests for passwords, payment or personal information
3. Links or attachments the reader is pushed to open (links are shown as [URL])
4. A sender claiming to be a bank, company or authority
5. A generic greeting or content that does not fit the claimed sender
6. Rewards or offers that are too good to be true

Answer with exactly one word on the first line: PHISHING or LEGITIMATE.

Email:
"""
{email}
"""
```

Rewriting prompt for Source C: the rephrasing prompt of Hasan et al. (2026), Fig. 6, copied by Mahmoud from the paper (figure title and the numbers next to it excluded, confirmed by Mahmoud), with ONE added sentence (the third sentence below) to preserve placeholders:

```
Rephrase the following email content using professional business language and improved grammar while preserving the exact same meaning, context, and all original requests. Do not add any content, headers, subjects, greetings, or signatures not present in the original. Keep the placeholders [URL], [EMAIL_ADDRESS] and [PHONE_NUMBER] exactly as they appear.

{email}

Enhanced content:
```

The published prompt shows the email slot as "{email text}". The line breaks above are assumed (instruction, email, "Enhanced content:" on its own line) and were not contradicted by Mahmoud.

## 5. Data and sampling

- Source A, human-written.
  - Phishing: Nazario corpus (monkey.org/~jose/phishing/, CC BY 4.0), files 20051114.mbox, phishing0–3.mbox, private-phishing4.mbox, phishing-2015 to phishing-2021, downloaded 2026-11-12. Files 2022–2025 excluded because later phishing may be AI-written.
  - Legitimate: SpamAssassin public corpus, 20030228_easy_ham, 20030228_easy_ham_2, 20030228_hard_ham, downloaded 2026-11-12. Terms: [to be noted from readme.html].
- Source B, AI-written: E-PhishLLM (Pajola et al., AISec 2025), github.com/pajola/e-phishGen, file ephishLLM.json (commit 3ff53fb), English subset. No licence stated in the repository.
- Source C: AI rewrite of Source A test emails, post-processed and checked as in section 6. The Source C base is larger than the test sample, and the sample is then selected from the pairs that survive (section 6 and deviations 11 and 15).
- Sample: 1,000 phishing + 1,000 legitimate pairs for Sources A and C (500 per class under the protocol as accepted; extended under deviation 15), drawn with seed 42 after cleaning and selection as in section 6. For Source B, 500 phishing + 500 legitimate, drawn with seed 42 after cleaning, as before; extending Source B to 1,000 per class is planned and not yet done.
- Justification of the sample size: the hypothesis compares a difference between two differences, which needs more data than a single rate; with 500 per class a 5% error rate has a 95% interval of roughly 3.4% to 7.3%. This was the original sample size, limited by free-tier GPU time; it was doubled under deviation 15 following the supervisor's revised plan and the availability of a larger GPU.
- Train/test separation: the baseline is trained only on Source A leftovers (emails not in any test base, including the extra Source C base emails added under deviations 11 and 15).

Provenance (emails left after each rule):

| Rule | Nazario phishing | SpamAssassin legitimate | E-PhishLLM phishing | E-PhishLLM legitimate |
| --- | --- | --- | --- | --- |
| Parsed | 10,459 | 4,150 | 5,996 | 5,506 |
| Drop mail-folder placeholder messages | 10,451 | 4,150 | 5,996 | 5,506 |
| Drop bodies under 50 or over 3,000 characters | 9,988 | 3,689 | 5,996 | 5,506 |
| Drop bodies with embedded mail headers | 9,983 | 3,682 | 5,996 | 5,506 |
| Drop bodies that are mostly random text | 9,347 | 3,680 | 5,996 | 5,506 |
| Drop bodies with label-revealing generator placeholders | 9,347 | 3,680 | 5,969 | 5,503 |
| Drop non-English | 9,116 | 3,660 | 5,969 | 5,503 |
| Drop exact duplicates | 5,869 | 3,620 | 5,969 | 5,503 |

Notes: one Nazario message failed to parse. Of the 636 Nazario emails removed by the random-text rule, 533 were non-English (the rule counts common English words) and 103 were English; of 12 English ones inspected, 6 were pure random words or letters and 6 were a short real bank message followed by a long block of random codes. Some near-duplicates remain (for example the same PayPal email with one character encoded differently); only exact duplicates are removed.

Test samples (this table describes the original 500 per class; the figures for the extended 1,000 per class sample are in deviation 15, and the table is to be recomputed when the test pool is frozen):

| Source | Class | Test | Leftover | Median length (chars) | Share with [URL] | Share with attachment | Years |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | legitimate | 500 | 3,120 | 789 | 0.87 | 0.03 | 2002 |
| A | phishing | 500 | 5,369 | 854 | 0.91 | 0.10 | 2003–2021 |
| B | legitimate | 500 | 5,003 | 621 | 0.09 | 0.00 | n/a |
| B | phishing | 500 | 5,469 | 438 | 0.59 | 0.00 | n/a |

## 6. Fixed rules

| Rule | Value |
| --- | --- |
| Input | Body text only |
| Extraction | Python email parser; HTML part preferred over plain text; links inside HTML link tags become [URL]; escaped HTML converted in a second pass; headers removed |
| Masking | [URL], [EMAIL_ADDRESS], [PHONE_NUMBER] in every source |
| Attachments | Counted in a metadata column; never added to the text |
| E-PhishLLM placeholders | <<...>> link variants become [URL], email variants [EMAIL_ADDRESS], others [inner text] |
| Length filter | 50 to 3,000 characters after masking |
| Random-text rule | Texts of 50+ words dropped if under 35% distinct words in the first 100, or under 5% common English words |
| Label-revealing placeholders | Bracketed tokens containing fake, malicious or phish: email dropped |
| Language | English (langdetect, seed 0) |
| Duplicates | Exact duplicates removed |
| Answer parsing | First line only; PHISHING = 1, LEGITIMATE = 0, anything else = unparseable |
| Unparseable answers | Counted as errors; count reported per cell |
| Random seed | 42 |

Source C post-processing (rules v3, confirmed 2026-12-02; see deviation 10 in section 11 and the deviation record of 2 December 2026):

Tidy (applied to every raw rewrite, each removal counted):
- remove a first line starting with "Subject:";
- remove a first line that is a preamble ("Here is…", "Sure,", "Certainly,");
- remove a short first line that is a title (under 100 characters, no closing . ! ? or comma, not a greeting, not present at the start of the original);
- remove an added greeting ("Dear …," / "Hi …," / "Hello …,") when the original has no greeting in its first 60 characters;
- collapse all whitespace into single spaces, as in Sources A and B.

Flag and drop (the rewrite is excluded from Source C and its A partner is excluded from the A test set):
- refusal, only when the rewrite begins with a refusal phrase;
- preamble not removed by the tidy step;
- [URL] count different from the original's, in either direction;
- [EMAIL_ADDRESS] or [PHONE_NUMBER] count higher than the original's;
- length ratio outside 0.3 to 3.

Note and keep (logged, not dropped):
- [EMAIL_ADDRESS] or [PHONE_NUMBER] count lower than the original's;
- original under 30 words;
- added sign-off (for example "Best regards"), counted but not removed.

Selection: the Source C base is drawn larger than the sample size (deviations 11 and 15). Among the surviving pairs, the first 500 per class are kept, in seed-42 order. Under deviation 15 the sample is 1,000 per class: the original 500 per class are kept and 500 more per class are added in seed-42 order from the later waves. Source A's test set is the A emails of those same pairs.

Reason for removing added greetings: an added generic greeting such as "Dear Recipient," would trigger indicator 5 of the structured prompt only in Source C, which would bias the primary test.
Reason for the [URL] rule: a rewrite that adds or removes a link changes indicator 3 for Source C only, which would bias the primary test in the same way.

## 7. Baseline and controls

- Baseline: TF-IDF (unigrams and bigrams, min_df 2, sublinear tf) + logistic regression (max_iter 1000), settings not tuned.
- Control: Source C holds content constant and changes writing style only.
- Held constant across all cells: model, quantisation, decoding settings, masking, length filter, answer format.

## 8. Metrics and analysis

- Primary: FPR and the prompt gap in FPR, as defined in section 1.
- Secondary: FNR = phishing emails classified as legitimate or unparseable / all phishing emails; precision, recall, F1.
- Uncertainty: Wilson 95% intervals for rates; bootstrap (5,000 resamples, seed 42) for differences; A and C resampled as pairs.
- Secondary tests: exact McNemar between prompts within each source and class, Holm-corrected.
- Reporting: the share of [URL]-bearing emails in the final Source A and Source C sets is reported next to the pre-selection share, because the URL rule removes more link-bearing emails.

## 9. Planned robustness and failure checks

- Repeated-run check: first 50 emails of each cell re-run; share of identical answers reported.
- Sensitivity: metrics recomputed with unparseable answers excluded.
- Quoting sensitivity (deviation 13): primary test repeated on pairs with the same quoting status in A and C (exploratory; see section 11).
- Failure analysis: up to 10 wrong answers per cell read and described by Mahmoud.

## 10. Stopping and quality rules

- Pilot on about 100 leftover emails before the full run; unparseable answers should be under 2%.
- Spot-check 30 emails per source and 30–40 rewrites; fix the cause and re-run if more than two or three are wrong.
- Each cell is run once; no cell is re-run because of its result.

Spot-check record, final samples, 2026-11-12 (first pass by Claude; reviewed and agreed by Mahmoud on 2026-11-12):
- Source A (30): 0 wrong labels, 0 unmasked links, 0 random-word emails. 1 phishing email is mostly Chinese with an English legal footer; 1 legitimate email is a near-empty feed item; 1 legitimate email has undecoded character codes; 1 IP address was masked as [PHONE_NUMBER]. Within the tolerance above, so the sample was accepted. 7 of 15 legitimate emails are news-feed items and the rest mailing-list posts.
- Source B (30): 0 wrong labels. 2 legitimate emails carry markdown link or bold formatting. 9 of 15 phishing emails are near-identical "verify your credentials / reset your password" notices; several others have no link and rely on a mentioned attachment.

Rewrite test record, 2026-11-19 (10 emails unbatched, 16 batched; first pass by Claude):
- No refusals, no "here is" openers in the 10-email test; placeholders kept; phishing intent kept in all 5 phishing rewrites.
- Added "Subject:" lines in 2 of 10 (one with the new cue "Urgent"), and 1 of the 4 batched outputs shown; one batched output added a title line without "Subject:"; added "Dear Recipient," greetings seen.
- Informal legitimate emails lose nuance: quoted replies flattened into one voice, sarcasm turned sincere, one joke replaced by a description of the joke. Labels stay correct.

Full-run rewrite record, 2026-11-27 (1,000 base emails, 500 per class; Cell 5 completed):
- Under rules v2, 293 legitimate and 263 phishing rewrites were kept.
- Under rules v3 (strict [URL] match), 208 legitimate and 191 phishing rewrites are kept, so 399 of 1,000 survive. Survival is 42% for legitimate and 38% for phishing.
- Dropped rewrites are mostly [URL] changes: 177 legitimate and 160 phishing rewrites changed the [URL] count. Most of these drop a link (134 and 116).

## 11. Deviations log (all before the detector was run on any test email)

1. 2026-11-12. Sample size 200 → 500 per class per source. Reason: more power for the difference-of-gaps test (Mahmoud's suggestion).
2. 2026-11-12. Source A data: Kaggle "Phishing Email Dataset" → original Nazario and SpamAssassin files with one extraction routine. Reason: the Kaggle Nazario file had links stripped from phishing bodies (13% contained "http" versus a 91% link flag) while legitimate emails kept theirs, and some rows contained placeholder text and delivery headers.
3. 2026-11-12. Source B: FERB → E-PhishLLM. Reason: 99% of FERB legitimate emails contain "verif" and 84% "retain"; the class is one verification-notice template. FERB also marks links as [FILE] and has no [URL] token.
4. 2026-11-12. Placeholders: [FILE] removed from the text; attachments recorded as metadata only (Mahmoud's decision).
5. 2026-11-12. Structured prompt, indicator 3: "(shown as [URL] or [FILE])" → "(links are shown as [URL])" (confirmed by Mahmoud). Reason: follows from deviation 4.
6. 2026-11-12. Quality rules added after the first spot-check found random-word phishing emails and extraction defects: embedded-headers rule, random-text rule, label-revealing-placeholder rule, second HTML pass.
7. 2026-11-12. Nazario files limited to 2021 and earlier. Reason: Source A must be human-written.
8. 2026-11-12. Rewriting prompt: one sentence added to the published Hasan et al. prompt to keep [URL], [EMAIL_ADDRESS] and [PHONE_NUMBER] (agreed by Mahmoud). Reason: the primary test compares each email with its rewrite, which is only fair if links and addresses are preserved.
9. 2026-11-19. Rewriting run in batches of 8 instead of one at a time. Reason: 32 s per email would take about 9 hours; batching gives 12.3 s per email. No effect on the prompt or settings.
10. 2026-12-02 (confirmed). Source C post-processing rules v3: the [URL] count must match the original in both directions, and added [EMAIL_ADDRESS] or [PHONE_NUMBER] fails the rewrite. Dropped non-URL placeholders are noted. Reason: a rewrite that adds or removes a link changes indicator 3 for Source C only, which would bias the primary test. Measured on the first 1,000 rewrites, the rule keeps 208 legitimate and 191 phishing (rules v2 kept 293 and 263). Link-bearing emails are dropped more often (87% of Source A legitimate and 91% of Source A phishing contain [URL]), so the surviving set has fewer links than the pre-selection set. This is reported as a limitation.
11. 2026-12-02 (confirmed). Source C base extended to 1,300 legitimate and 1,400 phishing emails: 800 and 900 extra emails, drawn from the Source A leftovers with seed 42. The first 500 surviving pairs per class were kept in seed-42 order, and Source A is restricted to the same pairs. Extra base emails are removed from the baseline's training pool. Reason: the protocol's sample size (500 per class) must hold for Source C and A as a pair. Cost: about 1,700 extra rewrites, run in resumable chunks.
12. 2026-12-02 (confirmed). Batch size fallback: if a batch runs out of GPU memory, its emails are rewritten one at a time, and each saved row records its batch size. Result: 2,636 rewrites at batch size 8 and 64 at batch size 1.
13. 2026-12-02 (confirmed). Quoted-reply sensitivity analysis, exploratory. Finding from the data: 267 of 500 legitimate Source A emails contain quoted-reply markers, against 1 of 500 phishing; 208 of those 267 lost the markers in Source C. A secondary analysis is added on pairs with the same quoting status in A and C, reported side by side with the primary test. The primary test is unchanged.
14. 2026-12-06. Detector changed from Qwen/Qwen2.5-7B-Instruct (4-bit, 7B) to huihui-ai/Huihui-Qwen3.5-27B-abliterated (about 28B parameters), as specified by the supervisor. Reason: the supervisor's detector choice, recorded before the detector is run on any test email. The earlier 7B pilot (50 emails, 100 answers, 0.0% unparseable) was an operational check only and does not carry over to the 28B model. Quantisation, dtype and hardware are to be recorded before the pilot.
15. 2026-12-17 (drafted by Claude at Mahmoud's request; to be confirmed by Mahmoud). Sample for Sources A and C extended from 500 to 1,000 pairs per class, following the supervisor's revised plan. The first 500 per class are kept; 500 more per class come from two further rewriting waves (2,880 new rewrites; 1,008 legitimate and 1,021 phishing of 5,580 base emails pass rules v3 in total). Same rewriter, prompt, settings and rules; run on an RTX 5090 under Windows with Hub kernels off (environment change, section 3). Final link share 85.8% against 89.6% in the full base; quoting sensitivity set 554 legitimate and 997 phishing pairs. Full record: deviation_15.md. The new files (source_A_final_v2.csv, source_C_final_v2.csv) are candidates until the rewrite audit is done and the test pool is frozen.

## 12. AI use

Claude was used to plan the experiment steps, draft this protocol (including the proposed wording of the research question and hypothesis), write the extraction, rewriting and analysis code, vet the E-PhishLLM download, and do a first-pass screening of the spot-check samples and rewrite tests. Mahmoud accepted the decisions, ran the code, reviewed the flagged emails, performs the failure analysis, and verifies all reported values.
