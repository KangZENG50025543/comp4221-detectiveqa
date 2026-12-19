# Evidence Retrieval and Reranking for DetectiveQA

COMP 4221 · Reproducibility package · 19 December 2026

The primary question is whether a frozen reranker operating over a larger candidate pool improves exact option accuracy and retains more annotated evidence when the reader receives five blocks. This release covers the original experiment, AI checks and subsequent development probes. **All three team members completed the assisted study.** Additional individual contributions have not been verified. No prior joint verification has been substituted for them.

## 1. Recalculate the main results without an API

Run from the extracted directory. Python 3.12 was used. The following commands use only the standard library. No environment setup, downloads, models or keys are required.

```console
python -I scripts/replay_study.py
python -I scripts/verify_release.py
python -I scripts/replay_study.py --full
python -I scripts/verify_followup.py
python -I scripts/verify_citations.py
python -I scripts/build_study_explainer.py
```

The final command creates a standalone Chinese explainer in `output/ProjectExplained_CN.html`. Its question numbers refer only to shuffled table rows. They cannot be used as IDs on the review page.

| Condition | Input for deepseek-flash | Correct | Full paragraph recall | All clues present |
|---|---|---:|---:|---:|
| A | Five nearest dense blocks | 29/44 | 32.36% | 6/44 |
| B | Score up to ten candidates and retain five | 31/44 | 37.41% | 9/44 |
| C | Score up to fifty candidates and retain five | 34/44 | 37.77% | 8/44 |
| N | No text and forced choice | 22/44 | — | — |
| D | Explicit annotated paragraphs only | 36/44 | By construction | 44/44 |

The prespecified C minus A difference is **+11.36 percentage points**, with seven gains and two losses. The 95% percentile interval is [+2.27, +21.43] points. The controlled C minus B difference is **+6.82 points**, interval [−2.22, +15.91]. Each of 10,000 draws samples eight whole works with replacement and divides total paired differences by total sampled questions. The Python RNG seed is 4221. A supplementary two-sided label-swap check yields 2/16 under a within-work exchangeability assumption. These eight novels provide limited support for generalization.

Candidate recall rose from 46.87% to 80.84%. Of 27 questions with all clues in the larger pool, four required more than five blocks and 15 lost clues at selection despite fitting. B and C sent the same evidence on 18 items. One choice flipped in this group. The opaque item IDs differed, so this is evidence of outcome variation with the same passages.

## 2. What is reproducible

The masked question table contains anonymous work groups, binary hits, paragraph and block counts, token counts, declared sufficiency and string-match diagnostics. It contains no prose, answer letters, question IDs or method-to-review links. Each row is paired across conditions. All 220 test answers passed the format checks.

- `reports/masked_study_20261214.json` supplies the data to `scripts/replay_study.py`. The script recomputes all statistics in `reports/study_replay_20261214.json`, including the controlled comparison, work breakdowns, leave-one-out sensitivity, selection losses and coverage strata.
- `reports/study_technical_20261214.json` records the actual settings, forced-choice prompt, original local freeze time, file digests, versions, resource use and aggregate scores. Freeze SHA-256 is `7b5c2dc4d5a12bb7cb69d6c716fdcb713a44aa5124299fd221484a730696b820`. This is a local commitment. No external preregistration is claimed.
- `scripts/verify_release.py` checks 15 design inputs, a historical pilot snapshot and aggregate consistency. In the Git checkout, the old `src/answer_api.py` has LF endings and one fewer final empty line. The verifier reconstructs only those historical formatting bytes in memory and requires an exact hash. The archive with original work files also accepts exact bytes. The snapshot in `scripts/snapshots` is for hash comparison only.
- `reports/independent_audit_20261214.json` records a second code path checking source partitions, request bodies, raw replies, verdicts, citations and uncertainty. This is a software cross-check by the same assistant. `scripts/audit_study.py` requires private original logs. The public table can reproduce aggregates but cannot independently authenticate a provider response or settle literary interpretation.
- `reports/rank_diagnostic_20261214.json` records where the last required block ranked in each feasible miss. It uses only the existing fixed rankings. The median was 24.
- `reports/ai_review_results_20261214.json` contains aggregate AI review, human-assisted legacy agreement, annotation sensitivity and budget checks. `reports/api_development_summary_20261116.json` records the earlier development run separately.

## 3. Optional reconstruction from the upstream assets

Use an independent copy of this package, with a CUDA-capable GPU and suitable disk space. Confirm access and use rights for the upstream assets first. Commands below target Windows PowerShell, Python 3.12 and the recorded CUDA 12.8 wheels. Run on a drive with space for model files, downloads, temporary files and the local virtual environment.

```powershell
. .\scripts\environment.ps1
New-Item -ItemType Directory -Force -Path cache/tmp, reports | Out-Null
py -3.12 -m venv .venv
& $dqPython -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r requirements-lock.txt
& $dqPython -m pip install -r requirements-test.txt
& $dqPython scripts/fetch_assets.py dataset
& $dqPython scripts/audit_data.py
& $dqPython scripts/replicate_retrieval.py --inputs-only
& $dqPython scripts/fetch_assets.py models
& $dqPython scripts/replicate_retrieval.py
& $dqPython -m pytest tests -q
```

Only installation and asset acquisition require a network connection. `scripts/audit_data.py` recreates the original split, including its historical 100-question list. The original human-review configuration belongs to that split. The formal 20-question subset was drawn again from the smaller eligible list. `configs/reproduction_20261214.json` lists the excluded works and canonical data, model and request digests. The derived question list must hash to the frozen list. The input checks do not require any personal exports.

The local GPU path re-encodes the material and checks all **176 ordinary request bodies** before reading reference evidence positions. It then checks the **44 privileged request bodies** and recomputes the coverage of the two candidate pools and three final contexts. This path never sends these requests. A clean local source copy passed these checks with cached pinned upstream files. Live downloads and different GPU environments can change availability or numeric behavior. A mismatch stops the verifier.

## 4. Order and limits of the experiment

1. Of 154 Chinese annotation records, 141 passed structural validation. We selected 20 development items and up to 100 test items on separate works. Ten exploratory test questions had exposed ten works. We removed all 56 items from those works and retained every remaining item. The 23-work duplicate screen considered all 253 pairs. No additional pairs were flagged. The scripts retain the 15-novel target deviation.
2. `scripts/study_design.py` records the screen, forced-choice prompt and local freeze. `scripts/study_retrieve.py` implements normalized BGE-M3 dense retrieval and independent BGE reranking, with no overlap, a 512 BGE-token block cap and source-order presentation. The dense query includes all options.
3. `scripts/study_answer.py` prepares separate ordinary and privileged conditions. `src/study_transport.py` implements bounded paid dispatch and byte-locked attempts. `scripts/study_score.py` contains the original scoring and seeded uncertainty rules. These production scripts intentionally require private provenance, frozen artifacts and explicit execution. No paid rerun is part of reproducing the released results.
4. `scripts/prepare_study_reviews.py` and `scripts/prepare_annotation_check.py` contain the exact review prompts. The original AI-assisted group record was compared with a Pro-only revision of the same suggestions. On 35 strictly linked responses, all four judgments matched in 27 cases. The two branches changed different records. One malformed echoed ID was excluded from this strict comparison. The sensitivity result using its unique request binding is 28/36.
5. The preselected formal sample uses 20 questions by three methods and separate evidence-only judgments. The independent Pro reviewer saw no human decisions or gold labels. The additional reannotation check used explicit paragraphs and up to two neighbors within the cutoff. All underlying reference keys remain intact. `scripts/study_packets.py`, `scripts/review_interface.html` and `scripts/import_study_reviews.py` are the offline workflow source. The template alone contains no actual cases. The package deliberately excludes populated forms and human files.

The November deployment allowed abstention and has a different fingerprint. Its English pilots are descriptive. December used fixed forced choice for the test, a 512-token cap, temperature zero and thinking disabled. Reviews used 640 tokens. The original snapshot included 768 HTTP attempts. Another 20 masked Pro corrections bring the cumulative total to 788 of 800. The peak-rate estimate is CNY 8.84. The local GPU reader makes no provider calls. No invoice or private account information is included.

## 5. Development probes and the assisted review amendment

The follow-ups leave the 44 formal items and their reference keys untouched. All commitments below are local. The reader diagnostic was specified after the selection results. The option-wise routing study followed those diagnostics. These are exploratory studies.

### Offline reproduction

Run `python -I scripts/verify_followup.py` to reconstruct all three development tables from anonymous integer counts and per-question values, verify AI agreement matrices, and reconcile the ledger. This does not require source passages, weights or a key. To inspect each result, run any of the following commands.

```console
python -I scripts/selector_summary.py
python -I scripts/reader_summary.py
python -I scripts/option_summary.py
```

- [Selection](reports/selector_dev_20261215.json) compares C with a diversity penalty, a similarity bonus and a non-query lexical overlap bonus. All methods use the same dense candidates. Coverage requires the whole annotated paragraph. The upper bound enumerates unions of required blocks up to five. QuALITY has no support labels in this analysis.
- [Reading](reports/reader_dev_20261215.json) stores normalized exact match, token F1, strict option match and prompt lengths. Each variant number is local to one question. Identical prompts share one inference. The primary paired intervention swaps the lowest-scoring unmarked blocks for missing support or for alternative unmarked blocks in the same slots. The latter are greedily matched by BGE token count. Both interventions use annotation positions and are diagnostic only.
- [Per-option routing](reports/options_dev_20261215.json) compares five jointly ranked blocks with separately ranked leaders for each option, deduplicated and filled to five in joint rank order. All four cyclic option orders keep passages fixed. A row records a question’s hit count from zero to four, validity, whether the original order was correct and whether the underlying choice stayed fixed. The four presentations are one analysis unit. Only QuALITY has a different-article control.
- [Assisted verification](reports/assisted_ai_20261215.json) contains aggregate model decisions only. Each person is assigned 20 responses and four additional checks. Across 60 distinct responses, only six have all three reviewers. This replaces the proposed independent human review. Shared initial suggestions may anchor decisions.

### Optional upstream sample check

After installing the project dependencies, obtain the answerable [MuSiQue development file](https://github.com/StonyBrookNLP/musique) and the HTML-stripped [QuALITY v1.0.1 development file](https://github.com/nyu-mll/quality/tree/f84977c40dbfef70c9cab48037b7becfc8e45f73/data/v1.0.1) from their authors. Pass local paths instead of the example file names.

```console
python -I scripts/verify_followup.py --musique musique_ans_v1.0_dev.jsonl --quality QuALITY.v1.0.1.htmlstripped.dev
```

The verifier checks byte hashes and reconstructs the 100 and 98 question selections by matching the SHA-256 sets in [the sampling receipt](configs/followup_sources_20261215.json). MuSiQue rejects repeated component IDs, normalized titles, paragraph bodies or questions across earlier items and among new selections. Availability informed the 64/24/12 quotas for two/three/four-hop questions. QuALITY excludes 17 earlier articles and alternates two difficulty strata in hash order. Neither check certifies absence from model training.

### Original execution and private dependencies

The full run scripts document the stages and require the original workspace, its model assets, historical development manifests and masked response locks. The open release supports the score replay and optional upstream sampling check above. It cannot independently authenticate private provider responses or supply the source books.

1. `selector_dev.py` freezes sampling and runs the dense pool, BGE reranker and three fixed variants. `score_selector_dev.py` joins references only after retrieval outputs are locked.
2. `prepare_local_reader.py`, `run_local_reader.py` and `score_local_reader.py` generate, run and score the local answer controls. The reader uses an [Unsloth GGUF of Qwen3.5-9B](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/blob/main/Qwen3.5-9B-Q4_K_M.gguf) and [llama.cpp b13267](https://github.com/ggml-org/llama.cpp/releases/tag/b13267). The report records the local model hash. `scripts/local_reader.cpp` is a Windows x64 direct loader. Use a matching release header directory, CPU and CUDA DLLs and the corresponding Microsoft C++ toolchain. Compile with `cl /std:c++17 /O2 /MD /EHsc /I tmp/llama_setup /Fe:tmp/llama_setup/bin/local-reader.exe scripts/local_reader.cpp` in an x64 developer shell. Place runtime DLLs beside that executable, set `DQ_READER_MODEL` to the full GGUF file path and use an ASCII workspace path. It resets model memory between prompts and performs greedy decoding with thinking disabled. The local context is 8,192 tokens and output is capped at 48 tokens. Scoring follows the [MuSiQue evaluation metric](https://github.com/StonyBrookNLP/musique/blob/main/metrics/answer.py) or exact uppercase option identity after trimming.
3. `prepare_option_dev.py`, `route_options.py`, `offline_probe.py` and `score_options.py` implement the separate multiple-choice study. The per-option reranker requires extra scoring passes. The five-block limit is shared. Compute and token counts can differ.
4. `assisted_allocation.py` fixes assignments, shared cases and the Pro subset. A separate AI agent assessed masked visible evidence. `assisted_revision.py` checks its judgments and prepares the masked Pro revision requests. `local_assisted_revision.py` adds an all-item local comparator after seeing those Pro results. `build_fast_review.py` generates the offline human page. `import_assisted_team.py` rejects wrong assignments, incomplete confirmations and conflicting versions and never fills a missing rating. Its optional archive is private. The archived unassisted workflow stays separate.

## 6. Completed review and citation experiments

Use `python -I scripts/verify_citations.py` for the score replay. Only the Python standard library is required. `verify_team_results.py` checks arithmetic across the anonymized human tables. The raw private decisions cannot be reconstructed from those tables. `team_results.py` requires the original private artifacts and performs the source join.

The assisted protocol produced 72 confirmed reviews across 60 responses on 20 questions. Each person checked 20 designated items and four additional items. The main comparisons count each response once. The overlapping six responses support descriptive concordance checks. Two initially blank entries were confirmed separately in a follow-up and recorded in the order requested. No ratings have been imputed. Members saw shared suggestions. The initial review was fully retained on 48 of the 60 primary items, so agreement cannot establish independent reviewer accuracy. The results in [the aggregate](reports/team_aggregate_20261219.json) cover 160 verified quotations. The three alternative reading arms use separate development data.

- [Scope](reports/citation_scope_20261219.json) includes 44 of the 56 November C outputs. Twelve were abstentions. Vary the visibility of additional context while keeping the question, exact citations, answer and reason fixed. In another condition, substitute equally many character-length-matched excerpts from other visible paragraphs. The estimates describe this sample mix. The substitutes are not labeled negatives.
- [Re-reading](reports/quote_reading_20261219.json) removes the original reason and answer. The first-versus-all comparison concerns 40 multiple-citation answers. The pre-answer extract comparison covers 156 development items. The primary 100-item comparison is between three individually ranked extracts and three complementary extracts. Both arms use the same source order. One invalid QuALITY selection counts as a failure in both relevance-based arms.
- [Singletons](reports/quote_singletons_20261219.json) and [the order diagnostic](reports/quote_case_20261219.json) are post-hoc checks. Any-single accuracy is a retrospective diagnostic. It does not provide a method to select that single excerpt. Three secondary singleton completions on the 100-item MuSiQue sample reached the output limit and were scored as failures. All 40 historical cases had valid outputs.
- `citation_scope_dev.py`, `quote_reading_dev.py`, `score_quote_reading.py`, `quote_singletons.py` and `quote_case_check.py` document the locked local inference stages. The private historical archive is necessary to repeat generation. The same local reader processed 256, 312, 457, 571 and 14 additional inputs respectively across rating, selection, reading, isolation and case checks. No further DeepSeek call was made.
- `team_markdown.py` can generate or check private Markdown forms from the original study. The importer supports the original JSON export and marked Markdown. `normalize_numbered_review.py` validates alternate numbered responses against each assigned item and the initial ratings. Unmarked entries are missing. The published repository includes no completed forms or messages.

## 7. Sources and responsible use

The pinned [DetectiveQA release](https://huggingface.co/datasets/Phospheneser/DetectiveQA) accompanies [Xu et al.](https://arxiv.org/abs/2409.02465v2). Retrieval uses [BGE-M3](https://huggingface.co/BAAI/bge-m3) and [bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3). See the [official DeepSeek pricing page](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/) for provider context. The technical report freezes the rates and fingerprints observed for the run.

Source novels, private exports, keys, provider request text, raw responses, caches and checkpoints are excluded. Dataset metadata alone does not settle all underlying publication rights. Do not upload raw inputs or private logs. OpenAI Codex assisted with design, implementation, analysis, model review workflows and drafting. Human decisions require actual participant exports. This package does not certify individual contributions or course submission.
