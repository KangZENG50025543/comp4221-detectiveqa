# Evidence Retrieval and Reranking for DetectiveQA

COMP 4221 · Reproducibility package · 15 December 2026

The primary question is whether a frozen reranker operating over a larger candidate pool improves exact option accuracy and retains more annotated evidence when the reader receives five blocks. This release covers the completed automatic experiment and two separate AI checks. **The new three-person ratings and individual contribution statements are pending.** No prior joint verification has been substituted for them.

## 1. Recalculate the main results without an API

Run from the extracted directory. Python 3.12 was used. The following commands use only the standard library. No environment setup, downloads, models or keys are required.

```console
python -I scripts/replay_study.py
python -I scripts/verify_release.py
python -I scripts/replay_study.py --full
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

The November deployment allowed abstention and has a different fingerprint. Its English pilots are descriptive. December used fixed forced choice for the test, a 512-token cap, temperature zero and thinking disabled. Reviews used 640 tokens. The full ledger comprises 768 HTTP attempts including pilots and AI checks. At published peak prices the estimated total is CNY 8.18. No invoice or private account information is included.

## 5. Sources and responsible use

The pinned [DetectiveQA release](https://huggingface.co/datasets/Phospheneser/DetectiveQA) accompanies [Xu et al.](https://arxiv.org/abs/2409.02465v2). Retrieval uses [BGE-M3](https://huggingface.co/BAAI/bge-m3) and [bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3). See the [official DeepSeek pricing page](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/) for provider context. The technical report freezes the rates and fingerprints observed for the run.

Source novels, private exports, keys, provider request text, raw responses, caches and checkpoints are excluded. Dataset metadata alone does not settle all underlying publication rights. Do not upload raw inputs or private logs. OpenAI Codex assisted with design, implementation, analysis, model review workflows and drafting. Human decisions require actual participant exports. This package does not certify individual contributions or course submission.
