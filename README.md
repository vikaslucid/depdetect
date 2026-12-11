# depdetect: a leakage-aware audit and baseline pipeline for text-based depression datasets

**What it is.** A small research tool. It loads public text datasets (for example from Hugging Face), audits them for problems that inflate reported accuracy (duplicates, conflicting labels, train/test overlap, missing licence information), and then runs simple baseline models within a dataset and across datasets.

**What it is not.** It does not diagnose anyone, and the labels it works with are proxies (a subreddit, a questionnaire cut-off, a symptom annotation), not clinical diagnoses. Do not use it on, or to make decisions about, real individuals.

**Companion paper.** *Do depression-detection benchmarks measure depression? A shortcut, cross-dataset and per-symptom audit with leakage-safe baselines* (V. Goyal, 2026; under preparation). This repository holds the code only. It contains no dataset, no post or tweet text, and no results files.

**Headline findings reported in the paper** (numbers only):
- On a widely shared Reddit depression set, TF-IDF + logistic regression scores F1 0.96, but length alone separates the classes (AUC 0.89) and matching length plus removing the 100 most predictive words lowers F1 to about 0.89.
- Trained on that set and tested on a differently built human-annotated corpus, the model flags about 94% of posts as depression when the true rate is 27%, with balanced accuracy near 0.53. Some ranking signal remains (ROC AUC about 0.70).
- Tested on ReDSM5 (posts annotated for DSM-5 symptoms by a licensed psychologist), the TF-IDF model transfers at close to chance (balanced accuracy 0.53, ROC AUC 0.58). A frozen MiniLM embedding model ranks the posts better (ROC AUC 0.68, close to its within-corpus ceiling of 0.73) but its decisions stay weak (balanced accuracy 0.56).
- A fine-tuned DistilRoBERTa (trained on the same Reddit set, 5 seeds) reaches F1 0.98 on its own held-out data but, on the human-annotated corpus, flags 99.3% of posts (true rate 27.3%) with balanced accuracy 0.51 and ROC AUC 0.73. Training on length-matched posts lowers over-flagging to 87.9% and lifts balanced accuracy to 0.57, so length explains some but not most of it. On ReDSM5 it ranks posts above TF-IDF for every symptom but not above the frozen MiniLM model for 7 of 9 symptoms (ROC AUC 0.63 for any symptom).

**Research idea behind it.** Many published depression-detection results look strong because of data problems and weak evaluation, not because the models are good. This pipeline makes those problems measurable, so a paper can report: (1) how clean each dataset is, (2) how a simple baseline performs under a leakage-safe split, and (3) how much performance drops when the model is tested on a different dataset.

---

## Architecture

The package is a pipeline of small, single-purpose modules. Data moves in one direction: raw dataset -> standard table -> cleaned table -> experiments -> numbers on disk. Nothing downstream ever sees a dataset's original format.

```
configs/datasets.yaml           what to load, how labels map, provenance notes
        |
        v
config.py -> loading.py ------------------------------+
   (reads YAML)  |  sources: Hugging Face | local CSV | redsm5.py (two gated CSV files,
                 |           one label per post derived from symptom annotations)
                 v
      STANDARD TABLE: text | label | source | user_id | orig_split        (schema.py)
                 |
        +--------+-----------------+
        v                          v
    audit.py                  cleaning.py  (drop empty, conflicting labels, exact duplicates)
 (counts, warnings)                |
        |                          v
        v                    splits.py  (group-safe train/test split)
 outputs/audit.*                   |
                                   v
              baselines.py  <-  embeddings.py  (frozen MiniLM + logistic regression)
              (majority, keyword,   <-  finetune.py  (all weights of a small transformer trained;
               TF-IDF+LR, MiniLM+LR,     checkpoints saved as weights only)
               fine-tuned)       <-  llm.py  (zero-shot prompted chat model: no training;
                                   |        three fixed prompts, p(Yes) score, local or Colab backend)
                                   |
        +-----------+--------------+--------------+----------------+
        v           v              v              v                v
  evaluation.py shortcuts.py   controls.py     probe.py        transfer.py
  (metrics,     (length, top   (remove one    (ordinary       (train on A,
   within/cross) words, near-   shortcut at    tweets: share   test on B, both
                 duplicates)    a time)        flagged)        directions)
                                                                   |
                                                                   v
                                               review.py  (qualitative check: sample the model's
                                               mistakes, two raters' tally sheets, agreement)
                                                                   |
                                                                   v
              scripts/*.py run each stage and write numbers only: outputs*/ (git-ignored)
```

**Three layers.** (1) *Data layer:* `config.py`, `loading.py`, `redsm5.py`, `schema.py`, `cleaning.py`, `splits.py` turn any source into one clean, leak-safe table. (2) *Method layer:* `baselines.py`, `embeddings.py`, `finetune.py`, `llm.py`, `evaluation.py`, `shortcuts.py`, `controls.py`, `probe.py`, `transfer.py`, `review.py`, `symptoms.py` hold the experiments as plain functions that take and return tables. (3) *Command layer:* `scripts/` are thin command-line wrappers that call the functions and write reports, so every experiment can be re-run with one command and unit-tested without a command line.

**Design principles**
1. *One standard table.* Whatever the source, every dataset becomes the same five columns, so the rest of the code is dataset-independent.
2. *Fail loudly.* Unknown label values, missing columns and impossible splits raise errors instead of producing quietly wrong numbers.
3. *Audit before modelling.* `run_audit.py` is step 1; no model is trained until the data has been inspected.
4. *Honest baselines.* A "majority" floor and a "keyword" diagnostic sit next to the TF-IDF model so a reader can see how much a label depends on obvious words.
5. *No raw text in reports.* Outputs contain counts and metrics only.

---

## File-by-file explanation

### Package `depdetect/`

| File | Purpose | Key contents |
|---|---|---|
| `__init__.py` | Marks the folder as a Python package; holds the version. | `__version__` |
| `schema.py` | Single source of truth for column names (`text`, `label`, `source`, `user_id`, `orig_split`, `norm_key`). | Constants only. Prevents typos across modules. |
| `config.py` | Reads `datasets.yaml`, keeps only `enabled: true` entries and checks required keys. | `load_config()` |
| `loading.py` | Turns a Hugging Face dataset, a CSV or ReDSM5 into the standard table. | `map_labels()` (strict 0/1 mapping), `standardise()`, `load_hf()` (lazy import of `datasets`), `load_csv()`, `load_dataset_from_config()` (source `redsm5` goes to `redsm5.py`) |
| `redsm5.py` | Reads the two gated ReDSM5 CSV files (posts, sentence-level symptom annotations) from local disk and derives one of three labels per post: `positive` (at least one DSM-5 symptom marked present, status 1; SPECIAL_CASE does not count), `negative` (annotated, but no symptom present) or `ambiguous` (no annotation rows, or only SPECIAL_CASE present). The primary experiment treats `ambiguous` as negative; a sensitivity run drops those posts. It fails loudly on missing columns, duplicate or unknown post ids and unexpected status values. The files never leave the author's machine. | `derive_post_labels()`, `load_redsm5()` |
| `cleaning.py` | Normalises text for matching and removes problem rows. | `normalise_text()`, `deduplicate()` (drops empty rows, texts with conflicting labels, then exact duplicates) |
| `audit.py` | Computes the dataset audit: size, class balance, duplicates, conflicting labels, length, overlap between the dataset's own splits, user count, provenance flags, and cross-dataset text overlap. | `audit_dataset()`, `cross_dataset_overlap()`, `write_reports()` |
| `splits.py` | Leakage-safe train/test split. Keeps all rows of one user together, or identical texts together when there is no user id. | `group_split()`, `assert_no_group_overlap()` |
| `baselines.py` | The models by name: `majority`, `keyword`, `tfidf_lr`, and the opt-in `minilm_lr` and `finetuned`. | `get_model()`, `KeywordBaseline`, `make_tfidf_lr()`, `positive_scores()` |
| `embeddings.py` | The frozen embedding model: a pre-trained sentence encoder (all-MiniLM-L6-v2) turns each text into a vector and a logistic regression is trained on top. The encoder is never trained. The heavy library is imported only when first used, texts are cached in memory so repeated runs are fast, and an encoder can be injected so tests run without downloading a model. | `EmbeddingTransformer`, `make_minilm_lr()` |
| `finetune.py` | The fine-tuned model: unlike the frozen MiniLM model, every weight of a small pre-trained transformer (default `distilroberta-base`) is updated on the labelled posts. It has the same small interface as the other models (`fit`, `predict`, `predict_proba`), a plain PyTorch training loop (not the Trainer, so a library upgrade cannot silently change training), checkpoints that hold weights only (`save`, `load`, float16 by default to halve the file) and an injectable tokenizer and network so tests run without a download. `run_finetune_experiment()` trains one model per seed on a leakage-safe 80% split, optionally on a length-matched subset, and scores it on the held-out 20% and on a public target corpus. | `FineTunedClassifier`, `run_finetune_experiment()` |
| `llm.py` | The prompted language-model baseline. Nothing is trained: a chat model is shown a post and a fixed question and the answer "Yes" or "No" is read from its probabilities for the first word, which gives a decision and a score (p(Yes) / (p(Yes) + p(No))) so it is judged with the same F1, balanced accuracy, ROC AUC and predicted-positive rate as every other model. Three fixed prompt wordings are defined before any run (`PROMPTS`) and all three are reported, so none is tuned on a test set. Answers where the model puts less than half its probability on Yes or No are counted as `unclear`, and posts cut at `max_chars` are counted too. Two interchangeable backends: `HFBackend` (Hugging Face, for Colab and public data only) and `LlamaCppBackend` (a local quantised GGUF file; nothing leaves the machine). A stopped run resumes from a numbers-only partial file. Heavy libraries load only when a backend is created, and tests use a stand-in backend. | `PROMPTS`, `LLMScorer`, `run_llm_experiment()`, `yes_no_from_top()`, `HFBackend`, `LlamaCppBackend` |
| `evaluation.py` | Metrics, bootstrap confidence interval for F1, within-dataset and cross-dataset experiments. Removes from the test set any text that also occurs in the training set. | `compute_metrics()`, `run_within()`, `run_cross()` |
| `shortcuts.py` | Shortcut checks: length by class and a length-only AUC, the words most predictive of each class (rare words excluded), near-duplicates within a dataset, and test rows that have a near-copy in the training set (TF-IDF cosine similarity). | `run_shortcut_checks()`, `near_duplicate_leakage()`, `length_only_auc()`, `top_predictive_words()` |
| `controls.py` | Controlled experiments: removes one shortcut at a time (length mismatch, web/markup tokens, the words most predictive of the label) plus a size-matched random control and re-runs the same model. The drop in F1 is the evidence a score was a shortcut. | `run_controls()`, `length_matched()`, `mask_tokens()` |
| `transfer.py` | Cross-dataset transfer (TF-IDF or the MiniLM model, chosen by name): trains on one dataset and tests on a differently built one (after removing texts that appear in both), with full and length-matched training, a within-target reference, the reverse direction, majority and keyword baselines and a length-only check, over several seeds. Scores only, no text. | `run_transfer()`, `remove_overlap()` |
| `probe.py` | Platform probe: trains on the dataset, then scores a sample of ordinary tweets from another corpus (TweetEval, fetched as parquet through Hugging Face's dataset server, so no loading script is needed) and reports only the share called "depression", overall and by the corpus's own label (for example anger, joy, optimism, sadness), for the full and the length-matched training sets. Includes a light cleaner that mimics the dataset's lower-case, no-URL, no-punctuation style. | `probe_model()`, `load_tweets_hf()`, `load_tweets_csv()`, `clean_like_dataset()` |
| `review.py` | Helpers for the qualitative check: picks a reproducible random sample of negative-labelled posts that the transferred model calls positive, counts the category letters in a filled tally sheet, and computes percent agreement and Cohen's kappa between two raters' sheets. Outputs are counts only. | `select_false_positives()`, `summarise_tally()`, `agreement()`, `CATEGORIES` |
| `symptoms.py` | Per-symptom view of a transfer result on ReDSM5. `symptom_flags()` turns the annotations file into one True/False column per DSM-5 symptom (SPECIAL_CASE gets none); `symptom_table()` gives, for each symptom, the number of posts, the AUC of those posts against the negative posts with a bootstrap 95% interval, and the share the model calls positive. Outputs are counts and scores only. | `symptom_flags()`, `symptom_table()` |
| `pipeline.py` | Small helpers that connect config, loading and cleaning. Also builds the artificial demo datasets. | `load_all()`, `clean_all()`, `synthetic_datasets()` |
| `synthetic.py` | Generates artificial, invented sentences with injected duplicates and one conflicting pair, to test the code without network or sensitive data. **Never use for results.** | `make_synthetic()` |

### Scripts `scripts/`

| File | Purpose |
|---|---|
| `inspect_dataset.py` | Prints a Hugging Face dataset's splits, columns and label values so you can fill the config correctly. Prints short samples of real posts, so do not copy them into papers or slides. |
| `run_audit.py` | Step 1. Writes `outputs/audit.md` and `audit.json`. |
| `run_probe.py` | Step 5. Runs the platform probe and writes `probe.md` and `probe.csv` (rates only, no tweet text). Options: `--hf-config emotion` or `sentiment`, `--n-tweets`, `--tweets-csv` (a local .csv or .parquet file), `--group-column`, `--group-names`. |
| `run_transfer.py` | Step 6. Runs the cross-dataset transfer and writes `transfer.md`, `transfer.csv` and `transfer_runs.csv`. Options: `--source`, `--target` (always pass both once three datasets are enabled), `--n-seeds`, `--model tfidf_lr|minilm_lr`, `--clean-target-like-source` (preprocessing-robustness check), `--target-exclude-values` (drop a label from the target, e.g. `ambiguous`), `--synthetic`. |
| `pick_review_sample.py` | Qualitative check, step 1. Trains the model on the source, finds negative-labelled target posts predicted positive, draws `--n` at random (`--seed`), and writes a post-text file for the author to read plus a blank tally sheet. The text file stays on the author's laptop and is git-ignored. Prints counts only. |
| `summarise_review.py` | Qualitative check, step 2. Counts the category letters in a filled tally sheet. Counts only. |
| `compare_raters.py` | Qualitative check, step 3. Prints exact agreement, Cohen's kappa and the item numbers where two raters differ. Numbers only. |
| `run_symptom_transfer.py` | Per-symptom transfer. Trains on the source corpus (or, with `--model finetuned --checkpoint-dir`, loads the saved fine-tuned models and only scores), scores every ReDSM5 post (same cleaning and overlap removal as `run_transfer.py`) and writes `symptoms.md` and `symptoms.csv`. Options: `--model tfidf_lr`, `minilm_lr` or `finetuned`, `--exclude-ambiguous`, `--min-n`. Counts and scores only. |
| `run_finetune.py` | Fine-tunes the transformer on the public source corpus (run in Colab or on a GPU), one model per seed, and writes `finetune.md`, `finetune.csv`, `finetune_runs.csv` (scores only) plus one weights-only checkpoint per seed. Options: `--target` (a public corpus; ReDSM5 is refused on purpose), `--model-id`, `--epochs`, `--length-matched`, `--smoke` (one tiny epoch to check the setup). |
| `run_llm_eval.py` | Scores a target corpus with the prompted LLM and writes `llm.md` and `llm.csv` (and, for ReDSM5, one per-symptom table per prompt plus the share of negative posts called positive). Uses the same cleaning and overlap removal as the other models. Options: `--backend hf|llamacpp`, `--model-id` or `--gguf-path`, `--target`, `--prompts`, `--max-chars`, `--smoke` (60 posts, first prompt). With `--target redsm5` it refuses to run in Colab; run it only on the laptop with a local model file. Numbers only; the resume file lives in `<out>/partial` and must stay in a git-ignored folder. |
| `__init__.py` | Empty; lets the scripts be imported by tests if needed. |
| `run_controls.py` | Step 4. Runs the controlled experiments and writes `controls.md` and `controls.csv`. |
| `run_shortcuts.py` | Step 3. Runs the shortcut checks and writes `shortcuts.md` and `shortcuts.json` (numbers and common words only). |
| `run_baselines.py` | Step 2. Cleans the data and writes `cleaning_stats.json`, `results_within.csv`, `results_cross.csv`. |

### Configuration and project files

| File | Purpose |
|---|---|
| `configs/datasets.yaml` | The dataset registry. Entries marked `UNVERIFIED` are not checked yet and stay `enabled: false`. You fill in `original_source` and `license_note` after reading the original source's terms. |
| `requirements.txt` | Python dependencies. |
| `conftest.py` | Empty; makes `pytest` find the package from the project root. |
| `.gitignore` | Keeps outputs, downloaded data, agreements and secrets out of version control. |
| `LICENSE` | MIT licence for the code (not for any dataset). |
| `CITATION.cff` | Machine-readable citation for the repository. |

### Tests `tests/` (86 tests)

| File | What it checks |
|---|---|
| `test_cleaning_and_loading.py` | Text normalisation, duplicate and conflict removal, strict label mapping, clear errors for missing columns. |
| `test_audit_and_splits.py` | Audit counts and warnings, provenance flags, split overlap detection, cross-dataset overlap matrix, that splits never share a user or text. |
| `test_transfer.py` | Transfer: excluded labels are dropped before strict mapping, unlisted labels still raise, overlapping texts are removed from the target, all conditions are reported, and outputs hold no text. |
| `test_probe.py` | The probe: the cleaner, rates that follow learned content, that outputs hold no text, the CSV and parquet loaders, and the Hugging Face loader against a fake dataset server (including the unknown-config and network-failure messages). |
| `test_controls.py` | The controls: whole-word masking, length matching removes a planted length shortcut, the size-matched random control has the same size, removing a planted token collapses the score, top-word removal applies to train and test, an emptied vocabulary does not crash, and the multi-seed summary has the right shape with a zero paired change for the original condition. |
| `test_shortcuts.py` | The shortcut checks: detects a length shortcut, finds class words, finds a reworded copy across a split, ignores a text's similarity to itself, and a regression test that the train-to-test and within-dataset checks agree. |
| `test_redsm5.py` | The ReDSM5 label rule on small artificial annotation files: every case (positive, negative, SPECIAL_CASE only, no rows) gets the right label; missing columns, unknown or duplicate post ids and bad status values raise clear errors; the primary rule maps `ambiguous` to negative and the sensitivity rule drops those posts. |
| `test_embeddings.py` | The embedding model with a toy injected encoder (no model download): each text is encoded only once thanks to the cache, the pipeline learns a separable toy task from vectors, and the transfer experiment runs end to end with the embedding model. |
| `test_review.py` | The qualitative-check helpers: the sample contains only negative-labelled posts predicted positive, is capped at the requested size and is reproducible, and an empty result is handled; tally counts ignore blanks and letter case and reject unknown letters; agreement and kappa are correct for perfect and partial agreement, and blank items are ignored. |
| `test_finetune.py` | The fine-tuned wrapper with a tiny stand-in network and word-hashing tokenizer (no model download; skipped if torch is not installed): learns a separable toy task, returns valid probabilities, gives identical results for the same seed and start weights, survives a float16 checkpoint round trip, rejects bad inputs, is registered as `finetuned`, and the whole experiment runs end to end on invented data and saves one checkpoint per seed. |
| `test_llm.py` | The LLM baseline with a stand-in backend (no model, invented data): three fixed prompts that each ask for Yes or No; post truncation is reported; Yes/No spelling variants are added and normalised; no probability on Yes/No gives a neutral score and counts as unclear; the scorer separates a toy task and has the same fit / predict / predict_proba interface; repeated texts are scored once; metrics and rates are right; every prompt is run for every dataset; a stopped run resumes from the partial file and is refused on different data; a wrong answer count is an error; Colab is detected; the local model file is checked before loading. |
| `test_symptoms.py` | The per-symptom table, on invented data: symptom flags ignore SPECIAL_CASE and reject bad status values; a perfectly detected symptom scores AUC 1.0 and a missed one 0.5; a rare symptom gets no AUC; mismatched lengths are rejected. |
| `test_models_and_evaluation.py` | Keyword baseline, metrics (including the single-class case), that the TF-IDF model beats the majority floor on artificial data, that vocabulary shift lowers cross-dataset performance, that overlapping texts are removed from cross-dataset tests. |

---

## How to run (laptop or Google Colab)

```bash
pip install -r requirements.txt
pytest -q                                        # 86 tests should pass (7 need torch)
python scripts/run_audit.py --synthetic --out outputs_demo      # code check, no network
python scripts/run_baselines.py --synthetic --out outputs_demo

# real data
python scripts/inspect_dataset.py --hf-id mrjunos/depression-reddit-cleaned
# edit configs/datasets.yaml: correct columns and label values, record source + licence,
# set enabled: true
python scripts/run_audit.py
python scripts/run_baselines.py
python scripts/run_shortcuts.py
python scripts/run_controls.py
python scripts/run_controls.py --n-seeds 5     # repeat over 5 seeds: mean and sd per condition
python scripts/run_probe.py --n-tweets 5000   # platform probe on ordinary tweets
python scripts/run_transfer.py --n-seeds 5    # cross-dataset transfer (needs two enabled datasets)
python scripts/run_symptom_transfer.py --source reddit_cleaned_hugginglearners --model minilm_lr --out outputs_symptoms_minilm   # per-symptom view on ReDSM5 (local only)

# fine-tuned transformer: train in Colab on PUBLIC data, then score ReDSM5 on the laptop only
python scripts/run_finetune.py --source reddit_cleaned_hugginglearners --target depseverity_siyangliu --smoke --out outputs_finetune_smoke   # setup check
python scripts/run_finetune.py --source reddit_cleaned_hugginglearners --target depseverity_siyangliu --out outputs_finetune
python scripts/run_symptom_transfer.py --source reddit_cleaned_hugginglearners --model finetuned --checkpoint-dir outputs_finetune/checkpoints --out outputs_symptoms_finetuned

# prompted LLM baseline (zero-shot; no training). Public data on Colab, ReDSM5 on the laptop with a local model file only
python scripts/run_llm_eval.py --backend hf --model-id <hf-model-id> --target depseverity_siyangliu --smoke --out outputs_llm_smoke   # setup check (Colab, public data)
python scripts/run_llm_eval.py --backend hf --model-id <hf-model-id> --target depseverity_siyangliu --out outputs_llm              # three prompts (Colab, public data)
python scripts/run_llm_eval.py --backend llamacpp --gguf-path <path-to-model.gguf> --target redsm5 --out outputs_llm_redsm5       # laptop only

# ReDSM5 (gated: files stay on your own machine, in data/redsm5/)
python scripts/run_transfer.py --source reddit_cleaned_hugginglearners --target redsm5 --n-seeds 5
python scripts/run_transfer.py --source reddit_cleaned_hugginglearners --target redsm5 --model minilm_lr
python scripts/pick_review_sample.py --source reddit_cleaned_hugginglearners --target redsm5 --model minilm_lr --n 60 --seed 1 --out review60
```

**Reading the demo output.** On artificial data the TF-IDF model scores F1 = 1.0 within a dataset because the invented task is trivially easy, and it drops sharply across datasets because the vocabularies differ. Those numbers only show that the code behaves correctly. They say nothing about depression.

---

## What was and was not verified

- **Verified:** all unit tests pass (86 at the time of writing; the 7 fine-tuning tests need torch); both demo scripts run end to end on artificial data; loading, auditing, shortcut checks, controls, the platform probe and the cross-dataset transfer have been run on real Hugging Face datasets on the authors' machine.
- **ReDSM5** (gated, signed agreement) has been run on the author's machine: transfer with TF-IDF and MiniLM, per-symptom scoring of the fine-tuned model (trained in Colab on public data only; ReDSM5 was scored locally from saved weights), a preprocessing-robustness check, and a qualitative check of the model's mistakes.
- **Not verified:** the entries in `configs/datasets.yaml` marked `UNVERIFIED` have not been run. Licences of the re-uploaded datasets are recorded as unknown, because the original sources' terms have not been confirmed.

## Limitations to state in any paper

- Labels are proxies, not diagnoses.
- Without user ids the split is effectively random after de-duplication; reworded near-duplicates can remain.
- TF-IDF + logistic regression and a frozen MiniLM + logistic regression are baselines, not state-of-the-art models; one fine-tuned transformer (`finetune.py`, DistilRoBERTa, one setting, no tuning, trained on 80% of the source corpus) is reported; other models and prompted language models are not yet tested.
- The qualitative check uses a small sample and author-defined categories; it illustrates the errors and does not measure an error rate.
- Public datasets are English, mostly Western social media, and say nothing about Indian students.

## Data and licences

- **No data is included, and none may be committed.** `.gitignore` excludes `data/`, all `outputs*/` folders, CSV, JSON and Parquet files, PDF/ODT/DOCX files and `.env`. Do not add posts, tweets or scored rows to this repository.
- **You fetch each dataset yourself** from its own page and agree to its terms. The registry in `configs/datasets.yaml` records where each one comes from and what is known about its licence.
- **Gated data** (for example ReDSM5) is released under an agreement that forbids publishing any portion of it other than summary statistics and forbids sharing it. Keep it on your own machine, never upload it to a notebook service or repository, and keep any signed agreement out of the repository.
- **Cite the datasets you use.** The paper's reference list gives the sources for the corpora used here.

## Ethics

- Use only data you are licensed to use; read the **original** source's terms, not only the re-upload's tag.
- Never try to identify, link, contact or profile any user, and do not cross-reference individuals with any other data.
- Do not collect new data about real people without institutional ethics approval and consent, and a referral plan for distress.
- State clearly that results are research findings, not diagnostic tools.

## Licence and citation

Code: MIT licence (see `LICENSE`). To cite, use `CITATION.cff` (GitHub shows a "Cite this repository" button) or the companion paper once published. Author: Vikas Goyal (Department of BCA, Mukand JMIT, Radaur).
