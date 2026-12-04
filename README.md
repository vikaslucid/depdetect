# depdetect: a leakage-aware audit and baseline pipeline for text-based depression datasets

**What it is.** A small research tool. It loads public text datasets (for example from Hugging Face), audits them for problems that inflate reported accuracy (duplicates, conflicting labels, train/test overlap, missing licence information), and then runs simple baseline models within a dataset and across datasets.

**What it is not.** It does not diagnose anyone, and the labels it works with are proxies (a subreddit, a questionnaire cut-off, a symptom annotation), not clinical diagnoses. Do not use it on, or to make decisions about, real individuals.

**Companion paper.** *Do depression-detection benchmarks measure depression? A shortcut and cross-dataset audit with leakage-safe baselines* (V. Goyal and A. Bajaj, 2026; under preparation). This repository holds the code only. It contains no dataset, no post or tweet text, and no results files.

**Headline findings reported in the paper** (numbers only):
- On a widely shared Reddit depression set, TF-IDF + logistic regression scores F1 0.96, but length alone separates the classes (AUC 0.89) and matching length plus removing the 100 most predictive words lowers F1 to about 0.89.
- Trained on that set and tested on a differently built human-annotated corpus, the model flags about 94% of posts as depression when the true rate is 27%, with balanced accuracy near 0.53. Some ranking signal remains (ROC AUC about 0.70).

**Research idea behind it.** Many published depression-detection results look strong because of data problems and weak evaluation, not because the models are good. This pipeline makes those problems measurable, so a paper can report: (1) how clean each dataset is, (2) how a simple baseline performs under a leakage-safe split, and (3) how much performance drops when the model is tested on a different dataset.

---

## Architecture

```
configs/datasets.yaml          what to load, how labels map, provenance notes
        |
        v
  config.py  ->  loading.py  ->  standard table: text | label | source | user_id | orig_split
                                         |
                       +-----------------+------------------+
                       v                                    v
                  audit.py                            cleaning.py
        (counts, warnings, flags)            (drop empty, conflicts, duplicates)
                       |                                    |
                       v                                    v
           outputs/audit.md, audit.json              splits.py (group-safe split)
                                                            |
                                                            v
                                                 baselines.py  +  evaluation.py
                                          (majority, keyword, TF-IDF+LR; within & cross)
                                                            |
                                                            v
                                          outputs/results_within.csv, results_cross.csv
```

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
| `loading.py` | Turns a Hugging Face dataset or CSV into the standard table. | `map_labels()` (strict 0/1 mapping), `standardise()`, `load_hf()` (lazy import of `datasets`), `load_csv()` |
| `cleaning.py` | Normalises text for matching and removes problem rows. | `normalise_text()`, `deduplicate()` (drops empty rows, texts with conflicting labels, then exact duplicates) |
| `audit.py` | Computes the dataset audit: size, class balance, duplicates, conflicting labels, length, overlap between the dataset's own splits, user count, provenance flags, and cross-dataset text overlap. | `audit_dataset()`, `cross_dataset_overlap()`, `write_reports()` |
| `splits.py` | Leakage-safe train/test split. Keeps all rows of one user together, or identical texts together when there is no user id. | `group_split()`, `assert_no_group_overlap()` |
| `baselines.py` | The three baseline models. | `get_model()`, `KeywordBaseline`, `make_tfidf_lr()` |
| `evaluation.py` | Metrics, bootstrap confidence interval for F1, within-dataset and cross-dataset experiments. Removes from the test set any text that also occurs in the training set. | `compute_metrics()`, `run_within()`, `run_cross()` |
| `shortcuts.py` | Shortcut checks: length by class and a length-only AUC, the words most predictive of each class (rare words excluded), near-duplicates within a dataset, and test rows that have a near-copy in the training set (TF-IDF cosine similarity). | `run_shortcut_checks()`, `near_duplicate_leakage()`, `length_only_auc()`, `top_predictive_words()` |
| `controls.py` | Controlled experiments: removes one shortcut at a time (length mismatch, web/markup tokens, the words most predictive of the label) plus a size-matched random control and re-runs the same model. The drop in F1 is the evidence a score was a shortcut. | `run_controls()`, `length_matched()`, `mask_tokens()` |
| `transfer.py` | Cross-dataset transfer: trains on one dataset and tests on a differently built one (after removing texts that appear in both), with full and length-matched training, a within-target reference, the reverse direction, majority and keyword baselines and a length-only check, over several seeds. Scores only, no text. | `run_transfer()`, `remove_overlap()` |
| `probe.py` | Platform probe: trains on the dataset, then scores a sample of ordinary tweets from another corpus (TweetEval, fetched as parquet through Hugging Face's dataset server, so no loading script is needed) and reports only the share called "depression", overall and by the corpus's own label (for example anger, joy, optimism, sadness), for the full and the length-matched training sets. Includes a light cleaner that mimics the dataset's lower-case, no-URL, no-punctuation style. | `probe_model()`, `load_tweets_hf()`, `load_tweets_csv()`, `clean_like_dataset()` |
| `pipeline.py` | Small helpers that connect config, loading and cleaning. Also builds the artificial demo datasets. | `load_all()`, `clean_all()`, `synthetic_datasets()` |
| `synthetic.py` | Generates artificial, invented sentences with injected duplicates and one conflicting pair, to test the code without network or sensitive data. **Never use for results.** | `make_synthetic()` |

### Scripts `scripts/`

| File | Purpose |
|---|---|
| `inspect_dataset.py` | Prints a Hugging Face dataset's splits, columns and label values so you can fill the config correctly. Prints short samples of real posts, so do not copy them into papers or slides. |
| `run_audit.py` | Step 1. Writes `outputs/audit.md` and `audit.json`. |
| `run_probe.py` | Step 5. Runs the platform probe and writes `probe.md` and `probe.csv` (rates only, no tweet text). Options: `--hf-config emotion` or `sentiment`, `--n-tweets`, `--tweets-csv` (a local .csv or .parquet file), `--group-column`, `--group-names`. |
| `run_transfer.py` | Step 6. Runs the cross-dataset transfer and writes `transfer.md`, `transfer.csv` and `transfer_runs.csv`. Options: `--source`, `--target`, `--n-seeds`, `--target-exclude-values mild` (drop a label from the target), `--synthetic`. |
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

### Tests `tests/` (45 tests)

| File | What it checks |
|---|---|
| `test_cleaning_and_loading.py` | Text normalisation, duplicate and conflict removal, strict label mapping, clear errors for missing columns. |
| `test_audit_and_splits.py` | Audit counts and warnings, provenance flags, split overlap detection, cross-dataset overlap matrix, that splits never share a user or text. |
| `test_transfer.py` | Transfer: excluded labels are dropped before strict mapping, unlisted labels still raise, overlapping texts are removed from the target, all conditions are reported, and outputs hold no text. |
| `test_probe.py` | The probe: the cleaner, rates that follow learned content, that outputs hold no text, the CSV and parquet loaders, and the Hugging Face loader against a fake dataset server (including the unknown-config and network-failure messages). |
| `test_controls.py` | The controls: whole-word masking, length matching removes a planted length shortcut, the size-matched random control has the same size, removing a planted token collapses the score, top-word removal applies to train and test, an emptied vocabulary does not crash, and the multi-seed summary has the right shape with a zero paired change for the original condition. |
| `test_shortcuts.py` | The shortcut checks: detects a length shortcut, finds class words, finds a reworded copy across a split, ignores a text's similarity to itself, and a regression test that the train-to-test and within-dataset checks agree. |
| `test_models_and_evaluation.py` | Keyword baseline, metrics (including the single-class case), that the TF-IDF model beats the majority floor on artificial data, that vocabulary shift lowers cross-dataset performance, that overlapping texts are removed from cross-dataset tests. |

---

## How to run (laptop or Google Colab)

```bash
pip install -r requirements.txt
pytest -q                                        # 45 tests should pass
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
```

**Reading the demo output.** On artificial data the TF-IDF model scores F1 = 1.0 within a dataset because the invented task is trivially easy, and it drops sharply across datasets because the vocabularies differ. Those numbers only show that the code behaves correctly. They say nothing about depression.

---

## What was and was not verified

- **Verified:** all 45 unit tests pass; both demo scripts run end to end on artificial data; loading, auditing, shortcut checks, controls, the platform probe and the cross-dataset transfer have been run on real Hugging Face datasets on the authors' machine.
- **Not verified:** the entries in `configs/datasets.yaml` marked `UNVERIFIED` (including `redsm5`, which is gated and needs a signed agreement) have not been run. Licences of the re-uploaded datasets are recorded as unknown, because the original sources' terms have not been confirmed.

## Limitations to state in any paper

- Labels are proxies, not diagnoses.
- Without user ids the split is effectively random after de-duplication; reworded near-duplicates can remain.
- TF-IDF + logistic regression is a baseline, not a state-of-the-art model.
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

Code: MIT licence (see `LICENSE`). To cite, use `CITATION.cff` (GitHub shows a "Cite this repository" button) or the companion paper once published. Authors: Vikas Goyal (corresponding author, Department of BCA, Mukand JMIT, Radaur) and Anjali Bajaj (Lucid Point, Kurukshetra).
