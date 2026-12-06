# Name that LLM (Group D10)

**Authors:** Oliver Randveer, Jan Sebastian Tammekun
Course: LTAT.02.002 Introduction to Data Science, Autumn 2026

## Motivation and goal
LLM-generated texts differ in style depending on which model wrote them. The goal is to
predict which of 18 language models generated a given text (Kaggle competition
"Name that LLM") and to understand which models are easy or hard to tell apart.

## Data
- `data/train.csv`: 2,699 labeled texts with columns `id`, `prompt_id`, `text`, and `model`
  (18 models, about 150 texts each, 150 prompts)
- `data/test_sample.csv`: a 3-row unlabeled sample; the full competition test set is not included
- `data/ntl_open_pool.parquet`: additional labeled examples used by the expanded-data experiment
  (download separately; not tracked; [Kaggle source](https://www.kaggle.com/datasets/crtproduction/name-that-llm-open-pool/data?select=ntl_open_pool.parquet))

The canonical train and test-sample files are tracked at these paths. The larger open-pool
parquet is kept locally and ignored by Git. Check the Kaggle dataset's license and terms before
redistributing the parquet.

## Files
- `notebooks/IDS2026_HW07.ipynb`: project setup, business understanding and first data exploration
- `notebooks/IDS2026_HW10.ipynb`: data preparation, modeling, evaluation and graphs
- `notebooks/IDS2026_HW10_ExpandedData.ipynb`: compares the HW10 classifier with additional open-pool data
- `notebooks/experiments/experiment.ipynb`: feature and ensemble experiments using the same inputs
- `notebooks/experiments/transformer_experiment.ipynb`: transformer experiments using artifacts produced by `experiment.ipynb`
- `notebooks/experiments/transformer_kaggle_submission.ipynb`: standalone offline transformer notebook that trains from attached competition/open-pool data and writes a full-row Kaggle Parquet submission
- `data/`: canonical train/test inputs and the locally supplied open-pool parquet
- `outputs/`: new generated artifacts are ignored; historical tracked results are kept in
  `outputs/legacy/`
- `README.md`: this file

## Method
Texts are split into train and validation sets by `prompt_id` (GroupShuffleSplit, 80/20,
random_state=1), so no prompt appears in both sets. Baseline: majority class (5.6%).
Models: TF-IDF + Logistic Regression (23.7%) and word+character TF-IDF + LinearSVC
(28.7%; 30.3% in grouped 5-fold cross-validation).

The experiments compare many configurations against the same validation split. Therefore, the
highest displayed validation accuracy is useful for exploration, but is not an unbiased estimate
of generalization. For a final comparison, use nested grouped cross-validation: tune settings
inside each outer training fold, keep each outer fold grouped by `prompt_id`, and report mean and
standard deviation for accuracy and macro-F1 across the untouched outer folds. For experiments
using the open pool, filter exact validation-response duplicates within each fold; prompt IDs
from the two datasets are source-specific and should not be assumed to match.

## Best observed validation result
The highest saved validation result is **50.00% accuracy (270/540)** from a blend of the
existing ensemble (64%) and large-transformer scores (36%). It uses the fixed 20% validation
split grouped by `prompt_id` with `random_state=1`. This is the best observed validation score,
not an unbiased estimate of generalization, because many configurations were compared on the
same split.

The saved validation scores are in
[`final_ensemble_50.npz`](./outputs/legacy/final_ensemble_50.npz); the blend is produced by
[`transformer_experiment.ipynb`](./notebooks/experiments/transformer_experiment.ipynb). The
historical [`transformer_results.csv`](./outputs/legacy/transformer_results.csv) currently tops
out at 49.44% and does not include this final blend, so regenerate it when rerunning the
experiment.

## How to repeat the analysis
1. Install the core dependencies: `pip install -r requirements.txt`.
2. Obtain `ntl_open_pool.parquet` from the linked Kaggle dataset and place it in `data/`; it is not tracked.
3. From the repository root, run `jupyter notebook notebooks/IDS2026_HW10.ipynb`.
4. To compare the expanded-data model, run `jupyter notebook notebooks/IDS2026_HW10_ExpandedData.ipynb`.
5. To run the transformer experiment, install the optional dependencies with
   `pip install -r requirements-transformer.txt`, run
   `notebooks/experiments/experiment.ipynb` first, then run
   `notebooks/experiments/transformer_experiment.ipynb`. It reads and writes generated artifacts
   in `outputs/`.
6. To create a Parquet submission with the expanded-data TF-IDF + LinearSVC model, run
   `python notebooks/experiments/generate_submission.py`. It reads `data/test.csv` and
   `data/sample_submission.parquet`, and writes `submission.parquet` in the repository root.
   This is the classical fallback, not the transformer blend that achieved the best validation
   score.
7. For a transformer submission, upload `notebooks/experiments/transformer_kaggle_submission.ipynb`
   to Kaggle and attach the competition data, open-pool parquet, and a local DistilRoBERTa model
   input. With Internet disabled, run all cells and submit the generated
   `/kaggle/working/submission.parquet` from the saved notebook version. This retrains a
   transformer-only model; it does not reproduce the validation-only 50% blend.

The original `transformer_experiment.ipynb` reads prepared data and validation-score files generated by the experiment notebook; it is for analysis, not a standalone submission. Use `transformer_kaggle_submission.ipynb` for Kaggle.
