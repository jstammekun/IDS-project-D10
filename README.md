# Name that LLM (Group D10)

**Authors:** Oliver Randveer, Jan Sebastian Tammekun
Course: LTAT.02.002 Introduction to Data Science, Autumn 2026

## Motivation and goal
LLM-generated texts differ in style depending on which model wrote them. The goal is to
predict which of 18 language models generated a given text (Kaggle competition
"Name that LLM") and to understand which models are easy or hard to tell apart.

## Data
- `train copy.csv`: 2,699 texts with columns `id`, `prompt_id`, `text`, `model`
  (18 models, about 150 texts each, 150 prompts, 36 to 274 words per text)
- `test copy.csv`: only a 3-row sample without labels. The full test file has to be
  downloaded from the Kaggle competition page to make a real submission.

## Files
- `IDS2026_HW07.ipynb`: project setup, business understanding and first data exploration
- `IDS2026_HW10.ipynb`: data preparation, modeling, evaluation and graphs
- `train copy.csv`, `test copy.csv`: the data used in the notebooks
- `README.md`: this file

## Method
Texts are split into train and validation sets by `prompt_id` (GroupShuffleSplit, 80/20,
random_state=1), so no prompt appears in both sets. Baseline: majority class (5.6%).
Models: TF-IDF + Logistic Regression (23.7%) and word+character TF-IDF + LinearSVC
(28.7%; 30.3% in grouped 5-fold cross-validation).

## How to repeat the analysis
1. `pip install pandas scikit-learn matplotlib seaborn jupyter`
2. Put the CSV files in the same folder as the notebooks.
3. Run `jupyter notebook IDS2026_HW10.ipynb` and choose Kernel > Restart & Run All.
