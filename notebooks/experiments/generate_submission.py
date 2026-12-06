from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, make_union
from sklearn.svm import LinearSVC


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
POOL_CAP_PER_MODEL = 1500
RANDOM_STATE = 1


def normalize_text(values):
    return values.fillna("").astype(str).str.casefold().str.split().str.join(" ")


train = pd.read_csv(DATA_DIR / "train.csv")
test = pd.read_csv(DATA_DIR / "test.csv")
pool = pd.read_parquet(DATA_DIR / "ntl_open_pool.parquet")
sample_submission = pd.read_parquet(DATA_DIR / "sample_submission.parquet")

required_test_columns = {"id", "text"}
required_train_columns = {"text", "model"}
required_submission_columns = ["id", "model"]
if not required_test_columns.issubset(test.columns):
    raise ValueError(f"test.csv must include columns {sorted(required_test_columns)}")
if not required_train_columns.issubset(train.columns):
    raise ValueError(f"train.csv must include columns {sorted(required_train_columns)}")
if list(sample_submission.columns) != required_submission_columns:
    raise ValueError(
        "sample_submission.parquet must have columns in this order: "
        f"{required_submission_columns}"
    )
if not test["id"].is_unique or not sample_submission["id"].is_unique:
    raise ValueError("Test and sample-submission IDs must be unique")
if not test["id"].reset_index(drop=True).equals(
    sample_submission["id"].reset_index(drop=True)
):
    raise ValueError("Test IDs do not match sample-submission IDs in row order")

class_labels = sorted(train["model"].dropna().unique())
pool_train = pool.loc[
    pool["model"].isin(class_labels) & pool["text"].notna()
].copy()

risk_flags = [
    "flag_near_train_prompt",
    "flag_train_prompt_regen",
    "flag_gemini37_routing_risk",
]
for flag in risk_flags:
    if flag in pool_train.columns:
        pool_train = pool_train.loc[
            ~pool_train[flag].fillna(False).astype(bool)
        ]

known_texts = set(normalize_text(train["text"]))
known_texts.update(normalize_text(test["text"]))
pool_train["_normalized_text"] = normalize_text(pool_train["text"])
pool_train = pool_train.loc[
    ~pool_train["_normalized_text"].isin(known_texts)
].drop_duplicates(subset="_normalized_text", keep="first")

pool_sample = pd.concat(
    [
        group.sample(
            n=min(POOL_CAP_PER_MODEL, len(group)),
            random_state=RANDOM_STATE,
        )
        for _, group in pool_train.groupby("model", sort=True)
    ],
    ignore_index=True,
)
training_data = pd.concat(
    [train[["text", "model"]], pool_sample[["text", "model"]]],
    ignore_index=True,
)

model = Pipeline(
    [
        (
            "features",
            make_union(
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    min_df=2,
                ),
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(2, 5),
                    sublinear_tf=True,
                    min_df=2,
                ),
            ),
        ),
        ("clf", LinearSVC(C=0.5)),
    ]
)
model.fit(training_data["text"], training_data["model"])
predictions = model.predict(test["text"])

submission = sample_submission.copy()
submission["model"] = predictions

output_path = PROJECT_ROOT / "submission.parquet"
submission.to_parquet(output_path, index=False)

written_submission = pd.read_parquet(output_path)
if list(written_submission.columns) != required_submission_columns:
    raise ValueError("Generated submission columns do not match the sample")
if not written_submission["id"].reset_index(drop=True).equals(
    test["id"].reset_index(drop=True)
):
    raise ValueError("Generated submission IDs do not match test.csv")
if written_submission["model"].isna().any():
    raise ValueError("Generated submission contains missing predictions")
if not set(written_submission["model"]).issubset(set(class_labels)):
    raise ValueError("Generated submission contains unknown model labels")

print(f"Training rows: {len(training_data):,}")
print(f"Test rows: {len(test):,}")
print("Predictions:")
print(written_submission.to_string(index=False))
print(f"Saved submission: {output_path}")
