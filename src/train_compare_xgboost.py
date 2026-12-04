
from pathlib import Path
import json
import time
import joblib
import numpy as np
import pandas as pd

from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss
)

# --------------------------------------------------
# 1. PATHS AND SETTINGS
# --------------------------------------------------

TRAIN_CSV = Path("results/training_candidates.csv")
STUDENT_CSV = Path("results/student_test_candidates.csv")

MODEL_DIR = Path("models")
RESULT_DIR = Path("results")

PARAMS_FILE = Path("results/optuna_xgboost_best_params.json")

MODEL_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)

FEATURES = [
    "distance_m",
    "road_length_m",
    "direction_difference",
    "projection",
    "gps_step_distance_m"
]

CHUNK_SIZE = 200000
RANDOM_STATE = 42

# --------------------------------------------------
# 2. BASELINE AND TUNED PARAMETERS
# --------------------------------------------------

BASELINE_PARAMS = {
    "n_estimators": 150,
    "max_depth": 8,
    "learning_rate": 0.08,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
    "min_child_weight": 1,
    "gamma": 0.0,
    "reg_lambda": 1.0
}

with open(PARAMS_FILE, "r") as file:
    optimization_data = json.load(file)

TUNED_PARAMS = optimization_data["best_params"]

# --------------------------------------------------
# 3. VERIFY INPUT FILES
# --------------------------------------------------

for path in [TRAIN_CSV, STUDENT_CSV, PARAMS_FILE]:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

print("=" * 65)
print("PATHSNAP - BASELINE VS BAYESIAN-OPTIMISED XGBOOST")
print("=" * 65)

# --------------------------------------------------
# 4. LOAD ALL 80 TRAINING TRIPS
# --------------------------------------------------

DATA_DIR = Path("data/Student folder/train")

training_trip_ids = sorted(
    p.name for p in DATA_DIR.iterdir() if p.is_dir()
)

if len(training_trip_ids) != 80:
    raise ValueError(
        f"Expected 80 training trips, found {len(training_trip_ids)}"
    )

training_trip_ids = set(training_trip_ids)

print("\nTraining trips:", len(training_trip_ids))

# --------------------------------------------------
# 5. LOAD TRAINING CANDIDATES IN CHUNKS
# --------------------------------------------------

positive_parts = []
negative_parts = []

print("\nReading training candidates...")

for chunk_no, chunk in enumerate(
    pd.read_csv(
        TRAIN_CSV,
        chunksize=CHUNK_SIZE,
        dtype={"trip_id": str}
    ),
    start=1
):

    training = chunk[
        chunk["trip_id"].isin(training_trip_ids)
    ]

    positive = training[training["label"] == 1]
    negative = training[training["label"] == 0]

    if len(positive) > 0:
        positive_parts.append(positive)

        if len(negative) > 0:
            negative_parts.append(
                negative.sample(
                    n=min(len(negative), 3 * len(positive)),
                    random_state=RANDOM_STATE + chunk_no
                )
            )

    print(f"Processed chunk {chunk_no}")

if not positive_parts or not negative_parts:
    raise ValueError("Training candidates are incomplete.")

# --------------------------------------------------
# 6. PREPARE FINAL TRAINING DATA
# --------------------------------------------------

positive_df = pd.concat(
    positive_parts,
    ignore_index=True
)

negative_df = pd.concat(
    negative_parts,
    ignore_index=True
)

positive_df = positive_df.sample(
    n=min(100000, len(positive_df)),
    random_state=RANDOM_STATE
)

negative_df = negative_df.sample(
    n=min(300000, len(negative_df)),
    random_state=RANDOM_STATE
)

train_df = pd.concat(
    [positive_df, negative_df],
    ignore_index=True
)

train_df = train_df.sample(
    frac=1,
    random_state=RANDOM_STATE
).reset_index(drop=True)

X_train = train_df[FEATURES].astype("float32")
y_train = train_df["label"].astype("int8")

print("\nTRAINING DATA SUMMARY")
print("Training rows:", len(train_df))
print("Positive rows:", int(y_train.sum()))
print("Negative rows:", int((y_train == 0).sum()))

# --------------------------------------------------
# 7. LOAD STUDENT-TEST DATA
# --------------------------------------------------

print("\nLoading student-test candidates...")

student_df = pd.read_csv(
    STUDENT_CSV,
    dtype={"trip_id": str}
)

if student_df.empty:
    raise ValueError("Student-test dataset is empty.")

if student_df[FEATURES].isnull().any().any():
    raise ValueError("Student-test features contain missing values.")

if student_df["label"].isnull().any():
    raise ValueError("Student-test labels contain missing values.")

X_student = student_df[FEATURES].astype("float32")
y_student = student_df["label"].astype("int8")

print("Student-test rows:", len(student_df))
print("Student-test trips:", student_df["trip_id"].nunique())
print("Student-test observations:",
      student_df[["trip_id", "observation"]].drop_duplicates().shape[0])

# --------------------------------------------------
# 8. DEFINE BOTH MODELS
# --------------------------------------------------

models = {
    "Baseline": XGBClassifier(
        **BASELINE_PARAMS,
        eval_metric="logloss",
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=2
    ),

    "Tuned": XGBClassifier(
        **TUNED_PARAMS,
        eval_metric="logloss",
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=2
    )
}

# --------------------------------------------------
# 9. TRAIN AND EVALUATE
# --------------------------------------------------

results = []
prediction_df = student_df[
    ["trip_id", "observation", "arc_id", "label"]
].copy()

for name, model in models.items():

    print("\n" + "=" * 55)
    print("TRAINING:", name)
    print("=" * 55)

    start = time.time()

    model.fit(X_train, y_train)

    training_time = time.time() - start

    probabilities = model.predict_proba(X_student)[:, 1]

    predictions = (probabilities >= 0.5).astype(int)

    macro_f1 = f1_score(
        y_student,
        predictions,
        average="macro",
        zero_division=0
    )

    accuracy = accuracy_score(
        y_student,
        predictions
    )

    student_scores = student_df[
        ["trip_id", "observation", "label"]
    ].copy()

    student_scores["score"] = probabilities

    best_indices = student_scores.groupby(
        ["trip_id", "observation"]
    )["score"].idxmax()

    best_candidates = student_scores.loc[best_indices]

    top1_accuracy = best_candidates["label"].mean()

    candidate_log_loss = log_loss(
        y_student,
        probabilities,
        labels=[0, 1]
    )

    filename = (
        f"xgboost_{name.lower()}_full_train.joblib"
    )

    joblib.dump(model, MODEL_DIR / filename)

    prediction_df[f"{name.lower()}_probability"] = probabilities

    results.append({
        "Model": name,
        "Macro_F1": macro_f1,
        "Top1_Accuracy": top1_accuracy,
        "Candidate_Accuracy": accuracy,
        "Log_Loss": candidate_log_loss,
        "Training_Time_Seconds": training_time
    })

    print("Macro F1:", round(macro_f1, 5))
    print("Top-1 accuracy:", round(top1_accuracy, 5))
    print("Candidate accuracy:", round(accuracy, 5))
    print("Log loss:", round(candidate_log_loss, 5))
    print("Training time:", round(training_time, 2), "seconds")
    print("Saved:", filename)

# --------------------------------------------------
# 10. SAVE COMPARISON AND PREDICTIONS
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    RESULT_DIR / "xgboost_student_test_comparison.csv",
    index=False
)

prediction_df.to_csv(
    RESULT_DIR / "student_test_xgboost_predictions.csv",
    index=False
)

print("\n" + "=" * 65)
print("FINAL STUDENT-TEST COMPARISON")
print("=" * 65)

print(results_df.to_string(index=False))

print("\nGENERATED FILES")
print("models/xgboost_baseline_full_train.joblib")
print("models/xgboost_tuned_full_train.joblib")
print("results/xgboost_student_test_comparison.csv")
print("results/student_test_xgboost_predictions.csv")

print("\nEXPERIMENT COMPLETED")

