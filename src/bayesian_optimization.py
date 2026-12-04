
from pathlib import Path
import gc
import json
import time
import warnings

import numpy as np
import pandas as pd
import optuna

from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score, accuracy_score

from xgboost import XGBClassifier

warnings.filterwarnings("ignore")


# ==================================================
# 1. PATHS AND SETTINGS
# ==================================================

CSV = Path("results/training_candidates.csv")
DATA_DIR = Path("data/Student folder/train")
RESULT_DIR = Path("results")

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
FOLDS = 5

MAX_POSITIVES = 100000
MAX_NEGATIVES = 300000
MAX_VALIDATION_OBSERVATIONS = 5000

# First run: small pipeline test.
# Increase to 20 after the test succeeds.
N_TRIALS = 21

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


# ==================================================
# 2. LOAD ONE FOLD
# Same sampling procedure as cross_validate_models.py
# ==================================================

def load_fold_data(train_trips, valid_trips):

    positive_parts = []
    negative_parts = []
    validation_parts = []

    print("\nReading candidate CSV in chunks...")

    for chunk_no, chunk in enumerate(
        pd.read_csv(
            CSV,
            chunksize=CHUNK_SIZE,
            dtype={"trip_id": str}
        ),
        start=1
    ):

        training = chunk[
            chunk["trip_id"].isin(train_trips)
        ]

        validation = chunk[
            chunk["trip_id"].isin(valid_trips)
        ]

        positive = training[
            training["label"] == 1
        ]

        negative = training[
            training["label"] == 0
        ]

        if len(positive) > 0:

            positive_parts.append(positive)

            if len(negative) > 0:

                negative_parts.append(
                    negative.sample(
                        n=min(
                            len(negative),
                            3 * len(positive)
                        ),
                        random_state=RANDOM_STATE + chunk_no
                    )
                )

        if len(validation) > 0:
            validation_parts.append(validation)

    if not positive_parts or not negative_parts or not validation_parts:
        raise RuntimeError(
            "Training or validation data is empty."
        )

    positive_df = pd.concat(
        positive_parts,
        ignore_index=True
    )

    negative_df = pd.concat(
        negative_parts,
        ignore_index=True
    )

    positive_df = positive_df.sample(
        n=min(MAX_POSITIVES, len(positive_df)),
        random_state=RANDOM_STATE
    )

    negative_df = negative_df.sample(
        n=min(MAX_NEGATIVES, len(negative_df)),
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

    valid_df = pd.concat(
        validation_parts,
        ignore_index=True
    )

    positive_observations = valid_df[
        valid_df["label"] == 1
    ][
        ["trip_id", "observation"]
    ].drop_duplicates()

    if positive_observations.empty:
        raise RuntimeError(
            "No positive validation observations."
        )

    selected_observations = positive_observations.sample(
        n=min(
            MAX_VALIDATION_OBSERVATIONS,
            len(positive_observations)
        ),
        random_state=RANDOM_STATE
    )

    valid_df = valid_df.merge(
        selected_observations,
        on=["trip_id", "observation"],
        how="inner"
    )

    return train_df, valid_df


# ==================================================
# 3. PREPARE AND CACHE THE FIVE FOLDS
# ==================================================

def prepare_folds():

    if not CSV.exists():
        raise FileNotFoundError(CSV)

    trip_ids = sorted(
        p.name
        for p in DATA_DIR.iterdir()
        if p.is_dir()
    )

    if len(trip_ids) != 80:
        raise ValueError(
            f"Expected 80 training trips, found {len(trip_ids)}."
        )

    print("\nTotal training trips:", len(trip_ids))

    group_kfold = GroupKFold(n_splits=FOLDS)

    fold_cache = []

    for fold_number, (train_idx, valid_idx) in enumerate(
        group_kfold.split(
            np.zeros(len(trip_ids)),
            groups=trip_ids
        ),
        start=1
    ):

        train_trips = set(
            np.array(trip_ids)[train_idx]
        )

        valid_trips = set(
            np.array(trip_ids)[valid_idx]
        )

        assert train_trips.isdisjoint(valid_trips)

        print("\nPreparing fold:", fold_number)
        print("Training trips:", len(train_trips))
        print("Validation trips:", len(valid_trips))

        train_df, valid_df = load_fold_data(
            train_trips,
            valid_trips
        )

        fold_cache.append({
            "X_train": train_df[FEATURES].to_numpy(
                dtype=np.float32
            ),
            "y_train": train_df["label"].to_numpy(
                dtype=np.int8
            ),
            "X_valid": valid_df[FEATURES].to_numpy(
                dtype=np.float32
            ),
            "y_valid": valid_df["label"].to_numpy(
                dtype=np.int8
            ),
            "valid_meta": valid_df[
                ["trip_id", "observation", "label"]
            ].reset_index(drop=True)
        })

        print("Training rows:", len(train_df))
        print("Validation rows:", len(valid_df))

        del train_df, valid_df
        gc.collect()

    print("\nAll five folds are ready.")

    return fold_cache


# ==================================================
# 4. OPTUNA OBJECTIVE
# ==================================================

fold_results = []


def objective(trial):

    params = {
        "n_estimators": trial.suggest_int(
            "n_estimators", 100, 250
        ),

        "max_depth": trial.suggest_int(
            "max_depth", 3, 10
        ),

        "learning_rate": trial.suggest_float(
            "learning_rate", 0.02, 0.20, log=True
        ),

        "subsample": trial.suggest_float(
            "subsample", 0.7, 1.0
        ),

        "colsample_bytree": trial.suggest_float(
            "colsample_bytree", 0.7, 1.0
        ),

        "min_child_weight": trial.suggest_int(
            "min_child_weight", 1, 10
        ),

        "gamma": trial.suggest_float(
            "gamma", 0.0, 3.0
        ),

        "reg_lambda": trial.suggest_float(
            "reg_lambda", 0.5, 10.0
        )
    }

    scores = []
    current_fold_results = []

    print("\n" + "=" * 60)
    print("OPTUNA TRIAL:", trial.number)
    print("=" * 60)

    for fold_number, fold in enumerate(
        FOLD_CACHE,
        start=1
    ):

        model = XGBClassifier(
            **params,
            eval_metric="logloss",
            tree_method="hist",
            random_state=RANDOM_STATE,
            n_jobs=2
        )

        start_time = time.time()

        model.fit(
            fold["X_train"],
            fold["y_train"]
        )

        training_time = time.time() - start_time

        probabilities = model.predict_proba(
            fold["X_valid"]
        )[:, 1]

        predictions = (
            probabilities >= 0.5
        ).astype(int)

        macro_f1 = f1_score(
            fold["y_valid"],
            predictions,
            average="macro",
            zero_division=0
        )

        accuracy = accuracy_score(
            fold["y_valid"],
            predictions
        )

        # Observation-level Top-1 accuracy.
        scored_df = fold["valid_meta"].copy()

        scored_df["score"] = probabilities

        best_indices = scored_df.groupby(
            ["trip_id", "observation"]
        )["score"].idxmax()

        best_candidates = scored_df.loc[
            best_indices
        ]

        top1_accuracy = float(
            best_candidates["label"].mean()
        )

        scores.append(macro_f1)

        result = {
            "Trial": trial.number,
            "Fold": fold_number,
            "Macro_F1": macro_f1,
            "Candidate_Accuracy": accuracy,
            "Top1_Accuracy": top1_accuracy,
            "Training_Time": training_time
        }

        current_fold_results.append(result)
        fold_results.append(result)

        print(
            f"Fold {fold_number}: "
            f"Macro F1={macro_f1:.4f}, "
            f"Top-1={top1_accuracy:.4f}"
        )

        del model, probabilities, predictions
        gc.collect()

    mean_score = float(np.mean(scores))

    trial.set_user_attr(
        "fold_metrics",
        current_fold_results
    )

    trial.set_user_attr(
        "macro_f1_std",
        float(np.std(scores))
    )

    print("\nMean five-fold Macro F1:", mean_score)

    return mean_score


# ==================================================
# 5. RUN BAYESIAN OPTIMISATION
# ==================================================

if __name__ == "__main__":

    print("=" * 65)
    print("PATHSNAP - BAYESIAN HYPERPARAMETER OPTIMISATION")
    print("=" * 65)

    FOLD_CACHE = prepare_folds()

    storage = "sqlite:///results/optuna_xgboost.db"

    study = optuna.create_study(
        study_name="pathsnap_xgboost_optimization",
        direction="maximize",
        sampler=optuna.samplers.TPESampler(
            seed=RANDOM_STATE,
            n_startup_trials=3
        ),
        storage=storage,
        load_if_exists=True
    )

    # Add the exact baseline if it is not already in the study.
    baseline_exists = any(
        trial.params == BASELINE_PARAMS
        for trial in study.trials
    )

    if not baseline_exists:
        study.enqueue_trial(BASELINE_PARAMS)

    print("\nStarting optimisation...")
    print("Additional trials:", N_TRIALS)

    study.optimize(
        objective,
        n_trials=N_TRIALS,
        n_jobs=1
    )

    # Save all trial records.
    trials_df = study.trials_dataframe(
        attrs=(
            "number",
            "value",
            "params",
            "state",
            "user_attrs"
        )
    )

    trials_df.to_csv(
        RESULT_DIR / "optuna_xgboost_trials.csv",
        index=False
    )

    # Save fold-level results from this run.
    pd.DataFrame(fold_results).to_csv(
        RESULT_DIR / "optuna_xgboost_fold_results.csv",
        index=False
    )

    # Save the best hyperparameters.
    best_output = {
        "best_trial": study.best_trial.number,
        "best_macro_f1": study.best_value,
        "best_params": study.best_params
    }

    with open(
        RESULT_DIR / "optuna_xgboost_best_params.json",
        "w"
    ) as file:
        json.dump(
            best_output,
            file,
            indent=4
        )

    print("\n" + "=" * 65)
    print("OPTIMISATION COMPLETED")
    print("=" * 65)

    print("Best trial:", study.best_trial.number)
    print("Best Macro F1:", study.best_value)
    print("\nBest parameters:")

    for key, value in study.best_params.items():
        print(f"{key}: {value}")

    print("\nSaved files:")
    print("results/optuna_xgboost_trials.csv")
    print("results/optuna_xgboost_fold_results.csv")
    print("results/optuna_xgboost_best_params.json")
    print("results/optuna_xgboost.db")
