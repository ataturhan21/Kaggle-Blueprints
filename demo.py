"""Run the notebook's own cells on the Titanic files in input/ and print the scores of its 4 boosted-tree models.

Nothing here re-implements the notebook: each step executes a cell of "notebooks/Tabular Data Notebook.ipynb".
2 things are replaced so that no server and no fastai install is needed: MLflow calls do nothing, and the
memory-saving step (df_shrink) is skipped.
"""

import contextlib
import importlib.util
import io
import json
import os
import sys
import warnings
from functools import partial
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("OMP_NUM_THREADS", "1")  # small data: 1 thread is faster and gives the same result each time
if sys.platform == "darwin" and "DYLD_FALLBACK_LIBRARY_PATH" not in os.environ:
    # LightGBM and XGBoost need the OpenMP library, which a new Mac lacks. Restart with the copy in scikit-learn.
    openmp = Path(importlib.util.find_spec("sklearn").origin).parent / ".dylibs"
    os.execve(sys.executable, [sys.executable, *sys.argv], {**os.environ, "DYLD_FALLBACK_LIBRARY_PATH": str(openmp)})

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import MinMaxScaler
from xgboost import DMatrix, XGBClassifier, cv

ROOT = Path(__file__).resolve().parent
CELLS = json.loads((ROOT / "notebooks" / "Tabular Data Notebook.ipynb").read_text(encoding="utf-8"))["cells"]
SEED = 42


def run(text, space, quiet=True):
    """Execute the 1st notebook code cell that contains the text."""
    for cell in CELLS:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and text in source and not source.startswith("%%"):
            with contextlib.redirect_stdout(io.StringIO() if quiet else sys.stdout):
                exec(source, space)
            return
    raise SystemExit(f"Notebook cell not found: {text}")


def main():
    warnings.filterwarnings("ignore")
    np.random.seed(SEED)
    train = pd.read_csv(ROOT / "input" / "train.csv")
    test = pd.read_csv(ROOT / "input" / "test.csv")
    print(f"Titanic files: {len(train)} labelled rows, {len(test)} rows without a label")

    space = {
        "pd": pd, "np": np, "DMatrix": DMatrix, "cv": cv, "SimpleImputer": SimpleImputer,
        "train_test_split": train_test_split, "MinMaxScaler": MinMaxScaler, "StratifiedKFold": StratifiedKFold,
        "cross_val_score": cross_val_score, "classification_report": classification_report,
        "HistGradientBoostingClassifier": HistGradientBoostingClassifier, "LGBMClassifier": partial(LGBMClassifier, verbosity=-1),
        "XGBClassifier": XGBClassifier, "CatBoostClassifier": partial(CatBoostClassifier, thread_count=1, allow_writing_files=False),
        "train_org": train, "test_org": test, "train": train.copy(), "test": test.copy(),
        "log": SimpleNamespace(info=lambda text: None),
        "mlflow": SimpleNamespace(start_run=lambda **kwargs: contextlib.nullcontext(), log_metric=lambda *args: None),
        "experiment": SimpleNamespace(experiment_id="0"),
        "C": SimpleNamespace(
            RANDOM_SEED=SEED, KFOLD_SPLIT=5, EVAL_METRIC="accuracy",
            USE_HISTGBM=True, USE_LIGHTGBM=True, USE_XGBOOST=True, USE_CATBOOST=True,
        ),
    }

    print("\nCan a model tell the training file from the test file? (0.5 = no, 1.0 = yes)")
    run('X_train["AV_label"] = 0', space)
    with_id = space["cross_val_results"]["test-auc-mean"].iloc[-1]
    print(f"  with PassengerId     AUC {with_id:.3f}")
    run('X = X.drop(["PassengerId"], axis=1)', space)
    run("XGBdata = DMatrix(data=X, label=y)\ncross_val_results = cv(", space)
    without_id = space["cross_val_results"]["test-auc-mean"].iloc[-1]
    print(f"  without PassengerId  AUC {without_id:.3f}")

    run("X_train_org = train.drop(", space)
    run("cat_cols = [", space)
    run("X_train, X_val, y_train, y_val = train_test_split(", space)
    run("category_encoder = OrdinalEncoder", space)
    run("scaler = MinMaxScaler()", space)
    x_train, x_val, y_train, y_val = (space[name] for name in ("X_train", "X_val", "y_train", "y_val"))
    print(f"\nSplit: {len(x_train)} training rows, {len(x_val)} validation rows")

    guess = max(y_val.mean(), 1 - y_val.mean())
    print(f"\n{'Model (default settings)':<26}{'5-fold accuracy':>16}{'validation':>12}")
    print(f"{'always guess the larger':<26}{'':>16}{guess:>12.3f}")
    lowest = 1.0
    for name, flag in (("HistGradientBoosting", "HISTGBM"), ("LightGBM", "LIGHTGBM"), ("XGBoost", "XGBOOST"), ("CatBoost", "CATBOOST")):
        run(f"if C.USE_{flag}:", space)
        folds = float(np.mean(space["scores"]))
        validation = accuracy_score(y_val, space["clf"].fit(x_train, y_train).predict(x_val))
        lowest = min(lowest, folds, validation)
        print(f"{name:<26}{folds:>16.3f}{validation:>12.3f}")
    if lowest <= guess:
        sys.exit("FAILED: a model is no better than guessing")
    print("OK: all 4 models beat guessing")


if __name__ == "__main__":
    main()
