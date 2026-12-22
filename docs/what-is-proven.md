# What is proven

Each claim this project makes, with its proof. The tests are in [`tests/`](https://github.com/ataturhan21/Kaggle-Blueprints/tree/main/tests), and [GitHub Actions](https://github.com/ataturhan21/Kaggle-Blueprints/actions/workflows/checks.yml) runs them. "Start run" is `./start.sh`, whose output is on the [demo page](index.md).

| Claim | Proof | State |
| --- | --- | --- |
| A fresh clone runs with 1 command | Start run; the `start` job in GitHub Actions repeats it | proven |
| 4 boosted-tree models reach 0.791 to 0.806 validation accuracy on the Titanic file | Start run: 268 validation passengers, 1 split, seed 42 | proven |
| All 4 beat always guessing the larger class (0.616) | Start run; the command fails when this is not true | proven |
| `PassengerId` separates the training file from the test file; without it they look alike | Start run: AUC 1.000 with it, 0.524 without it | proven |
| Preparation learns from the training split only | `test_preparation.py`: `test_holdout_values_do_not_change_training_imputation` | proven |
| New and missing categories are handled | `test_preparation.py`: `test_unseen_and_missing_categories_are_encodable` | proven |
| The preparation cells run in notebook order | `test_preparation.py`: `test_preparation_cells_run_in_notebook_order_with_categorical_inputs` | proven |
| Exports keep features and answers aligned, and leave the source files unchanged | `test_notebook_exports.py`: `test_export_preserves_raw_inputs_and_feature_target_alignment` | proven |
| The submission file has the columns Kaggle asks for | `test_notebook_source.py`: `test_submission_matches_the_sample_submission_schema` | proven |

## Not proven yet

| Claim | What is missing | State |
| --- | --- | --- |
| TPOT accuracy (0.828 and 0.810 in the saved notebook) | A run of the current code. The README no longer lists these scores | not proven |
| Hyperparameter search improves the models | A recorded run; the saved outputs do not match the current search settings | not proven |
| Ensembling improves the result | A recorded run compared with the best single model | not proven |
| The SHAP and feature-analysis cells work with current packages | The full notebook was not run | not proven |
| The MLflow and memory-saving steps | The start command replaces MLflow with an empty stand-in and skips `df_shrink` | not proven |
| A Kaggle leaderboard score | No submission is recorded | not proven |
