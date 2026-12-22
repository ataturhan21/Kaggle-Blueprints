# Kaggle Blueprints: recorded run

This is the real output of 1 command, `./start.sh`, run on the current code. It executes the notebook's own preparation cells and 4 boosted-tree model cells on the Titanic files in the repository.

| Model, default settings | 5-fold accuracy | Validation accuracy (268 passengers the model never saw) |
| --- | --- | --- |
| Always guess the larger class | | 0.616 |
| HistGradientBoosting | 0.809 | **0.806** |
| LightGBM | 0.811 | 0.795 |
| XGBoost | 0.793 | 0.791 |
| CatBoost | **0.825** | 0.791 |

These numbers are for 1 split of this file. The differences between the 4 models are small: 0.015 is 4 passengers. They are not a Kaggle score.

## Output

```text
Titanic files: 891 labelled rows, 418 rows without a label

Can a model tell the training file from the test file? (0.5 = no, 1.0 = yes)
  with PassengerId     AUC 1.000
  without PassengerId  AUC 0.524

Split: 623 training rows, 268 validation rows

Model (default settings)   5-fold accuracy  validation
always guess the larger                          0.616
HistGradientBoosting                 0.809       0.806
LightGBM                             0.811       0.795
XGBoost                              0.793       0.791
CatBoost                             0.825       0.791
OK: all 4 models beat guessing
```

The 2 AUC lines show why `PassengerId` must go: with it, a model tells the training file from the test file every time. Without it, the 2 files look alike.

## Run it yourself

```bash
git clone https://github.com/ataturhan21/Kaggle-Blueprints.git
cd Kaggle-Blueprints
./start.sh
```

It needs [uv](https://docs.astral.sh/uv/getting-started/installation/) and an internet connection for the packages.

[What is proven, and what is not](what-is-proven.md) · [Source code](https://github.com/ataturhan21/Kaggle-Blueprints) · [Notebook](https://github.com/ataturhan21/Kaggle-Blueprints/blob/main/notebooks/Tabular%20Data%20Notebook.ipynb)
