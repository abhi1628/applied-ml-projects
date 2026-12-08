# Titanic Survival

Predict which passengers survived the Titanic from ticket class, sex, age, family aboard, fare and port of embarkation.

Notebook: [titanic_survival.ipynb](titanic_survival.ipynb)

## Data

Kaggle's Titanic `train.csv`: 891 passengers, 38% survived. Downloaded on first run from a public mirror (`datasciencedojo/datasets` on GitHub). `Age` is missing for 177 passengers and `Cabin` for 687.

## Approach

- Engineered features: title parsed from the name (Mr, Mrs, Miss, Master, Rare), family size, travelling alone, and whether a cabin is recorded.
- All imputation, scaling and one-hot encoding happen inside a scikit-learn `Pipeline`, fit on training folds only.
- Logistic regression, random forest and gradient boosting compared with 5-fold stratified cross-validation on 80% of the data. The best CV model is scored once on the remaining 20%.
- Permutation importance to check what the model relies on.

## Results

| Model | CV accuracy | CV ROC AUC |
|---|---|---|
| Logistic regression | 0.826 | 0.872 |
| Random forest | 0.819 | 0.886 |
| Gradient boosting | 0.831 | 0.892 |

Gradient boosting on the held-out 179 passengers: accuracy 0.810, F1 0.746, ROC AUC 0.831. It recalls 72% of survivors at 77% precision.

![Survival rate by sex, class and port](figures/survival_rates.png)

Title, sex, class and age carry most of the signal in permutation importance. Women survived at 74% against 19% for men.

## Changes from the first version

The first version reported 82.1% accuracy, but imputed `Age` and `Embarked` using all rows before the split and label-encoded the port of embarkation as an ordered number. This version keeps preprocessing inside the pipeline, one-hot encodes categories, adds the engineered features and uses a stratified split. The test score is slightly lower and is an honest estimate.

## Run

```
pip install -r ../../requirements.txt
jupyter lab titanic_survival.ipynb
```
