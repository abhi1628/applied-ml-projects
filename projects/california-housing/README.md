# California Housing Prices

Predict the median house value of a California census block group from its location, housing stock, population and median income.

Notebook: [california_housing.ipynb](california_housing.ipynb)

## Data

`housing.csv` from Aurélien Géron's *Hands-On Machine Learning*, based on the 1990 California census (Pace and Barry, 1997). 20,640 block groups, 9 numeric columns and `ocean_proximity`. Downloaded on first run from the book's GitHub repository.

Two quirks: `total_bedrooms` is missing for 207 rows, and values are capped at $500,001 (965 rows), so errors at the top end are understated.

## Approach

- Stratified 80/20 split on income bands so the test set matches the income mix of the full data.
- Ratio features: rooms per household, bedrooms per room, people per household.
- Median imputation, scaling and one-hot encoding inside a pipeline.
- Linear regression, a depth-8 decision tree, a random forest and XGBoost compared with 5-fold CV, then scored on the test set.

## Results

| Model | Test RMSE | Test MAE | Test R² |
|---|---|---|---|
| Linear regression | $66,803 | $48,966 | 0.658 |
| Decision tree (depth 8) | $61,760 | $42,742 | 0.707 |
| Random forest | $48,012 | $31,682 | 0.823 |
| XGBoost | $42,735 | $28,120 | 0.860 |

![House values by location](figures/price_map.png)

Median income is the strongest single predictor (r = 0.69), followed by location: coastal districts around the Bay Area and Los Angeles are the most expensive.

## Changes from the first version

The first version fit a `KNeighborsClassifier` to the price column, which treats each distinct price as a class and produced a meaningless 1.3% "accuracy". It also forward-filled missing bedrooms and printed an R² score labelled as accuracy. This version treats the problem as regression throughout and reports RMSE, MAE and R².

## Run

```
pip install -r ../../requirements.txt
jupyter lab california_housing.ipynb
```
