# Telco Customer Churn

Predict which telecom customers will cancel, and turn the scores into a ranked contact list for a retention team.

Notebook: [telco_customer_churn.ipynb](telco_customer_churn.ipynb)

## Data

IBM's Telco Customer Churn sample: 7,043 customers with demographics, services, contract, billing and a churn flag (26.5% churned). Downloaded on first run from IBM's GitHub repository. Eleven blank `TotalCharges` values belong to customers with zero tenure and are set to 0.

## Approach

- Stratified 75/25 split. Scaling and one-hot encoding inside a pipeline.
- Logistic regression, random forest and gradient boosting compared on ROC AUC and average precision (5-fold CV). Accuracy is not used: predicting "stays" for everyone scores 73%.
- The decision threshold is chosen from cross-validated training predictions to reach 75% recall, then applied to the test set.
- Logistic regression coefficients to explain the drivers, and a decile lift table for the ranked list.

## Results

| Model | CV ROC AUC | CV average precision |
|---|---|---|
| Logistic regression | 0.844 | 0.661 |
| Random forest | 0.846 | 0.668 |
| Gradient boosting | 0.844 | 0.669 |

The models are within 0.01 of each other, so logistic regression is kept for interpretability. On the 1,761 test customers it scores ROC AUC 0.847 and average precision 0.638.

| Threshold | Customers contacted | Churners reached | Precision |
|---|---|---|---|
| 0.50 (default) | 394 | 260 of 467 (56%) | 66% |
| 0.31 (tuned for 75% recall) | 652 | 351 of 467 (75%) | 54% |

The 10% of customers with the highest predicted risk churn at 74%, 2.8 times the base rate. The lowest three deciles churn at 1.1% to 3.4%.

![Churn rate by contract, internet service and payment method](figures/churn_by_segment.png)

![Logistic regression coefficients](figures/coefficients.png)

Short tenure, month-to-month contracts, fibre internet, electronic-check payment and having no online security or tech support raise churn risk. Two-year contracts and long tenure lower it.

## Run

```
pip install -r ../../requirements.txt
jupyter lab telco_customer_churn.ipynb
```
