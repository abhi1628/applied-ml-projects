# Airline Passenger Forecasting

Forecast monthly international airline passengers 24 months ahead, and compare three standard methods against a held-out period.

Notebook: [airline_passenger_forecasting.ipynb](airline_passenger_forecasting.ipynb)

## Data

Box, Jenkins and Reinsel's airline series (series G): monthly totals in thousands, January 1949 to December 1960. Downloaded on first run from the seaborn-data repository. The series has a strong trend and a yearly cycle whose size grows with the level (July and August about 22% above trend, November 20% below).

## Approach

- Train on 1949 to 1958 (120 months), test on 1959 to 1960 (24 months).
- Seasonal naive baseline: repeat the last training year.
- Holt-Winters: additive damped trend, multiplicative seasonality.
- SARIMA(0,1,1)(0,1,1)12 on log passengers, the classic "airline model"; differencing and ACF checked in the notebook.
- The final model is refit on all 144 months to forecast 1961 to 1962 with 95% intervals.

## Results

| Model | MAE | RMSE | MAPE |
|---|---|---|---|
| Seasonal naive | 71.3 | 77.0 | 15.5% |
| Holt-Winters | 36.5 | 41.0 | 8.0% |
| SARIMA (log) | 39.4 | 43.2 | 8.5% |

![Forecasts against the held-out data](figures/forecasts.png)

Both models halve the baseline's error. Holt-Winters is slightly more accurate here; SARIMA is used for the final forecast because its 95% intervals covered all 24 test months. Both underestimate the 1960 summer peak.

## Run

```
pip install -r ../../requirements.txt
jupyter lab airline_passenger_forecasting.ipynb
```
