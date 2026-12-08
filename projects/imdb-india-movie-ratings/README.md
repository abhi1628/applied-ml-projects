# IMDb India Movie Ratings

Predict the IMDb user rating (1 to 10) of an Indian film from its year, runtime, genres, vote count, director and three lead actors.

Notebook: [imdb_movie_ratings.ipynb](imdb_movie_ratings.ipynb)

## Data

"IMDb India Movies" from Kaggle: 15,509 titles, of which 7,919 have a rating. The CSV is committed in [`data/`](data) because Kaggle requires a login to download it. It is Latin-1 encoded.

## Approach

- Parse `Year` from `(2019)`, `Duration` from `109 min` and `Votes` from `1,086`; drop exact duplicates; use log10 of votes.
- Genres as multi-hot columns (a film can have up to three).
- Director and each lead actor target-encoded with scikit-learn's `TargetEncoder`, which uses internal cross-fitting so a film's own rating never leaks into its encoding.
- Mean baseline, ridge regression, random forest and LightGBM compared with 5-fold CV, then scored on a 20% test set.

## Results

| Model | Test MAE | Test RMSE | Test R² |
|---|---|---|---|
| Baseline (predict the mean) | 1.107 | 1.365 | -0.002 |
| LightGBM, numeric features only | 0.884 | 1.180 | 0.252 |
| Ridge | 0.855 | 1.110 | 0.338 |
| Random forest | 0.790 | 1.040 | 0.418 |
| LightGBM, all features | 0.772 | 1.025 | 0.435 |

![Mean rating by genre](figures/rating_by_genre.png)

Adding director, cast and genre raises R² from 0.25 to 0.44. Documentaries average 7.6 and horror films 4.8.

Limitations: vote counts are only known after release, so this explains ratings rather than forecasting them; and directors or actors with no other rated films fall back to the global mean.

## Changes from the first version

The first version used year, a runtime bucket and votes, and reached R² 0.10 to 0.27. It had a bug where films with missing runtime were bucketed as "Long" (`NaN <= 90` is false), and it fit the imputer on all rows before splitting. Both are fixed, and director, cast and genre are now used.

## Run

```
pip install -r ../../requirements.txt
jupyter lab imdb_movie_ratings.ipynb
```
