# Mall Customer Segmentation

Group shopping-mall members into segments by age, annual income and spending score, and describe each segment so it can be targeted differently.

Notebook: [mall_customer_segmentation.ipynb](mall_customer_segmentation.ipynb)

## Data

"Mall Customer Segmentation Data" (Kaggle): 200 members with gender, age, annual income (k$) and a 1-100 spending score assigned by the mall. Downloaded on first run from a GitHub mirror. It is a small teaching dataset, so results show the method rather than a business finding.

## Approach

- Standardise age, income and spending score.
- Choose k with the elbow curve and mean silhouette for k = 2 to 10.
- Check that the clusters are not a k-means artefact: compare with a Gaussian mixture and Ward hierarchical clustering using the adjusted Rand index (ARI).
- Profile each segment by size, mean age, income, spending and share of women.

## Results

Silhouette peaks at k = 6 (0.427). Ward clustering agrees closely with k-means (ARI 0.88); the Gaussian mixture less so (ARI 0.70).

| Segment | Customers | Mean age | Mean income (k$) | Mean spending |
|---|---|---|---|---|
| Younger, low income, high spending | 24 | 25 | 26 | 77 |
| Middle-aged, low income, low spending | 21 | 46 | 26 | 19 |
| Older, mid income, average spending | 45 | 56 | 54 | 49 |
| Younger, mid income, average spending | 38 | 27 | 58 | 48 |
| Younger, high income, high spending | 39 | 33 | 87 | 82 |
| Middle-aged, high income, low spending | 33 | 42 | 89 | 17 |

![Segments by income, age and spending](figures/segments.png)

The high-income, low-spending group is the clearest opportunity: they can afford more but do not spend it at this mall.

## Run

```
pip install -r ../../requirements.txt
jupyter lab mall_customer_segmentation.ipynb
```
