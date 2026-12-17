# Applied ML Projects

Data science and machine learning projects in Python, from a first k-nearest-neighbours classifier to churn modelling, text classification, clustering, time-series forecasting and a small image CNN. Each project is a self-contained folder with a notebook, a README and the figures it produces. Every notebook runs top to bottom and downloads its own data.

## Projects

| Project | Task | Data | Methods | Result (held-out test set) |
|---|---|---|---|---|
| [Telco customer churn](projects/telco-customer-churn) | Binary classification | IBM Telco, 7,043 customers | Logistic regression, random forest, gradient boosting, threshold tuning | ROC AUC 0.847; top risk decile churns at 74% vs 27% base rate |
| [California housing prices](projects/california-housing) | Regression | 1990 census, 20,640 block groups | Feature ratios, linear model, random forest, XGBoost | XGBoost RMSE $42.7k, R² 0.860 |
| [IMDb India movie ratings](projects/imdb-india-movie-ratings) | Regression | Kaggle, 7,919 rated films | Target encoding of director and cast, LightGBM | MAE 0.77 stars, R² 0.435 (baseline R² 0.00) |
| [Titanic survival](projects/titanic-survival) | Binary classification | Kaggle Titanic, 891 passengers | Feature engineering, leakage-free pipelines, gradient boosting | Accuracy 0.810, ROC AUC 0.831 |
| [SMS spam detection](projects/sms-spam-detection) | Text classification | UCI SMS Spam Collection, 5,574 messages | TF-IDF, character n-grams, Naive Bayes, linear SVM | Spam precision 0.984, recall 0.931 |
| [Mall customer segmentation](projects/mall-customer-segmentation) | Clustering | Mall Customers, 200 members | k-means, Gaussian mixture, Ward; silhouette and ARI | 6 segments, silhouette 0.43, ARI 0.88 vs Ward |
| [Airline passenger forecasting](projects/airline-passenger-forecasting) | Time-series forecasting | Box-Jenkins airline series, 1949-1960 | Seasonal naive, Holt-Winters, SARIMA | 24-month MAPE 8.0% (naive baseline 15.5%) |
| [Plant disease classification](projects/plant-disease-classification) | Image classification | PlantVillage, 1,652 leaf photos, 6 classes | CNN in Keras, optimizer and loss comparison over 3 seeds, leaf-level split | Accuracy 0.997 (1 error in 331); a colour-histogram baseline matches it |
| [Image steganography](projects/image-steganography) | Image processing | scikit-learn sample image | LSB embedding in NumPy, PSNR | 102 KB capacity in a 640×427 image, PSNR 54 dB at half capacity |
| [Pizza shop chatbot](projects/pizza-chatbot) | Intent classification | 15 hand-written intents | Bag of words, Naive Bayes, confidence fallback | Command-line bot plus failure analysis |
| [Wind speed from a weather API](projects/weather-api-wind-speed) | Data collection | OpenWeatherMap API | REST requests, pandas, random forest | API workflow demo (needs a free API key) |

## Basics

Short notebooks from when this repository started, kept as reference.

| Notebook | Topic |
|---|---|
| [iris_knn.ipynb](basics/iris_knn.ipynb) | Train/test split, k-NN, cross-validation over k |
| [naive_bayes_text_intro.ipynb](basics/naive_bayes_text_intro.ipynb) | Bag of words and Naive Bayes on four messages |
| [matplotlib_pie_charts.ipynb](basics/matplotlib_pie_charts.ipynb) | `plt.pie` options, and the same data as a bar chart |

## Layout

```
.
├── basics/                     short teaching notebooks
├── projects/
│   └── <project>/
│       ├── README.md           problem, data, approach, results
│       ├── <project>.ipynb     executed notebook
│       ├── figures/            charts used in the README
│       └── data/               downloaded on first run (git-ignored)
├── requirements.txt
└── LICENSE
```

## Running the notebooks

Python 3.11 or newer.

```
git clone https://github.com/abhi1628/applied-ml-projects.git
cd applied-ml-projects
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install tensorflow           # only for plant-disease-classification
jupyter lab
```

Open a notebook from its own project folder so relative paths resolve. Each notebook downloads its dataset into `data/` next to it the first time it runs. The IMDb dataset is committed because Kaggle requires a login to download it.

All splits and models use `random_state=42`. The committed outputs were produced with Python 3.13, NumPy 2.5, pandas 3.1, scikit-learn 1.9, XGBoost 3.4, LightGBM 4.7, statsmodels 0.15 and TensorFlow 2.22 (Keras 3.16). Other versions should give the same conclusions with small differences in the last decimal places.

## License

MIT. See [LICENSE](LICENSE).
