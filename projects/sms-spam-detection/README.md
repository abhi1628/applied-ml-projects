# SMS Spam Detection

Classify text messages as spam or legitimate, with attention to false positives: a real message sent to the spam folder costs more than a missed spam.

Notebook: [sms_spam_detection.ipynb](sms_spam_detection.ipynb)

## Data

UCI SMS Spam Collection (Almeida, Gómez Hidalgo and Yamakami, 2011): 5,574 English messages, 13.4% spam. Downloaded on first run from a tab-separated copy on GitHub. 403 duplicate messages are removed before splitting so copies of one spam campaign cannot appear in both training and test data.

## Approach

- Stratified 80/20 split (4,136 / 1,035 messages).
- Five pipelines compared with 5-fold CV on precision, recall and F1 for the spam class: word counts with Naive Bayes, TF-IDF (unigrams and bigrams) with Naive Bayes, logistic regression and a linear SVM, and character 2- to 5-grams with a linear SVM.
- The best CV model is scored once on the test set; every test error is listed in the notebook.

## Results

| Model | CV precision | CV recall | CV F1 |
|---|---|---|---|
| Count + Naive Bayes | 0.971 | 0.904 | 0.936 |
| TF-IDF + Naive Bayes | 0.989 | 0.893 | 0.938 |
| TF-IDF + logistic regression | 0.981 | 0.895 | 0.936 |
| TF-IDF + linear SVM | 0.984 | 0.912 | 0.946 |
| Character n-grams + linear SVM | 0.994 | 0.927 | 0.959 |

On the test set the character n-gram SVM reaches spam precision 0.984, recall 0.931 and F1 0.957 (accuracy 0.989). It made 11 errors in 1,035 messages: 2 legitimate messages flagged and 9 spam missed.

![Confusion matrix](figures/confusion_matrix.png)

Character n-grams most likely help because spam is full of obfuscated words, short codes and prices ("150p", "txt", "FreeMsg") that word tokenisers split badly. Missed spam is mostly written to read like a personal message.

The four-message version this builds on is in [`basics/naive_bayes_text_intro.ipynb`](../../basics/naive_bayes_text_intro.ipynb).

## Run

```
pip install -r ../../requirements.txt
jupyter lab sms_spam_detection.ipynb
```
