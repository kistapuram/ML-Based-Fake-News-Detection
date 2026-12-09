# ML-Based Fake News Detection

![python](https://img.shields.io/badge/python-3.11-3776AB?style=flat-square&logo=python&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit-learn-TF--IDF + Naive Bayes-F7931E?style=flat-square&logo=scikitlearn&logoColor=white) ![Jupyter](https://img.shields.io/badge/Jupyter-notebook-F37626?style=flat-square&logo=jupyter&logoColor=white)

A text classifier that tells whether a news article is likely **true or fake**, built with TF-IDF features and a Multinomial Naive Bayes model, in a single notebook you can read top to bottom.

## Result

| Metric | Value |
|---|---|
| **Accuracy** | **93.9%** on a held-out 20% test set (8,980 articles) |
| Precision / recall, true news | 0.94 / 0.93 |
| Precision / recall, fake news | 0.93 / 0.95 |

## Method

1. Load the two collections of articles (`True.csv` and `Fake.csv`), label them and combine them.
2. Split 80/20 with a fixed seed (42).
3. Train a scikit-learn pipeline: `TfidfVectorizer` followed by `MultinomialNB`.
4. Evaluate with accuracy and a classification report.
5. Try it: the last cells classify a sample article and then any text you type in.

The notebook is [`ML_based_FakeNewsDetection.ipynb`](ML_based_FakeNewsDetection.ipynb), and it explains TF-IDF and Naive Bayes in plain language.

## Run it

```bash
pip install pandas scikit-learn jupyter matplotlib
jupyter notebook ML_based_FakeNewsDetection.ipynb
```

The datasets are **not included** in this repository. Place `True.csv` and `Fake.csv` (each with a `text` column) next to the notebook before running it.

## Good to know

The model learns the writing patterns of its training articles, not facts, and accuracy on one dataset does not guarantee the same results on news from other sources or on very short claims. For example, it classes "the sun rises in the East" as true because of how the text reads, not because it knows it to be so.
