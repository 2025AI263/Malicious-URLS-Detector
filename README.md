<div align="center">

# 🛡️ Malicious URL Detector

**An end-to-end scikit-learn machine learning pipeline that classifies URLs as malicious or benign, with a modern Streamlit dashboard.**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Pipeline-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![F1](https://img.shields.io/badge/Test%20F1-99.62%25-1F9D74)
![ROC-AUC](https://img.shields.io/badge/ROC--AUC-0.9992-1F7FC0)

</div>

---

## Table of Contents
1. [Overview](#overview)
2. [Key Features](#key-features)
3. [Tech Stack](#tech-stack)
4. [Dataset](#dataset)
5. [How It Works](#how-it-works)
6. [Feature Engineering](#feature-engineering)
7. [Training and Evaluation](#training-and-evaluation)
8. [Results](#results)
9. [Dashboard](#dashboard)
10. [Getting Started](#getting-started)
11. [Usage](#usage)
12. [Project Structure](#project-structure)
13. [Course Requirements Checklist](#course-requirements-checklist)
14. [Limitations](#limitations)
15. [Future Work](#future-work)
16. [Deployment](#deployment)

---

## Overview

Phishing and malware links are one of the most common ways people get scammed online. Blocklists only catch URLs that are **already known**, so brand-new malicious links slip through. A fake address such as `paypa1-secure-login.xyz` can look real at a glance.

This project trains a machine learning model that learns the **patterns of how malicious URLs look** and flags new ones it has never seen before.

- **Task:** binary classification (`1` = malicious, `0` = benign)
- **Input:** a single raw URL string
- **Output:** the probability that the URL is malicious, plus a verdict based on an adjustable threshold
- **Course project:** *Programming for AI, Project 2: scikit-learn ML Pipeline*

## Key Features

- **Single end-to-end Pipeline:** feature extraction, scaling, encoding, TF-IDF and the classifier live in one scikit-learn `Pipeline`, so preprocessing is fitted only on training data (**no data leakage**)
- **Three feature views of every URL:** 24 handcrafted numeric features, the top-level domain (TLD), and character n-gram TF-IDF
- **Cross-validated hyperparameter search** with `RandomizedSearchCV` and a stratified K-fold
- **Honest evaluation:** stratified held-out test set used exactly once, compared against a majority-class baseline
- **Complete metrics:** precision, recall, F1, ROC-AUC, confusion matrix, ROC curve and feature-importance plot
- **Reproducible:** fixed seeds (`random_state=42`), saved model with `joblib`, dependencies in `requirements.txt`
- **Modern Streamlit dashboard:** scan many URLs at once, tune the decision threshold, export results to CSV and inspect model performance
- **Robust inputs:** malformed URLs never crash the pipeline

## Tech Stack

| Area | Tools |
|---|---|
| Language | Python 3.13 |
| Machine learning | scikit-learn (Pipeline, ColumnTransformer, RandomizedSearchCV) |
| Data handling | pandas, NumPy, SciPy |
| Visualisation | Matplotlib |
| Model persistence | joblib |
| Web dashboard | Streamlit |

## Dataset

| Property | Value |
|---|---|
| File | `data/dataset.csv` |
| Columns | `url`, `label` (benign / malicious), `result` (0 / 1) |
| Total URLs | 632,516 |
| Class balance | 316,254 benign and 316,254 malicious (50 / 50) |
| Duplicates | none |
| Used for training | random subsample of **20,000** URLs (16,000 train / 4,000 test) |

The CSV is large, so it is excluded from the repository by `.gitignore`. Download it and place it in `data/`. A tiny synthetic file (`data/demo_urls.csv`) is included only to smoke-test that the code runs. **Do not report its scores**, it is intentionally easy.

## How It Works

```mermaid
flowchart LR
    A["Raw URL"] --> B["ColumnTransformer"]
    B --> B1["Handcrafted features<br/>Imputer + StandardScaler"]
    B --> B2["TLD<br/>OneHotEncoder"]
    B --> B3["Character 3-5 grams<br/>TF-IDF"]
    B1 --> C["Classifier<br/>Logistic Regression / Random Forest"]
    B2 --> C
    B3 --> C
    C --> D["Malicious probability"]
    D --> E["Verdict at chosen threshold"]
```

```
raw URL
  -> ColumnTransformer
       hand : UrlFeatureExtractor -> SimpleImputer -> StandardScaler
       tld  : TldExtractor        -> OneHotEncoder(handle_unknown="ignore", min_frequency=20)
       txt  : TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_features=10000, sublinear_tf=True)
  -> Classifier (LogisticRegression | RandomForest | optional GradientBoosting)
```

Because every step sits inside the `Pipeline`, during cross-validation the scaler, encoder and TF-IDF vocabulary are refitted on each **training fold only**. Nothing from the validation fold or the test set leaks into preprocessing.

## Feature Engineering

The custom transformers in `src/features.py` extract **24 handcrafted features** from each URL:

| Group | Features |
|---|---|
| Length | URL length, host length, path length, query length |
| Character counts | dots, hyphens, underscores, digits, letters, `@`, `?`, `=`, `%`, `&`, slashes |
| Structure | digit-to-letter ratio, path depth, number of subdomains |
| Security signals | IP address instead of a domain, uses HTTPS, explicit port, suspicious keyword count, URL shortener |
| Randomness | Shannon entropy of the URL |

Suspicious keywords: `login`, `verify`, `secure`, `account`, `update`, `bank`, `signin`, `confirm`, `password`, `paypal`, `free`, `bonus`, `webscr`, `support`.

In addition, the model receives the **TLD** (`.com`, `.xyz`, `.ru`, ...) one-hot encoded, and **character 3 to 5-grams** of the URL text, which let it learn suspicious character patterns such as `.php`, `.exe` or `/wp` on its own.

## Training and Evaluation

1. **Load and clean:** drop missing values and duplicate URLs, create the binary label, take a 20,000-row random subsample
2. **Split first:** `train_test_split(test_size=0.2, stratify=y, random_state=42)`, the test set stays locked
3. **Cross-validated search:** `RandomizedSearchCV(scoring="f1")` on the training set only, with stratified K-fold
4. **Model selection:** best model chosen by cross-validation score
5. **Final evaluation:** the held-out test set is used **once**, after selection
6. **Persist:** save the best Pipeline to `models/model.joblib`, plus metrics and plots to `reports/`

**Search spaces**

| Model | Parameters searched |
|---|---|
| Logistic Regression | `C` in 0.1, 0.5, 1, 3, 10, 30 (`class_weight="balanced"`) |
| Random Forest | `n_estimators` 100 to 300, `max_depth` None / 20 / 40, `min_samples_split` 2 / 5 / 10 |
| Gradient Boosting (optional) | `n_estimators`, `learning_rate`, `max_depth` |

Hyperparameter names use the Pipeline step prefix (`clf__C`), so the search tunes the classifier inside the full Pipeline.

**Why F1 as the scoring metric?** In security, a missed malicious link is costlier than a false alarm, and real-world traffic is mostly benign, which makes plain accuracy misleading. F1 balances precision and recall. Use `--scoring recall` to push recall even higher.

## Results

Evaluated once on the **held-out test set of 4,000 URLs**.

| Model | Best parameters | CV F1 (3-fold) | Test Precision | Test Recall | Test F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| Logistic Regression | `C = 30` | 0.9950 | 0.9985 | 0.9940 | **0.9962** | **0.9992** |

| | Value |
|---|---|
| Test accuracy | 0.9963 |
| Baseline (always predict majority class) | accuracy 0.50, F1 0.00 |
| CV minus test gap | -0.0013 (no sign of overfitting) |
| Total cross-validation fits | 12 (4 candidates x 3 folds), plus one final refit |

**Confusion matrix (test set)**

| | Predicted benign | Predicted malicious |
|---|---|---|
| **Actually benign** | 1,997 | 3 (false alarms) |
| **Actually malicious** | 12 (missed) | 1,988 |

<p align="center">
  <img src="reports/confusion_matrix.png" alt="Confusion matrix" width="32%">
  <img src="reports/roc_curve.png" alt="ROC curve" width="32%">
  <img src="reports/feature_importance.png" alt="Feature importance" width="32%">
</p>

- **Confusion matrix:** the model caught 1,988 of 2,000 malicious URLs and raised only 3 false alarms
- **ROC curve:** the curve hugs the top-left corner, ROC-AUC is 0.9992 (1.0 is perfect, 0.5 is guessing)
- **Feature importance:** the 20 features with the largest absolute weights; strong attack signals include `.php`, `.exe`, `/wp` and the `.ru` TLD

> If you retrain with other settings (for example adding Random Forest), replace these numbers with the new values from `reports/metrics.json`.

## Dashboard

A Streamlit dashboard (`app.py`) with three tabs:

- **URL Scanner:** paste one URL per line, scan many links at once, see a colour-coded verdict and probability bar per URL, summary counters, and **download the results as CSV**. The decision threshold slider updates verdicts live
- **Model Performance:** headline metrics, cross-validation vs test comparison, data split, baseline, the three evaluation plots with plain-language explanations, and the model-comparison table
- **How It Works:** the pipeline explained step by step and a checklist of the project requirements

The dashboard reads `reports/metrics.json`, `reports/model_comparison.csv` and the PNG plots, so it always shows the numbers of your latest training run.

<!-- Add a screenshot of the dashboard here: ![Dashboard](docs/dashboard.png) -->

## Getting Started

**Requirements:** Python 3.13 (the version the project was developed with) and Git.

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>

# 2. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # Linux / macOS

# 3. Install dependencies
pip install -r requirements.txt
```

Place `dataset.csv` inside the `data/` folder.

## Usage

**Quick smoke test on the tiny synthetic dataset**
```bash
python -m src.make_demo_data
python -m src.train --data data/demo_urls.csv --sample 0 --cv 3 --n-iter 3
```

**Train on the real dataset** (delete `models/model.joblib` first if you retrain)
```bash
python -m src.train --data data/dataset.csv --sample 20000 --cv 3 --n-iter 4 --models logreg
# compare two models:
python -m src.train --data data/dataset.csv --sample 20000 --cv 3 --n-iter 4 --models logreg rf
```

Training ends with a printed **summary** (target, class balance, baseline, folds, total fits, best parameters, CV vs test score and gap) and writes everything to `models/` and `reports/`.

| Option | Meaning | Default |
|---|---|---|
| `--data` | path to the CSV | `data/malicious_phish.csv` |
| `--sample` | rows to subsample (`0` = all) | 50000 |
| `--models` | `logreg`, `rf`, `gb` | `logreg rf` |
| `--cv` | number of folds | 5 |
| `--n-iter` | candidates sampled per model | 8 |
| `--scoring` | metric used by the search | `f1` |

**Predict a single URL with the saved model**
```bash
python -m src.predict "http://paypa1-secure-login.xyz/verify"
```
```python
from src.predict import predict_url
predict_url("https://www.wikipedia.org")
# {'url': 'https://www.wikipedia.org', 'malicious_probability': 0.0, 'verdict': 'BENIGN'}
```

**Launch the dashboard**
```bash
streamlit run app.py
```

## Project Structure

```
.
├── app.py                  # Streamlit dashboard
├── requirements.txt        # pinned dependencies
├── README.md
├── data/
│   └── demo_urls.csv       # tiny synthetic file for smoke tests (real dataset is git-ignored)
├── models/
│   └── model.joblib        # saved scikit-learn Pipeline
├── reports/                # metrics.json, model_comparison.csv, cv_results_*.csv, plots
└── src/
    ├── features.py         # custom transformers: handcrafted features and TLD
    ├── data.py             # load, clean, build the binary label
    ├── pipeline.py         # ColumnTransformer, models and search spaces
    ├── train.py            # split, search, evaluate, save
    ├── predict.py          # predict_url() using the saved model
    └── make_demo_data.py   # synthetic data generator (testing only)
```

## Course Requirements Checklist

| Requirement | How this project meets it |
|---|---|
| Problem and data split | Binary target, balanced classes, stratified 80/20 split with `random_state=42` made before any fitting, majority-class baseline reported |
| Preprocessing in the Pipeline | `ColumnTransformer` (scaler, one-hot encoder, TF-IDF) is the first step of the Pipeline, so it is refitted per training fold |
| Cross-validated search | `RandomizedSearchCV` with stratified K-fold, F1 scoring, `clf__` parameter names, best parameters and CV score reported |
| Held-out test evaluation | Test set used once; precision, recall, F1, ROC-AUC, confusion matrix; CV vs test gap discussed |
| Saved model | Pipeline saved with `joblib`, reloaded in `predict_url()` and the dashboard; seeds fixed; `requirements.txt` provided |

## Limitations

- **URL-only view:** the model never sees the page content, so a malicious page behind a clean-looking URL can slip through
- **Adversarial adaptation:** attackers can change their URLs to avoid known patterns
- **Dataset bias:** in this dataset **100% of benign URLs start with `https://`** and 99.8% contain `www.`, while only 6.3% and 38.2% of malicious URLs do. The `is_https` feature and the `https://www.` character n-grams are therefore the strongest signals (see the feature-importance plot), and the very high scores partly reflect this shortcut. Legitimate links written in a different style, for example `http://example.com`, can be scored as malicious
- **Same-distribution test:** the test set comes from the same source as the training data, so real-world performance can be lower
- **Naive subdomain count:** it does not handle multi-part suffixes such as `co.uk`

## Future Work

- Normalise URLs (strip the scheme and a leading `www.`) so the model cannot rely on the https/www shortcut, and compare scores honestly
- Evaluate on a second, independent dataset to measure generalisation
- Extend to multi-class detection (benign / phishing / malware / defacement)
- Add page-content and WHOIS/domain-age features
- Try gradient-boosted models and calibrated probabilities
- Add unit tests for the feature extractor

## Deployment

The dashboard can be hosted for free on **Streamlit Community Cloud**: push the repository to GitHub, sign in at `share.streamlit.io`, create an app from the repository, choose `app.py` as the main file and select the same Python version used locally. Make sure `models/model.joblib`, `reports/` and a pinned `requirements.txt` are committed.

---

<div align="center">

Educational project. Predictions are statistical estimates, not a security guarantee.

</div>~