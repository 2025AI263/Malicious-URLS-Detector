"""
pipeline.py
-----------
Pura end-to-end scikit-learn Pipeline yahan banta hai.

    raw URL (string)
        |
        v
  ColumnTransformer
   |- hand : UrlFeatureExtractor -> SimpleImputer -> StandardScaler
   |- tld  : TldExtractor        -> OneHotEncoder(handle_unknown="ignore")
   |- txt  : TfidfVectorizer(char n-grams)
        |
        v
   Classifier (LogisticRegression / RandomForest / GradientBoosting)

Sab kuch ek Pipeline me hai, is liye cross-validation me har fold par
preprocessing sirf train fold par fit hoti hai -> data leakage nahi.
"""
from scipy.stats import randint
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .features import TldExtractor, UrlFeatureExtractor


def build_preprocessor(max_tfidf_features: int = 10000) -> ColumnTransformer:
    handcrafted = Pipeline([
        ("extract", UrlFeatureExtractor()),
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    tld = Pipeline([
        ("extract", TldExtractor()),
        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=20)),
    ])
    text = TfidfVectorizer(
        analyzer="char", ngram_range=(3, 5),
        max_features=max_tfidf_features, sublinear_tf=True, lowercase=True,
    )
    # ["url"] (list) = DataFrame column, "url" (string) = 1D Series (TF-IDF ko yahi chahiye)
    return ColumnTransformer([
        ("hand", handcrafted, ["url"]),
        ("tld", tld, ["url"]),
        ("txt", text, "url"),
    ])


def get_model_configs(seed: int = 42, max_tfidf_features: int = 10000) -> dict:
    """Har model ke liye (pipeline, hyperparameter search space)."""
    def make(clf):
        return Pipeline([("pre", build_preprocessor(max_tfidf_features)), ("clf", clf)])

    return {
        "logreg": (
            make(LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)),
            {"clf__C": [0.1, 0.5, 1, 3, 10, 30]},
        ),
        "rf": (
            make(RandomForestClassifier(class_weight="balanced", random_state=seed, n_jobs=1)),
            {
                "clf__n_estimators": randint(100, 301),
                "clf__max_depth": [None, 20, 40],
                "clf__min_samples_split": [2, 5, 10],
            },
        ),
        "gb": (
            make(GradientBoostingClassifier(random_state=seed)),
            {
                "clf__n_estimators": [100, 200],
                "clf__learning_rate": [0.05, 0.1, 0.2],
                "clf__max_depth": [3, 5],
            },
        ),
    }
