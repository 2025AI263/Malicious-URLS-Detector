"""
train.py
--------
Pura training flow:
  1. data load + clean
  2. stratified train/test split (test set ko end tak touch nahi karte)
  3. har model par RandomizedSearchCV (cv=5)
  4. best model CV score se choose
  5. test set par SIRF EK BAAR evaluation
  6. model + metrics + plots save

Run examples:
  python -m src.train --data data/malicious_phish.csv --sample 50000
  python -m src.train --data data/demo_urls.csv --cv 3 --n-iter 3 --models logreg rf
"""
import argparse
import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             classification_report, confusion_matrix, f1_score,
                             get_scorer, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split

from .data import load_data
from .pipeline import get_model_configs


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/malicious_phish.csv")
    ap.add_argument("--sample", type=int, default=50000, help="rows to subsample (0 = all)")
    ap.add_argument("--models", nargs="+", default=["logreg", "rf"], choices=["logreg", "rf", "gb"])
    ap.add_argument("--cv", type=int, default=5)
    ap.add_argument("--n-iter", type=int, default=8)
    ap.add_argument("--scoring", default="f1", help="f1 / recall / roc_auc ...")
    ap.add_argument("--tfidf-features", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--reports-dir", default="reports")
    return ap.parse_args()


def get_scores(model, X):
    """ROC-AUC ke liye probability (ya decision_function) chahiye."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def feature_importance_plot(best, path, top=20):
    pre, clf = best.named_steps["pre"], best.named_steps["clf"]
    names = pre.get_feature_names_out()
    if hasattr(clf, "feature_importances_"):
        imp = clf.feature_importances_
    elif hasattr(clf, "coef_"):
        imp = np.abs(clf.coef_[0])
    else:
        return
    idx = np.argsort(imp)[-top:]
    plt.figure(figsize=(8, 6))
    plt.barh([names[i] for i in idx], imp[idx])
    plt.title(f"Top {top} features ({type(clf).__name__})")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main():
    a = parse_args()
    models_dir, reports_dir = Path(a.models_dir), Path(a.reports_dir)
    models_dir.mkdir(exist_ok=True)
    reports_dir.mkdir(exist_ok=True)

    # 1. Data
    df = load_data(a.data, sample=a.sample or None, seed=a.seed)
    print(f"Rows: {len(df)} | malicious ratio: {df['label'].mean():.2%}")
    print(df["type"].value_counts().to_string(), "\n")

    X, y = df[["url"]], df["label"].values

    # 2. Split FIRST: test set locked
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=a.seed)

    # 3. Search har model par
    cv = StratifiedKFold(n_splits=a.cv, shuffle=True, random_state=a.seed)
    configs = get_model_configs(a.seed, a.tfidf_features)
    results, searches = [], {}
    for name in a.models:
        pipe, space = configs[name]
        n_iter = min(a.n_iter, _space_size(space))
        print(f"=== {name}: RandomizedSearchCV (n_iter={n_iter}, cv={a.cv}) ===")
        t0 = time.time()
        s = RandomizedSearchCV(
    pipe,
    space,
    n_iter=n_iter,
    cv=cv,
    scoring=a.scoring,
    n_jobs=1,
    pre_dispatch=1,
    random_state=a.seed,
    verbose=1
)
        
        s.fit(X_train, y_train)
        searches[name] = s
        n_cand = len(s.cv_results_["params"])
        results.append({"model": name, "cv_" + a.scoring: s.best_score_,
                        "best_params": s.best_params_, "n_candidates": n_cand,
                        "total_fits": n_cand * a.cv, "fit_seconds": round(time.time() - t0, 1)})
        pd.DataFrame(s.cv_results_).to_csv(reports_dir / f"cv_results_{name}.csv", index=False)
        print(f"best CV {a.scoring}: {s.best_score_:.4f} | {s.best_params_}\n")

    # 4. Best model CV score se
    comp = pd.DataFrame(results).sort_values("cv_" + a.scoring, ascending=False)
    print(comp.to_string(index=False), "\n")
    comp.to_csv(reports_dir / "model_comparison.csv", index=False)
    best_name = comp.iloc[0]["model"]
    best = searches[best_name].best_estimator_

    # 5. Test evaluation (ek hi baar) + baseline
    pred = best.predict(X_test)
    score = get_scores(best, X_test)
    baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    cv_score = float(searches[best_name].best_score_)
    test_same_metric = float(get_scorer(a.scoring)(best, X_test, y_test))
    total_fits = int(comp["total_fits"].sum())
    metrics = {
        "best_model": best_name,
        "best_params": searches[best_name].best_params_,
        "cv_score": float(searches[best_name].best_score_),
        "cv_metric": a.scoring,
        "test_accuracy": accuracy_score(y_test, pred),
        "test_precision": precision_score(y_test, pred),
        "test_recall": recall_score(y_test, pred),
        "test_f1": f1_score(y_test, pred),
        "test_roc_auc": roc_auc_score(y_test, score),
        "baseline_accuracy": accuracy_score(y_test, baseline.predict(X_test)),
        "baseline_f1": f1_score(y_test, baseline.predict(X_test), zero_division=0),
        "test_" + a.scoring + "_same_as_cv": test_same_metric,
        "cv_minus_test_gap": cv_score - test_same_metric,
        "total_fits_all_models": total_fits,
        "class_balance_malicious_ratio": float(df["label"].mean()),
        "n_train": int(len(X_train)), "n_test": int(len(X_test)),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
    }
    print(classification_report(y_test, pred, target_names=["benign", "malicious"]))
    print(json.dumps(metrics, indent=2, default=float))

    print("\n===== VIVA SUMMARY (yaad kar lo) =====")
    print(f"Target: label (1=malicious, 0=benign) -> binary classification")
    print(f"Class balance: {metrics['class_balance_malicious_ratio']:.1%} malicious")
    print(f"Baseline (always 'majority class'): accuracy={metrics['baseline_accuracy']:.4f}, F1={metrics['baseline_f1']:.4f}")
    print(f"Search: cv={a.cv} folds, scoring='{a.scoring}', total fits across models={total_fits} (+{len(a.models)} final refits)")
    print(f"Best model: {best_name} | params: {metrics['best_params']}")
    print(f"CV {a.scoring}={cv_score:.4f} | TEST {a.scoring}={test_same_metric:.4f} | gap={cv_score - test_same_metric:+.4f}")
    print("Test set ko sirf is ek evaluation me use kiya gaya.")

    # 6. Save
    with open(reports_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=float)
    joblib.dump(best, models_dir / "model.joblib")

    ConfusionMatrixDisplay.from_predictions(
        y_test, pred, display_labels=["benign", "malicious"], cmap="Blues")
    plt.title(f"Confusion matrix ({best_name})")
    plt.savefig(reports_dir / "confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()

    RocCurveDisplay.from_predictions(y_test, score)
    plt.title(f"ROC curve ({best_name})")
    plt.savefig(reports_dir / "roc_curve.png", dpi=150, bbox_inches="tight")
    plt.close()

    feature_importance_plot(best, reports_dir / "feature_importance.png")
    print(f"\nSaved model -> {models_dir/'model.joblib'} and reports -> {reports_dir}/")


def _space_size(space: dict) -> int:
    """Agar space me scipy distribution ho to bohot bada maan lo."""
    size = 1
    for v in space.values():
        size *= len(v) if isinstance(v, list) else 10_000
    return size


if __name__ == "__main__":
    main()