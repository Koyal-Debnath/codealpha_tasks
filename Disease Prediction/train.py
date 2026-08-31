"""
Disease Prediction - Multi-Dataset Training Script
Trains SVM, Logistic Regression, Random Forest, XGBoost for:
  1. Breast Cancer (UCI Wisconsin)
  2. Heart Disease (UCI Cleveland)
  3. Diabetes (Pima Indians / UCI)
"""

import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report, confusion_matrix
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, 'dataset')
MODELS_DIR = os.path.join(BASE_DIR, 'models')

# ─────────────────────────────────────────────────────────────────────────────
# Dataset Configurations
# ─────────────────────────────────────────────────────────────────────────────

DATASETS = {
    "breast_cancer": {
        "file": "data.csv",
        "drop_cols": ["id"],
        "target": "diagnosis",
        "label_map": None,          # Will use LabelEncoder (B=0, M=1)
        "class_names": ["Benign", "Malignant"],
        "description": "UCI Wisconsin Breast Cancer Dataset"
    },
    "heart": {
        "file": "heart.csv",
        "drop_cols": [],
        "target": "target",
        "label_map": {0: 0, 1: 1},  # Already binary (0=No Disease, 1=Disease)
        "class_names": ["No Disease", "Heart Disease"],
        "description": "UCI Cleveland Heart Disease Dataset"
    },
    "diabetes": {
        "file": "diabetes.csv",
        "drop_cols": [],
        "target": "Outcome",        # Pima Indians: 0=No Diabetes, 1=Diabetic
        "label_map": {0: 0, 1: 1},
        "class_names": ["No Diabetes", "Diabetic"],
        "description": "Pima Indians Diabetes Dataset (UCI)"
    }
}


def load_dataset(config):
    """Load and preprocess a dataset from its config entry."""
    path = os.path.join(DATASET_DIR, config["file"])
    df = pd.read_csv(path)

    # Drop unnamed columns (e.g., 'Unnamed: 32' in breast cancer)
    unnamed_cols = [c for c in df.columns if c.startswith("Unnamed")]
    if unnamed_cols:
        df = df.drop(columns=unnamed_cols)

    # Drop specified columns
    for col in config["drop_cols"]:
        if col in df.columns:
            df = df.drop(columns=[col])

    target_col = config["target"]
    X = df.drop(columns=[target_col])
    y_raw = df[target_col]

    # Encode target
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_raw)

    return X, y, label_encoder, df


def train_and_evaluate(X_train, X_test, y_train, y_test,
                       X_train_scaled, X_test_scaled,
                       class_names, dataset_name):
    """Train all 4 classifiers and print evaluation results."""

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "SVM":                 SVC(probability=True, random_state=42),
        "Random Forest":       RandomForestClassifier(n_estimators=200, random_state=42),
        "XGBoost":             XGBClassifier(n_estimators=200, max_depth=4,
                                             learning_rate=0.05, random_state=42,
                                             eval_metric='logloss', verbosity=0)
    }

    # SVM and LR use scaled data; RF and XGBoost use raw
    train_data = {
        "Logistic Regression": (X_train_scaled, X_test_scaled),
        "SVM":                 (X_train_scaled, X_test_scaled),
        "Random Forest":       (X_train, X_test),
        "XGBoost":             (X_train, X_test)
    }

    results = {}
    fitted_models = {}

    print(f"\n{'='*65}")
    print(f"  {dataset_name.upper()} — MODEL EVALUATION")
    print(f"{'='*65}")

    for name, model in models.items():
        tr_X, te_X = train_data[name]
        model.fit(tr_X, y_train)
        fitted_models[name] = model

        y_pred = model.predict(te_X)
        y_prob = model.predict_proba(te_X)[:, 1]

        acc  = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec  = recall_score(y_test, y_pred, zero_division=0)
        f1   = f1_score(y_test, y_pred, zero_division=0)
        auc  = roc_auc_score(y_test, y_prob)

        results[name] = {"accuracy": acc, "precision": prec,
                         "recall": rec, "f1": f1, "auc": auc}

        print(f"\n  [{name}]")
        print(f"    Accuracy  : {acc:.4f}")
        print(f"    Precision : {prec:.4f}")
        print(f"    Recall    : {rec:.4f}")
        print(f"    F1-Score  : {f1:.4f}")
        print(f"    ROC-AUC   : {auc:.4f}")

    # Best model = SVM (primary)
    best_name = max(results, key=lambda k: results[k]["accuracy"])
    print(f"\n  Best model: {best_name} ({results[best_name]['accuracy']:.4f} accuracy)")

    return fitted_models, results


def save_models(fitted_models, scaler, label_encoder, dataset_key):
    """Save all model artefacts to models/<dataset_key>/"""
    out_dir = os.path.join(MODELS_DIR, dataset_key)
    os.makedirs(out_dir, exist_ok=True)

    name_map = {
        "SVM":                 "svm.pkl",
        "Logistic Regression": "lr.pkl",
        "Random Forest":       "rf.pkl",
        "XGBoost":             "xgb.pkl"
    }
    for name, model in fitted_models.items():
        joblib.dump(model, os.path.join(out_dir, name_map[name]))

    joblib.dump(scaler,        os.path.join(out_dir, "scaler.pkl"))
    joblib.dump(label_encoder, os.path.join(out_dir, "label_encoder.pkl"))

    print(f"\n  Models saved to: models/{dataset_key}/")


# ─────────────────────────────────────────────────────────────────────────────
# Main Training Loop
# ─────────────────────────────────────────────────────────────────────────────

all_results = {}

for key, config in DATASETS.items():
    filepath = os.path.join(DATASET_DIR, config["file"])
    if not os.path.exists(filepath):
        print(f"\n[SKIP] {config['description']} — file not found: {filepath}")
        continue

    print(f"\n{'#'*65}")
    print(f"  Processing: {config['description']}")
    print(f"{'#'*65}")

    X, y, label_encoder, df = load_dataset(config)
    print(f"  Dataset shape : {X.shape}")
    print(f"  Target classes: {dict(enumerate(label_encoder.classes_))}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    fitted_models, results = train_and_evaluate(
        X_train, X_test, y_train, y_test,
        X_train_scaled, X_test_scaled,
        config["class_names"], key
    )

    save_models(fitted_models, scaler, label_encoder, key)
    all_results[key] = results


# ─────────────────────────────────────────────────────────────────────────────
# Summary Table
# ─────────────────────────────────────────────────────────────────────────────

print(f"\n\n{'='*65}")
print("  TRAINING COMPLETE — SUMMARY")
print(f"{'='*65}")
for dataset_key, dataset_results in all_results.items():
    print(f"\n  {dataset_key.replace('_', ' ').title()}")
    for model_name, metrics in dataset_results.items():
        print(f"    {model_name:<25} Acc={metrics['accuracy']:.4f}  AUC={metrics['auc']:.4f}")

print(f"\n  All model files saved under: models/")
print(f"{'='*65}\n")