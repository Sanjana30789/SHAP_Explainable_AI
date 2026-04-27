"""
train.py — Run this ONCE to train the model and save model_bundle.pkl
Usage:  python train.py
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, roc_auc_score,
                              confusion_matrix, roc_curve,
                              classification_report)
import shap
import warnings
warnings.filterwarnings("ignore")

# ── Load data ──────────────────────────────────────────────
print("📂 Loading dataset...")
df = pd.read_csv("heart.csv")
X  = df.drop("target", axis=1)
y  = df["target"]

# ── Split & scale ──────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
scaler    = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# ── Train ──────────────────────────────────────────────────
print("🧠 Training Gradient Boosting Classifier...")
model = GradientBoostingClassifier(
    n_estimators=200,
    learning_rate=0.08,
    max_depth=4,
    random_state=42
)
model.fit(X_train_s, y_train)

# ── Metrics ────────────────────────────────────────────────
preds = model.predict(X_test_s)
proba = model.predict_proba(X_test_s)[:, 1]
acc   = accuracy_score(y_test, preds)
auc   = roc_auc_score(y_test, proba)
cv    = cross_val_score(model, scaler.transform(X), y, cv=5).mean()
fpr, tpr, _ = roc_curve(y_test, proba)
cm    = confusion_matrix(y_test, preds)

print(f"   Accuracy : {acc*100:.2f}%")
print(f"   AUC-ROC  : {auc*100:.2f}%")
print(f"   5-Fold CV: {cv*100:.2f}%")
print(classification_report(y_test, preds, target_names=["No Disease","Disease"]))

# ── SHAP ───────────────────────────────────────────────────
print("🔍 Computing SHAP values...")
explainer = shap.TreeExplainer(model)
shap_vals = explainer.shap_values(X_test_s)

# ── Save bundle ────────────────────────────────────────────
bundle = {
    "model"        : model,
    "scaler"       : scaler,
    "explainer"    : explainer,
    "shap_vals"    : shap_vals,
    "X_train"      : X_train,
    "X_test"       : X_test,
    "y_train"      : y_train,
    "y_test"       : y_test,
    "preds"        : preds,
    "proba"        : proba,
    "acc"          : acc,
    "auc"          : auc,
    "cv"           : cv,
    "fpr"          : fpr,
    "tpr"          : tpr,
    "cm"           : cm,
    "feature_names": list(X.columns),
    "df"           : df,
}
joblib.dump(bundle, "model_bundle.pkl")
print("✅ Saved → model_bundle.pkl  (load this in app.py)")