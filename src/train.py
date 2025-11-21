# src/train.py
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
from preprocess import build_preprocessor, load_data, split_X_y

MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

def train(data_path="data/transactions.csv", random_state=42):
    df = load_data(data_path)
    X, y = split_X_y(df)

    # identify features
    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=[np.number]).columns.tolist()

    preprocessor = build_preprocessor(numeric_features, categorical_features)

    # Preprocess features
    X_pre = preprocessor.fit_transform(X)

    # handle imbalance
    sm = SMOTE(random_state=random_state)
    X_res, y_res = sm.fit_resample(X_pre, y)

    X_train, X_test, y_train, y_test = train_test_split(X_res, y_res, test_size=0.2, random_state=random_state, stratify=y_res)

    # Train baseline logistic regression and a RandomForest
    lr = LogisticRegression(max_iter=500, n_jobs=-1)
    rf = RandomForestClassifier(n_estimators=200, random_state=random_state, n_jobs=-1)

    print("Training Logistic Regression...")
    lr.fit(X_train, y_train)
    print("Training Random Forest...")
    rf.fit(X_train, y_train)

    # Evaluate
    for name, model in [("LogisticRegression", lr), ("RandomForest", rf)]:
        preds = model.predict(X_test)
        probs = model.predict_proba(X_test)[:,1]
        print(f"\n=== {name} ===")
        print(classification_report(y_test, preds, digits=4))
        print("ROC AUC:", roc_auc_score(y_test, probs))
        print("Confusion matrix:\n", confusion_matrix(y_test, preds))

    # Save the RandomForest + preprocessor (recommended)
    joblib.dump({
        "preprocessor": preprocessor,
        "model": rf
    }, os.path.join(MODEL_DIR, "model.joblib"))
    print(f"Saved model to {os.path.join(MODEL_DIR, 'model.joblib')}")

if __name__ == "__main__":
    train()
