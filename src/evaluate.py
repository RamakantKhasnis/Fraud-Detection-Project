# src/evaluate.py
import joblib
import pandas as pd
from preprocess import load_data, split_X_y

def evaluate(model_path="models/model.joblib", data_path="data/transactions.csv"):
    obj = joblib.load(model_path)
    preprocessor = obj["preprocessor"]
    model = obj["model"]

    df = load_data(data_path)
    X, y = split_X_y(df)
    X_p = preprocessor.transform(X)
    preds = model.predict(X_p)
    probs = model.predict_proba(X_p)[:,1]

    from sklearn.metrics import classification_report, roc_auc_score
    print(classification_report(y, preds, digits=4))
    print("ROC AUC:", roc_auc_score(y, probs))

if __name__ == "__main__":
    evaluate()
