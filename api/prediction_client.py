# api/prediction_client.py
import requests
import json

URL = "http://127.0.0.1:5000/predict"

sample = {
    "type": "TRANSFER",
    "transaction_amount": 120.1,
    "oldbalanceOrg": 500.0,
    "newbalanceOrig": 379.9,
    "oldbalanceDest": 2000.0,
    "newbalanceDest": 2120.1,
    "time_delta_seconds": 200,
    "num_prev_txns": 2,
    "cust_tenure_days": 400,
    "merchant_risk_score": 0.5,
    "device_score": -1.2
}

resp = requests.post(URL, json=sample)
print("status:", resp.status_code)
print(resp.json())
