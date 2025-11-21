import os
import joblib
from flask import Flask, request, jsonify
from flask_cors import CORS

# Initialize App
app = Flask(__name__)
CORS(app)

# Absolute path to the model
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "../models/model.joblib")

# Load model bundle
try:
    model_bundle = joblib.load(MODEL_PATH)
    model = model_bundle["model"]
    scaler = model_bundle["scaler"]
    feature_names = model_bundle["feature_names"]
    print("Model loaded successfully.")
except Exception as e:
    print("Error loading model:", e)
    model = None
    scaler = None
    feature_names = []

@app.route("/")
def home():
    return jsonify({"message": "Fraud Detection API is running"})


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.json

        # Extract features from JSON
        values = [data.get(f, 0) for f in feature_names]

        # Reshape input
        final_features = [values]

        # Scale
        scaled_features = scaler.transform(final_features)

        # Predict
        output = model.predict(scaled_features)[0]

        return jsonify({"prediction": int(output)})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    # Run on PORT 5001 (fix for port already in use)
    app.run(host="0.0.0.0", port=5001)
