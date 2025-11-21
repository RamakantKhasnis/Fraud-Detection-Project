import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

# Dummy shape: Assume your dataset uses 10 numerical features.
# Change to your real feature count if needed.
FEATURE_COUNT = 10

# Create dummy training data
X_dummy = np.random.rand(100, FEATURE_COUNT)
y_dummy = np.random.randint(0, 2, 100)

# Fit scaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_dummy)

# Fit model
model = RandomForestClassifier()
model.fit(X_scaled, y_dummy)

# Bundle
model_bundle = {
    "scaler": scaler,
    "model": model,
    "feature_names": [f"f{i}" for i in range(FEATURE_COUNT)]
}

# Save
joblib.dump(model_bundle, "models/model.joblib")

print("Dummy model saved to models/model.joblib")
