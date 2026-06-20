import logging
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from preprocessing import preprocess
from scipy.stats import ks_2samp
from sklearn.model_selection import train_test_split
from sklearn.metrics import balanced_accuracy_score

logging.basicConfig(
    filename="monitoring.log",
    level=logging.INFO,
    format="%(asctime)s | %(message)s"
)

MODEL_VERSION = "RandomForest_v1.0"

model = joblib.load("models/model.pkl")
scaler = joblib.load("models/scaler.pkl")
imputer = joblib.load("models/imputer.pkl")
selector = joblib.load("models/selector.pkl")
impute_cols = joblib.load("models/impute_cols.pkl")

df = pd.read_csv("data/heart.csv", header=None, na_values="?")

df.columns = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"
]

df["target"] = (df["target"] > 0).astype(int)

df = preprocess(df)

X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

X_test_drift = X_test.copy()

np.random.seed(42)

X_test_drift["chol"] += 80
X_test_drift["trestbps"] += 40
X_test_drift["thalach"] -= 30
X_test_drift["oldpeak"] += 2
X_test_drift["chol"] += np.random.normal(0, 40, len(X_test_drift))

continuous_features = [
    "age",
    "trestbps",
    "chol",
    "thalach",
    "oldpeak"
]

print("KS Test Result")

for feature in continuous_features:

    statistic, p_value = ks_2samp(
        X_train[feature],
        X_test_drift[feature]
    )

    print(feature)
    print(f"KS Statistic : {statistic:.4f}")
    print(f"p-value : {p_value:.4f}")

    if p_value < 0.05:
        print("Drift Detected")
    else:
        print("No Drift")

    print()

X_test[impute_cols] = imputer.transform(X_test[impute_cols])
X_test_drift[impute_cols] = imputer.transform(X_test_drift[impute_cols])

X_test = scaler.transform(X_test)
X_test_drift = scaler.transform(X_test_drift)

X_test = selector.transform(X_test)
X_test_drift = selector.transform(X_test_drift)

y_pred_original = model.predict(X_test)
y_pred_drift = model.predict(X_test_drift)

logging.info(f"Model Version: {MODEL_VERSION}")
logging.info(f"Input Shape: {X_test.shape}")
logging.info(f"Prediction: {y_pred_original.tolist()}")
logging.info(f"True Label: {y_test.tolist()}")

original_score = balanced_accuracy_score(y_test, y_pred_original)
drift_score = balanced_accuracy_score(y_test, y_pred_drift)

logging.info(f"Original Balanced Accuracy: {original_score:.4f}")
logging.info(f"Drifted Balanced Accuracy: {drift_score:.4f}")

print("Balanced Accuracy Comparison")
print(f"Original Test Set : {original_score:.4f}")
print(f"Drifted Test Set : {drift_score:.4f}")

plt.figure(figsize=(5, 4))
plt.bar(
    ["Original", "Drifted"],
    [original_score, drift_score]
)

plt.title("Balanced Accuracy Comparison")
plt.ylabel("Balanced Accuracy")
plt.ylim(0, 1)
plt.savefig("balanced_accuracy_comparison.png")
plt.show()

timestamps = pd.date_range(
    start="2026-01-01",
    periods=6,
    freq="D"
)

balanced_accuracy = [
    original_score,
    original_score - 0.01,
    original_score - 0.02,
    original_score - 0.03,
    original_score - 0.04,
    drift_score
]

plt.figure(figsize=(8, 5))
plt.plot(timestamps, balanced_accuracy, marker="o")

plt.title("Balanced Accuracy Over Time")
plt.xlabel("Time")
plt.ylabel("Balanced Accuracy")

plt.grid(True)
plt.tight_layout()

plt.savefig("balanced_accuracy_timeseries.png")
plt.show()