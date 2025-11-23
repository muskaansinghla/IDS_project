"""
Intrusion Detection System (IDS) using Logistic Regression
Logistic Regression implemented from scratch (no sklearn model).
Other utilities (train_test_split, metrics, OneHotEncoder) from sklearn.
"""

import numpy as np
import pandas as pd
import random

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import matplotlib.pyplot as plt


COUNTRIES = ["India", "USA", "Russia", "China", "Germany", "Unknown"]
REQUEST_TYPES = ["login", "file_access", "admin_panel", "download", "upload"]


def generate_synthetic_log_data(n_samples=400, random_seed=42):
    random.seed(random_seed)
    np.random.seed(random_seed)

    data = {
        "failed_logins": [],
        "session_duration": [],
        "data_transferred_mb": [],
        "same_ip_requests": [],
        "country": [],
        "request_type": [],
        "label": []
    }

    for _ in range(n_samples):
        failed_logins = np.random.randint(0, 4)
        session_duration = np.random.randint(60, 600)
        data_transferred = np.random.uniform(1, 50)
        same_ip_requests = np.random.randint(1, 20)
        country = random.choice(COUNTRIES)
        request_type = random.choice(REQUEST_TYPES)

        label = 0

        if failed_logins > 5:
            label = 1
        if same_ip_requests > 50:
            label = 1
        if session_duration < 30 and same_ip_requests > 30:
            label = 1
        if request_type == "admin_panel" and failed_logins >= 3:
            label = 1
        if country == "Unknown" and same_ip_requests > 25:
            label = 1

        if random.random() < 0.05:
            label = 1 - label

        if random.random() < 0.1:
            failed_logins = np.random.randint(5, 15)
            same_ip_requests = np.random.randint(30, 120)
            session_duration = np.random.randint(5, 90)
            if failed_logins > 6 or same_ip_requests > 50:
                label = 1

        data["failed_logins"].append(failed_logins)
        data["session_duration"].append(session_duration)
        data["data_transferred_mb"].append(round(data_transferred, 2))
        data["same_ip_requests"].append(same_ip_requests)
        data["country"].append(country)
        data["request_type"].append(request_type)
        data["label"].append(label)

    return pd.DataFrame(data)



def sigmoid(z):
    return 1 / (1 + np.exp(-z))


class LogisticRegressionScratch:
    """
    Simple binary logistic regression:
    - Gradient Descent
    - Supports fit, predict, predict_proba (like sklearn)
    """

    def __init__(self, learning_rate=0.01, n_iters=5000):
        self.learning_rate = learning_rate
        self.n_iters = n_iters
        self.w = None
        self.b = None

    def fit(self, X, y):
        """
        X: (m, n) numpy array
        y: (m,) numpy array with labels 0 or 1
        """
        X = np.array(X, dtype=float)
        y = np.array(y, dtype=float)

        m, n = X.shape
        self.w = np.zeros(n)
        self.b = 0.0

        for _ in range(self.n_iters):
            # Linear combination
            z = np.dot(X, self.w) + self.b
            # Predicted probabilities for class 1
            y_hat = sigmoid(z)

            # Gradients
            dw = (1 / m) * np.dot(X.T, (y_hat - y))
            db = (1 / m) * np.sum(y_hat - y)

            # Parameter update
            self.w -= self.learning_rate * dw
            self.b -= self.learning_rate * db

    def predict_proba(self, X):
        """
        Return probabilities for [class 0, class 1]
        Shape: (m, 2)
        """
        X = np.array(X, dtype=float)
        z = np.dot(X, self.w) + self.b
        p1 = sigmoid(z)
        p0 = 1 - p1
        # Stack as [P(0), P(1)]
        return np.vstack([p0, p1]).T

    def predict(self, X, threshold=0.5):
        """
        Return class labels (0 or 1)
        """
        probs = self.predict_proba(X)[:, 1]  # P(class=1)
        return (probs >= threshold).astype(int)



def predict_single_event(model, encoder, event_dict):
    df_event = pd.DataFrame([event_dict])

    X_num = df_event[["failed_logins", "session_duration", "data_transferred_mb", "same_ip_requests"]]
    X_cat = df_event[["country", "request_type"]]

    X_cat_enc = encoder.transform(X_cat)
    X_event = np.hstack([X_num.values, X_cat_enc])

    pred = model.predict(X_event)[0]
    proba = model.predict_proba(X_event)[0]

    label = "Intrusion" if pred == 1 else "Normal"

    print("\nNew log event:", df_event.iloc[0].to_dict())
    print("Prediction:", label)
    print("Probabilities [P(Normal), P(Intrusion)] =",
          np.round(proba, 3))

    return label, proba


if __name__ == "__main__":
    print("Generating synthetic IDS log dataset...")
    df = generate_synthetic_log_data(n_samples=400)

    print("\nFirst 5 rows of the dataset:")
    print(df.head())

    df.to_excel("ids_logs.xlsx", index=False)
    print("\nDataset saved as 'ids_logs.xlsx'")

    X_numeric = df[["failed_logins", "session_duration", "data_transferred_mb", "same_ip_requests"]]
    X_cat = df[["country", "request_type"]]
    y = df["label"]

    encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    X_cat_encoded = encoder.fit_transform(X_cat)

    X_all = np.hstack([X_numeric.values, X_cat_encoded])

    X_train, X_test, y_train, y_test = train_test_split(
        X_all, y, test_size=0.2, random_state=42, stratify=y
    )

    print("\nTraining samples:", X_train.shape[0])
    print("Testing samples :", X_test.shape[0])

    print("\nTraining LogisticRegressionScratch...")
    model = LogisticRegressionScratch(
        learning_rate=0.01,
        n_iters=5000
    )
    model.fit(X_train, y_train.values)
    print("Training complete.")

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print("\n=== Evaluation Results ===")
    print("Accuracy:", round(acc * 100, 2), "%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Normal", "Intrusion"]))

    cm = confusion_matrix(y_test, y_pred)
    print("Confusion Matrix:")
    print(cm)

    plt.figure(figsize=(4, 4))
    plt.imshow(cm, interpolation="nearest")
    plt.title("Confusion Matrix")
    plt.colorbar()
    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ["Normal", "Intrusion"])
    plt.yticks(tick_marks, ["Normal", "Intrusion"])

    for i in range(2):
        for j in range(2):
            plt.text(j, i, cm[i, j], ha="center", va="center")

    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.show()

    print("\n=== Example Predictions ===")

    event_normal = {
        "failed_logins": 1,
        "session_duration": 320,
        "data_transferred_mb": 25.0,
        "same_ip_requests": 5,
        "country": "India",
        "request_type": "login"
    }
    predict_single_event(model, encoder, event_normal)

    event_attack = {
        "failed_logins": 10,
        "session_duration": 20,
        "data_transferred_mb": 1.2,
        "same_ip_requests": 90,
        "country": "Unknown",
        "request_type": "admin_panel"
    }
    predict_single_event(model, encoder, event_attack)

    print("\n=== Interactive Test Mode ===")
    print("Enter details to classify a new log event.")
    print("Available countries:", COUNTRIES)
    print("Available request types:", REQUEST_TYPES)

    while True:
        choice = input("\nTest new log? (y/n): ").strip().lower()
        if choice != 'y':
            print("Exiting.")
            break

        try:
            failed_logins = int(input("failed_logins: "))
            session_duration = int(input("session_duration: "))
            data_transferred_mb = float(input("data_transferred_mb: "))
            same_ip_requests = int(input("same_ip_requests: "))
            country = input("country: ").strip()
            request_type = input("request_type: ").strip()

            user_event = {
                "failed_logins": failed_logins,
                "session_duration": session_duration,
                "data_transferred_mb": data_transferred_mb,
                "same_ip_requests": same_ip_requests,
                "country": country,
                "request_type": request_type
            }

            predict_single_event(model, encoder, user_event)

        except Exception as e:
            print("Error:", e)
