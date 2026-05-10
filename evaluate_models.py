import pandas as pd
import numpy as np
import joblib
import tensorflow as tf

from sklearn.metrics import accuracy_score, f1_score, mean_squared_error

# ---------------- LOAD DATA ----------------
df = pd.read_csv("data/final_dataset.csv")

df = df[["Close", "Volume", "SentimentScore", "Target"]].copy()

for col in ["Close", "Volume", "SentimentScore", "Target"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna()

X = df[["Close", "Volume", "SentimentScore"]].values.astype(np.float32)
y = df["Target"].values.astype(np.float32)

# ---------------- LOAD SCALER ----------------
scaler = joblib.load("models/scaler.pkl")
X = scaler.transform(X)

# ---------------- RESHAPE ----------------
X = X.reshape((X.shape[0], 1, X.shape[1]))

# ---------------- MODELS ----------------
models = {
    "RNN": "models/rnn_model.keras",
    "LSTM": "models/lstm_model.keras",
    "GRU": "models/gru_model.keras"
}

# ---------------- EVALUATION ----------------
for name, path in models.items():

    model = tf.keras.models.load_model(path)

    pred = model.predict(X)
    pred = (pred > 0.5).astype(int)

    acc = accuracy_score(y, pred)
    f1 = f1_score(y, pred)
    rmse = np.sqrt(mean_squared_error(y, pred))

    print(f"\n{name}")
    print("Accuracy:", acc)
    print("F1 Score:", f1)
    print("RMSE:", rmse)