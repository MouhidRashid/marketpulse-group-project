import pandas as pd
import numpy as np
import joblib
import mlflow
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import f1_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, GRU, SimpleRNN, Input

os.makedirs("models", exist_ok=True)
df = pd.read_csv("data/final_dataset.csv")

# Clean & Prep
df = df[["Close", "Volume", "SentimentScore", "Target"]].copy()
for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")
df = df.dropna()

X = df[["Close", "Volume", "SentimentScore"]].values
y = df["Target"].values

# Scale
scaler = MinMaxScaler()
X = scaler.fit_transform(X)
joblib.dump(scaler, "models/scaler.pkl")

# Split & Reshape
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train = X_train.reshape((X_train.shape[0], 1, X_train.shape[1]))
X_test = X_test.reshape((X_test.shape[0], 1, X_test.shape[1]))
input_shape = (1, X_train.shape[2])

# --- RNN ---
mlflow.start_run(run_name="RNN_Model")
rnn = Sequential([Input(shape=input_shape), SimpleRNN(64), Dense(1, activation="sigmoid")])
rnn.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
rnn.fit(X_train, y_train, epochs=5, validation_data=(X_test, y_test), verbose=0)

loss, acc = rnn.evaluate(X_test, y_test, verbose=0)
y_pred_prob = rnn.predict(X_test, verbose=0)
y_pred = (y_pred_prob > 0.5).astype(int)
f1 = f1_score(y_test, y_pred)

mlflow.log_metric("accuracy", acc)
mlflow.log_metric("f1_score", f1)
rnn.save("models/rnn_model.keras")
mlflow.end_run()

# --- LSTM ---
mlflow.start_run(run_name="LSTM_Model")
lstm = Sequential([Input(shape=input_shape), LSTM(64), Dense(1, activation="sigmoid")])
lstm.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
lstm.fit(X_train, y_train, epochs=5, validation_data=(X_test, y_test), verbose=0)

loss, acc = lstm.evaluate(X_test, y_test, verbose=0)
y_pred_prob = lstm.predict(X_test, verbose=0)
y_pred = (y_pred_prob > 0.5).astype(int)
f1 = f1_score(y_test, y_pred)

mlflow.log_metric("accuracy", acc)
mlflow.log_metric("f1_score", f1)
lstm.save("models/lstm_model.keras")
mlflow.end_run()

# --- GRU ---
mlflow.start_run(run_name="GRU_Model")
gru = Sequential([Input(shape=input_shape), GRU(64), Dense(1, activation="sigmoid")])
gru.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
gru.fit(X_train, y_train, epochs=5, validation_data=(X_test, y_test), verbose=0)

loss, acc = gru.evaluate(X_test, y_test, verbose=0)
y_pred_prob = gru.predict(X_test, verbose=0)
y_pred = (y_pred_prob > 0.5).astype(int)
f1 = f1_score(y_test, y_pred)

mlflow.log_metric("accuracy", acc)
mlflow.log_metric("f1_score", f1)
gru.save("models/gru_model.keras")
mlflow.end_run()

print("✅ Training complete. Models and Scaler saved.")