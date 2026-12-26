import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import metrics
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from model_numpy import FEATURES, NeuralNetwork

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "weather.db"
MODEL_PATH = ROOT / "model_weather.json"
THRESHOLD = 0.4
POSITIVE_WEIGHT = 4


def load_data():
    connection = sqlite3.connect(DB_PATH)
    try:
        return pd.read_sql(f"SELECT time, {', '.join(FEATURES)}, precipitation FROM weather ORDER BY time", connection)
    finally:
        connection.close()


def report(name, y_true, proba):
    pred = (proba >= THRESHOLD).astype(int)
    tn, fp, fn, tp = metrics.confusion_matrix(y_true, pred).ravel()
    return {
        "model": name,
        "precision": metrics.precision_score(y_true, pred),
        "recall": metrics.recall_score(y_true, pred),
        "f1": metrics.f1_score(y_true, pred),
        "pr_auc": metrics.average_precision_score(y_true, proba),
        "roc_auc": metrics.roc_auc_score(y_true, proba),
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
    }


def fit_baselines(X_train, y_train, X_test):
    scaler = StandardScaler().fit(X_train)
    Xtr, Xte = scaler.transform(X_train), scaler.transform(X_test)
    weights = np.where(y_train == 1, POSITIVE_WEIGHT, 1)

    logistic = LogisticRegression(max_iter=1000, class_weight={0: 1, 1: POSITIVE_WEIGHT}).fit(Xtr, y_train)
    boosting = HistGradientBoostingClassifier(random_state=42).fit(Xtr, y_train, sample_weight=weights)

    return {
        "Logistic regression": logistic.predict_proba(Xte)[:, 1],
        "Gradient boosting": boosting.predict_proba(Xte)[:, 1],
    }


def show(title, rows):
    table = pd.DataFrame(rows).set_index("model")
    print(f"\n{title}")
    print(table.round(3).to_string())


def main():
    df = load_data()
    X = df[FEATURES].to_numpy()
    y = df["precipitation"].to_numpy()
    print(f"Positive rate: {y.mean():.3f} | rows: {len(df)} | threshold: {THRESHOLD} | positive weight: {POSITIVE_WEIGHT}")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y.reshape(-1, 1))
    probas = fit_baselines(X_train, y_train, X_test)
    network = NeuralNetwork.load(MODEL_PATH)
    _, nn_proba = network.forward(network.scaler.transform(X_test))
    rows = [report("Your neural network", y_test, nn_proba.ravel())]
    rows += [report(name, y_test, p) for name, p in probas.items()]
    show("Random split (same as model_numpy.py)", rows)

    cut = int(len(df) * 0.8)
    probas_time = fit_baselines(X[:cut], y[:cut], X[cut:])
    rows = [report(name, y[cut:], p) for name, p in probas_time.items()]
    show(f"Chronological split (train until {df['time'].iloc[cut - 1]}) - baselines only", rows)


if __name__ == "__main__":
    main()
