import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


def sigmoid(x):
    return 1/(1 + np.exp(-x))


df = pd.read_csv('data/toy.csv')

X = df[['x1', 'x2']].to_numpy()
y = df['y'].to_numpy()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

X_scaler = StandardScaler()

X_train = X_scaler.fit_transform(X_train)
X_test = X_scaler.transform(X_test)
y_train = y_train.reshape(-1, 1)

rng = np.random.default_rng(42) # seed

w = rng.random(len(X_train[1]))
w = w.reshape(2, 1)

b, lr = 0, 0.01
epochs = 1000

historial = []


for _ in range(epochs):
    z = X_train @ w + b
    y_pred = sigmoid(z) # the main difference with linear regression it´s that it´s uses the sigmoid function and applies sigmoid derivative to the training
    d_sigm = (np.exp(-z))/((1 + np.exp(-z))**2)
    dw = (2/len(X_train)) *  (X_train.T @ ((y_pred - y_train) * d_sigm))
    db = (2/len(X_train)) *  ((d_sigm.T @ (y_pred - y_train)))
    w = w - (lr * dw)
    b = b - (lr * db)
    historial.append(np.mean((y_pred - y_train)**2))
print(historial)
