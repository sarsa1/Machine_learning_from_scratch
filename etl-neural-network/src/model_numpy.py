import pandas as pd
import numpy as np
import json
import sqlite3
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn import metrics

FEATURES = [
    'temperature_2m',
    'relative_humidity_2m',
    'dew_point_2m',
    'surface_pressure',
    'pressure_msl',
    'cloud_cover',
    'cloud_cover_low',
    'wind_speed_10m',
    'wind_direction_10m',
]


def sigmoid(x):
    return 1/(1 + np.exp(-x))


class NeuralNetwork:
    def __init__(self, n_inputs=9, n_hidden=4, lr=0.5, epochs=1500, seed=42):
        rng = np.random.default_rng(seed)
        # Weights are small so the first y_pred is near 0.50 and training moves it from there.
        self.W1 = rng.normal(loc=0.0, scale=0.1, size=(n_inputs, n_hidden))
        self.B1 = np.zeros((1, n_hidden))
        self.W2 = rng.normal(loc=0.0, scale=0.1, size=(n_hidden, 1))
        self.B2 = np.zeros((1, 1))
        self.lr = lr
        self.epochs = epochs
        self.error = []
        self.scaler = StandardScaler()

    def forward(self, X):
        z1 = X @ self.W1 + self.B1
        a1 = sigmoid(z1)
        z2 = a1 @ self.W2 + self.B2
        a2 = sigmoid(z2)
        return a1, a2

    def backward(self, X, y, a1, a2):
        output_error = a2 - y
        output_error = np.where(y == 1, output_error * 4, output_error * 1)
        dweight2 = (1/len(X)) * (a1.T @ output_error)  # y_pred - y_fit sale de dL/dy_pred * dy_pred/dz -> dL/dz = y_pred - y_fit
        dbias2 = (1/len(X)) * np.sum(output_error, axis=0, keepdims=True)
        error_hidden = output_error @ self.W2.T * (a1 * (1 - a1))  # error de salida * pesos * derivada de la sigmoide
        dweight1 = (1/len(X)) * (X.T @ error_hidden)
        dbias1 = (1/len(X)) * np.sum(error_hidden, axis=0, keepdims=True)
        return dweight1, dbias1, dweight2, dbias2

    def fit(self, X, y):
        X = self.scaler.fit_transform(X)
        w = np.where(y==1, 4, 1)
        for _ in range(self.epochs):
            a1, a2 = self.forward(X)
            p = np.clip(a2, 1e-15, 1 - 1e-15)  # avoids log(0) later in the error
            dw1, db1, dw2, db2 = self.backward(X, y, a1, a2)
            self.W1 = self.W1 - self.lr * dw1
            self.W2 = self.W2 - self.lr * dw2
            self.B1 = self.B1 - self.lr * db1
            self.B2 = self.B2 - self.lr * db2
            bce = -(y * np.log(p) + (1 - y) * np.log(1 - p))
            self.error.append(np.mean(bce * w))  # BCE
        return self

    def predict(self, X):
        X = self.scaler.transform(X)
        _, prediction = self.forward(X)
        return (prediction >= 0.4).astype(int)

    def plot_loss(self, path='error.png'):
        plt.figure()
        plt.plot(self.error)
        plt.yscale('log')
        plt.xlabel('Epoch')
        plt.ylabel('Error')
        plt.savefig(path)
        plt.close()

    def plot_decision_boundary(self, X, y, path='decision_boundary.png', threshold=0.4):
        X = self.scaler.transform(X)
        center = X.mean(axis=0)
        _, S, Vt = np.linalg.svd(X - center, full_matrices=False)
        axes = Vt[:2]
        explained = (S[:2] ** 2) / np.sum(S ** 2)
        Z = (X - center) @ axes.T

        z1 = np.linspace(Z[:, 0].min() - 0.5, Z[:, 0].max() + 0.5, 200)
        z2 = np.linspace(Z[:, 1].min() - 0.5, Z[:, 1].max() + 0.5, 200)
        zz1, zz2 = np.meshgrid(z1, z2)
        grid_z = np.column_stack([zz1.ravel(), zz2.ravel()])
        grid = grid_z @ axes + center
        _, probs = self.forward(grid)
        probs = probs.reshape(zz1.shape)

        plt.figure()
        plt.contourf(zz1, zz2, probs, levels=[0, threshold, 1], colors=['tab:blue', 'tab:orange'], alpha=0.2)
        plt.contour(zz1, zz2, probs, levels=[threshold], colors='black')

        for label, color in ((0, 'tab:blue'), (1, 'tab:orange')):
            mask = y.ravel() == label
            plt.scatter(Z[mask, 0], Z[mask, 1], color=color, s=8, alpha=0.5, label=f'Class {label}')

        plt.xlabel(f'PC1 ({explained[0]:.0%} of variance)')
        plt.ylabel(f'PC2 ({explained[1]:.0%} of variance)')
        plt.title('Decision boundary (PCA plane)')
        plt.legend()
        plt.savefig(path)
        plt.close()

    def to_dict(self):

        return {
            "weights_input_layer" : self.W1.tolist(),
            "weights_output_layer" : self.W2.tolist(),
            "bias_input_layer" : self.B1.tolist(),
            "bias_output_layer" : self.B2.tolist(),
            "scaler_mean" : self.scaler.mean_.tolist(),
            "scaler_std" : self.scaler.scale_.tolist()
        }

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            params = json.load(f)
        W1 = np.array(params['weights_input_layer'])
        model_load = cls(n_inputs=W1.shape[0], n_hidden=W1.shape[1])
        model_load.W1 = W1
        model_load.W2 = np.array(params['weights_output_layer'])
        model_load.B1 = np.array(params['bias_input_layer'])
        model_load.B2 = np.array(params['bias_output_layer'])
        model_load.scaler.mean_ = np.array(params['scaler_mean'])
        model_load.scaler.scale_ = np.array(params['scaler_std'])

        return model_load    


def main():
    db_path = Path(__file__).resolve().parent.parent / 'data' / 'weather.db'
    connection = sqlite3.connect(db_path)
    try:
        df = pd.read_sql(f"SELECT {', '.join(FEATURES)}, precipitation FROM weather", connection)
    finally:
        connection.close()

    X = df[FEATURES].to_numpy()
    y = df['precipitation'].to_numpy().reshape(-1, 1)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    model = NeuralNetwork(n_inputs=len(FEATURES))
    model.fit(X_train, y_train)

    model.save("model_weather.json")
    loaded = NeuralNetwork.load("model_weather.json")
    print('Loaded model gives same predictions:', np.array_equal(model.predict(X_test), loaded.predict(X_test)))

    pred = model.predict(X_test)

    print(f'The model accuracy is: {round(metrics.accuracy_score(y_test, pred) * 100, 2)}%\n')
    print('confusion matrix:\n')
    print(metrics.confusion_matrix(y_test, pred))

    model.plot_loss()
    model.plot_decision_boundary(X_test, y_test)


if __name__ == '__main__':
    main()
