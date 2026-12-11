import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn import metrics

def sigmoid(x):
    return 1/(1 + np.exp(-x))


df = pd.read_csv('data/circles.csv')

X = df.drop(columns='y', axis=1).to_numpy()
y = df['y'].to_numpy()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

X_scaler = StandardScaler()

X_train = X_scaler.fit_transform(X_train)
X_test = X_scaler.transform(X_test)
y_train = y_train.reshape(-1, 1)
y_test = y_test.reshape(-1, 1)

rng = np.random.default_rng(42) # seed

w = rng.random(len(X_train[1]))
w = w.reshape(2, 1)

b, lr = 0, 0.5 # with 0.05 of lr the model trains slow, so we upgrade to 0.5
epochs = 1000

error = []


def fit(X_fit, y_fit, weight, bias):
    for _ in range(epochs):
        z = X_fit @ weight + bias
        #L = -[y_fit·log(y_pred) + (1-y_fit)·log(1-y_pred)] # d_sigm = y_pred * (1 - y_pred)
        y_pred = sigmoid(z) # the main difference weightith linear regression it´s that it´s uses the sigmoid function and applies sigmoid derivative to the training
        p = np.clip(y_pred, (1*10)**-15, 1 - ((1*10)**-15)) #avoids log(0) later in the error
        dweight = (1/len(X_fit)) *  (X_fit.T @ ((y_pred - y_fit))) # y_pred - y_fit sale de derivar dL/dy_pred * dy_pred/dz -> dL/dz = y_pred - y_fit
        dbias = (1/len(X_fit)) * np.sum(y_pred - y_fit)
        weight = weight - (lr * dweight)
        bias = bias - (lr * dbias)
        error.append(np.mean(-(y_fit * np.log(p) + (1-y_fit) * np.log(1-p)))) #Ahora de biasCE
    
    plt.plot(error)
    plt.yscale('log')
    plt.xlabel('Epoch')
    plt.ylabel('Error')
    plt.savefig('error.png')

    return weight, bias


def predict(x, w, b):
    z = x @ w + b
    prediction = sigmoid(z)
    predictions = prediction >= 0.5

    return predictions.astype(int)


def plot_decision_boundary(x, y, w, b):
    x1 = np.linspace(x[:, 0].min() - 0.5, x[:, 0].max() + 0.5, 200)
    x2 = np.linspace(x[:, 1].min() - 0.5, x[:, 1].max() + 0.5, 200)
    xx1, xx2 = np.meshgrid(x1, x2)
    grid = np.column_stack([xx1.ravel(), xx2.ravel()])
    probs = sigmoid(grid @ w + b).reshape(xx1.shape)

    plt.figure()
    plt.contourf(xx1, xx2, probs, levels=[0, 0.5, 1], colors=['tab:blue', 'tab:orange'], alpha=0.2)
    plt.contour(xx1, xx2, probs, levels=[0.5], colors='black')

    for label, color in ((0, 'tab:blue'), (1, 'tab:orange')):
        mask = y.ravel() == label
        plt.scatter(x[mask, 0], x[mask, 1], color=color, label=f'Class {label}')

    plt.xlabel('x1 (scaled)')
    plt.ylabel('x2 (scaled)')
    plt.title('Decision boundary')
    plt.legend()
    plt.savefig('decision_boundary.png')
    plt.close()


def main():
    peso, bias = fit(X_train, y_train, w, b)
    pred = predict(X_test, peso, bias)

    print(f'The model accuracy is: {round(metrics.accuracy_score(y_test, pred) * 100, 2)}%\n')
    print(f'confusion matrix:\n')
    print(metrics.confusion_matrix(y_test, pred))

    plot_decision_boundary(X_test, y_test, peso, bias)
    

main()