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

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, random_state=42, stratify=y)

X_scaler = StandardScaler()

X_train = X_scaler.fit_transform(X_train)
X_test = X_scaler.transform(X_test)
y_train = y_train.reshape(-1, 1)
y_test = y_test.reshape(-1, 1)

rng = np.random.default_rng(42) # seed

w1 = rng.normal(loc=0.0, scale=0.1 , size=(2,4)) # first layer weight, size (2,4), cause we have 4 neurons in the hidden layer and we recieve 2 neurons.
w2 = rng.normal(loc=0.0, scale=0.1 , size=(4,1)) # hidden layer weight, size (4, 1), cause we have 1 neuron in the output, and we recieve 4 neurons from de hidden layer.
#The weights are small, this is because we want our first y_pred near 0.50, and the training will increase or decrease.
b1 = np.zeros(4)
b1 = b1.reshape(1, -1)
b2, lr = np.zeros(1), 0.5 # with 0.05 of lr the model trains slow, so we upgrade to 0.5
b2 = b2.reshape(1, 1)

epochs = 8000

error = []

def forward(X, W1, B1, W2, B2):
    z1 = X @ W1 + B1 
    a1 = sigmoid(z1)
    z2 = a1 @ W2 + B2
    a2 = sigmoid(z2)
    return a1, a2 

def backward(X, y, a1, a2, W2):
        
    output_error = a2 - y
    dweight2 = (1/len(X)) *  (a1.T @ ((output_error))) # y_pred - y_fit sale de derivar dL/dy_pred * dy_pred/dz -> dL/dz = y_pred - y_fit
    dbias2 = (1/len(X)) * np.sum(output_error, axis=0, keepdims=True)
    error_hidden = output_error @ W2.T * (a1 * (1 - a1)) # To take into account the error of the output layer we have to multiply the weights * output_error * sigmoid derivative
    dweight1 = (1/len(X)) *  (X.T @ ((error_hidden)))
    dbias1 = (1/len(X)) * np.sum(error_hidden, axis=0, keepdims=True)

    return dweight1, dbias1, dweight2, dbias2

def fit(X_fit, y_fit, W1, B1, W2, B2):
    for _ in range(epochs):
        a1, a2 = forward(X_fit, W1, B1, W2, B2)
        p = np.clip(a2, (1*10)**-15, 1 - ((1*10)**-15)) #avoids log(0) later in the error
        dw1, db1, dw2, db2 = backward(X_fit, y_fit, a1, a2, W2)
        W1 = W1 - (lr * dw1)
        W2 = W2 - (lr * dw2)
        B1 = B1 - (lr * db1)
        B2 = B2 - (lr * db2)
        error.append(np.mean(-(y_fit * np.log(p) + (1-y_fit) * np.log(1-p)))) #Ahora de biasCE
    
    plt.plot(error)
    plt.yscale('log')
    plt.xlabel('Epoch')
    plt.ylabel('Error')
    plt.savefig('error.png')

    return W1, B1, W2, B2


def predict(x, W1, B1, W2, B2):
    _, prediction = forward(x, W1, B1, W2, B2)
    predictions = prediction >= 0.5

    return predictions.astype(int)


def plot_decision_boundary(x, y, W1, B1, W2, B2):
    x1 = np.linspace(x[:, 0].min() - 0.5, x[:, 0].max() + 0.5, 200)
    x2 = np.linspace(x[:, 1].min() - 0.5, x[:, 1].max() + 0.5, 200)
    xx1, xx2 = np.meshgrid(x1, x2)
    grid = np.column_stack([xx1.ravel(), xx2.ravel()])
    _, probs = forward(grid, W1, B1, W2, B2)
    probs = probs.reshape(xx1.shape)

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
    W1, B1, W2, B2 = fit(X_train, y_train, w1, b1, w2, b2)
    pred = predict(X_test, W1, B1, W2, B2)

    print(f'The model accuracy is: {round(metrics.accuracy_score(y_test, pred) * 100, 2)}%\n')
    print(f'confusion matrix:\n')
    print(metrics.confusion_matrix(y_test, pred))

    plot_decision_boundary(X_test, y_test, W1, B1, W2, B2)
    
    

main()