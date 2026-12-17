# Red neuronal desde cero con NumPy

Red neuronal con **una sola capa oculta**, programada a mano y entrenada **sin librerías de ML**. El objetivo era aprender un poquito de deep learning antes de mi segundo cuatrimestre.

## Motivación

Hace dos semanas me vi con ganas de programar una red neuronal desde cero. A principios de este cuatrimestre aprendí a entrenar modelos y a ver sus resultados con **scikit-learn**, pero... le quita todo lo divertido, ¿no?

Por eso me sumé a este reto. Mi objetivo principal es **entender las entrañas del Machine Learning** y llevar un modelo a producción, aunque de momento solo está resuelta la parte matemática del modelo.

A continuación cuento cómo lo hice.

---

## Librerías necesarias

NumPy hace todo el trabajo matemático. Pandas y scikit-learn solo se usan para cargar datos, escalar y evaluar; **no para entrenar**.

```python
import pandas as pd
import numpy as np
import json
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn import metrics
```

## La red como una clase

Inicializamos la red como una clase, para practicar **POO en Python**. Los pesos empiezan pequeños para que la primera predicción ronde el 0.50 y el entrenamiento la mueva desde ahí.

```python
class NeuralNetwork:
    def __init__(self, n_inputs=2, n_hidden=4, lr=0.5, epochs=8000, seed=42):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(loc=0.0, scale=0.1, size=(n_inputs, n_hidden))
        self.B1 = np.zeros((1, n_hidden))
        self.W2 = rng.normal(loc=0.0, scale=0.1, size=(n_hidden, 1))
        self.B2 = np.zeros((1, 1))
        self.lr = lr
        self.epochs = epochs
        self.error = []
        self.scaler = StandardScaler()
```

## Forward y backward

- **`forward`**: lleva los datos desde la entrada hasta la *output layer* y produce una predicción.
- **`backward`**: calcula cuánto contribuyó cada peso al error y permite que la red **aprenda de sus errores**, acercándose cada vez más a la solución.

### Forward

```mermaid
flowchart LR
    X["X<br/>(entrada)"] -->|"z1 = X·W1 + B1"| H["a1 = sigmoid(z1)<br/>(capa oculta)"]
    H -->|"z2 = a1·W2 + B2"| O["a2 = sigmoid(z2)<br/>(predicción)"]
```

```python
def forward(self, X):
    z1 = X @ self.W1 + self.B1
    a1 = sigmoid(z1)
    z2 = a1 @ self.W2 + self.B2
    a2 = sigmoid(z2)
    return a1, a2
```

### Backward

```mermaid
flowchart RL
    E["error de salida<br/>a2 - y"] -->|"dW2, dB2"| H["error oculto<br/>(error · W2ᵀ) · a1(1-a1)"]
    H -->|"dW1, dB1"| X["X"]
```

```python
def backward(self, X, y, a1, a2):
    output_error = a2 - y
    dweight2 = (1/len(X)) * (a1.T @ output_error)
    dbias2 = (1/len(X)) * np.sum(output_error, axis=0, keepdims=True)
    error_hidden = output_error @ self.W2.T * (a1 * (1 - a1))
    dweight1 = (1/len(X)) * (X.T @ error_hidden)
    dbias1 = (1/len(X)) * np.sum(error_hidden, axis=0, keepdims=True)
    return dweight1, dbias1, dweight2, dbias2
```

> `a2 - y` sale de combinar la derivada de la pérdida (BCE) con la de la sigmoide: `dL/dz = y_pred - y`.

## Guardar y cargar el modelo

Una vez entrenada la red, queremos ser óptimos: no tiene sentido **reentrenarla cada vez que predice**. Las funciones `save` y `load` guardan en un archivo `model.json` los pesos actualizados al final del entrenamiento (y los parámetros del escalador), de modo que cada ejecución predice a partir de ese JSON.

```python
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
```

---

## Resultados

Dataset: `data/circles.csv` (200 puntos en dos círculos concéntricos, no separables linealmente).
Configuración: división 60/40 estratificada, 4 neuronas ocultas, `lr=0.5`, 8000 épocas.

- **Accuracy en test:** 100 %
- **Matriz de confusión** (80 muestras de test):

|              | Predicho 0 | Predicho 1 |
|--------------|-----------:|-----------:|
| **Real 0**   | 40         | 0          |
| **Real 1**   | 0          | 40         |

- El modelo cargado desde `model.json` produce exactamente las mismas predicciones que el original.

![Frontera de decisión](decision_boundary.png)

## Estructura del proyecto

```
etl-neural-network/
├── data/
│   ├── circles.csv
│   └── toy.csv
├── src/
│   ├── model_numpy.py     # red neuronal, entrenamiento y evaluación
│   ├── extract.py
│   ├── transform.py
│   └── main.py
├── decision_boundary.png
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
└── requierements.txt
```

## Cómo ejecutarlo

Desde la raíz del proyecto (las rutas a los datos son relativas):

```bash
pip install -r requierements.txt
python src/model_numpy.py
```

Esto entrena la red, guarda los pesos en `model.json`, imprime accuracy y matriz de confusión, y genera `error.png` y `decision_boundary.png`.

## Próximos pasos

- [ ] Pipeline ETL (`extract` / `transform`) que alimente el modelo
- [ ] API para servir predicciones a partir de `model.json`
- [ ] Contenerizar todo el flujo con Docker
