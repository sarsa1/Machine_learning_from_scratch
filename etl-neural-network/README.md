# Red neuronal desde cero con NumPy

Red neuronal con **una sola capa oculta**, programada a mano y entrenada **sin librerías de ML**, que predice **si va a haber precipitación** en una hora dada a partir de otras variables meteorológicas. El objetivo era aprender un poquito de deep learning antes de mi segundo cuatrimestre.

## Motivación

Hace unas semanas me vi con ganas de programar una red neuronal desde cero. A principios de este cuatrimestre aprendí a entrenar modelos y a ver sus resultados con **scikit-learn**, pero... le quita todo lo divertido, ¿no?

Por eso me sumé a este reto. Mi objetivo principal es **entender las entrañas del Machine Learning** y llevar un modelo a producción. La parte matemática ya está resuelta y ahora se alimenta de datos reales a través de un pipeline ETL; todavía falta servir el modelo.

A continuación cuento cómo lo hice.

---

## Librerías necesarias

NumPy hace todo el trabajo matemático. Requests y pandas se usan para traer y preparar los datos, y scikit-learn para escalar, dividir, evaluar y comparar con otros modelos; **no para entrenar la red**.

```python
import pandas as pd
import numpy as np
import json
import sqlite3
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn import metrics
```

## El pipeline ETL

Los datos vienen de la API [Open-Meteo](https://open-meteo.com/) (Historical Forecast): datos horarios de Berlín entre el 02/02/2023 y el 17/12/2026, **33.960 filas**.

```mermaid
flowchart LR
    A["API Open-Meteo"] -->|"extract.py"| D["DataFrame"]
    D -->|"transform.py"| T["datos limpios<br/>precipitation → 0/1"]
    T -->|"load.py"| S[("SQLite<br/>data/weather.db")]
    S --> M["model_numpy.py"]
```

- **`extract`**: pide los datos a la API y controla los errores HTTP, de conexión y de *timeout*.
- **`transform`**: elimina nulos, convierte la fecha y deja la etiqueta en 1 si hubo precipitación y 0 si no.
- **`load`**: guarda todo en SQLite. La fecha es la clave primaria y se usa `INSERT OR REPLACE`, así que ejecutarlo dos veces **no duplica filas**.

La red recibe estas 9 variables:

```python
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
```

## La red como una clase

Inicializamos la red como una clase, para practicar **POO en Python**. Los pesos empiezan pequeños para que la primera predicción ronde el 0.50 y el entrenamiento la mueva desde ahí.

```python
class NeuralNetwork:
    def __init__(self, n_inputs=9, n_hidden=4, lr=0.5, epochs=1500, seed=42):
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
    E["error de salida<br/>(a2 - y) · peso"] -->|"dW2, dB2"| H["error oculto<br/>(error · W2ᵀ) · a1(1-a1)"]
    H -->|"dW1, dB1"| X["X"]
```

```python
def backward(self, X, y, a1, a2):
    output_error = a2 - y
    output_error = np.where(y == 1, output_error * 4, output_error * 1)
    dweight2 = (1/len(X)) * (a1.T @ output_error)
    dbias2 = (1/len(X)) * np.sum(output_error, axis=0, keepdims=True)
    error_hidden = output_error @ self.W2.T * (a1 * (1 - a1))
    dweight1 = (1/len(X)) * (X.T @ error_hidden)
    dbias1 = (1/len(X)) * np.sum(error_hidden, axis=0, keepdims=True)
    return dweight1, dbias1, dweight2, dbias2
```

> `a2 - y` sale de combinar la derivada de la pérdida (BCE) con la de la sigmoide: `dL/dz = y_pred - y`.

### Clases desbalanceadas

Solo el **11 %** de las horas tienen precipitación, así que una red que dijera siempre "no" acertaría el 89 % sin haber aprendido nada. Para evitarlo:

- Los errores en las horas con precipitación **pesan 4 veces más** (en el gradiente y en la pérdida).
- El umbral de decisión baja de 0.5 a **0.4**.

## Guardar y cargar el modelo

Una vez entrenada la red, queremos ser óptimos: no tiene sentido **reentrenarla cada vez que predice**. Las funciones `save` y `load` guardan en un archivo `model_weather.json` los pesos actualizados al final del entrenamiento (y los parámetros del escalador), de modo que se puede predecir a partir de ese JSON.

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

Configuración: división 80/20 estratificada, 4 neuronas ocultas, `lr=0.5`, 1500 épocas, peso 4 para la clase positiva y umbral 0.4.

- **Matriz de confusión** (6.792 muestras de test):

|              | Predicho 0 | Predicho 1 |
|--------------|-----------:|-----------:|
| **Real 0**   | 4837       | 1208       |
| **Real 1**   | 133        | 614        |

La red detecta el **82 %** de las horas con precipitación (*recall*), aunque solo acierta en el **34 %** de las veces que la anuncia (*precision*).

### Comparación con scikit-learn

Para saber si esos números son buenos, `baseline.py` compara la red con dos modelos de scikit-learn sobre el mismo test:

| Modelo              | Precision | Recall | F1    | PR-AUC | ROC-AUC |
|---------------------|----------:|-------:|------:|-------:|--------:|
| **Mi red neuronal** | 0.337     | 0.822  | 0.478 | 0.493  | 0.891   |
| Regresión logística | 0.329     | 0.805  | 0.468 | 0.465  | 0.884   |
| Gradient boosting   | 0.415     | 0.798  | 0.546 | 0.616  | 0.915   |

La red supera por poco a la regresión logística, pero el *gradient boosting* le gana con claridad en PR-AUC.

> Con una división **cronológica** (entrenar con el pasado y evaluar con el futuro), que es más realista, los dos modelos de scikit-learn empeoran: el PR-AUC del *gradient boosting* baja a 0.465. La red todavía no la he evaluado así.

### Frontera de decisión

Como hay 9 variables, los puntos se proyectan sobre sus **dos componentes principales** (PCA). La frontera es un corte en ese plano, así que es una aproximación visual.

![Frontera de decisión](decision_boundary.png)

## Estructura del proyecto

```
etl-neural-network/
├── data/
│   ├── circles.csv
│   ├── toy.csv
│   └── weather.db         # se genera con main.py
├── src/
│   ├── extract.py         # descarga de la API
│   ├── transform.py       # limpieza y etiqueta
│   ├── load.py            # carga en SQLite
│   ├── main.py            # ejecuta el ETL
│   ├── model_numpy.py     # red neuronal, entrenamiento y evaluación
│   └── baseline.py        # comparación con scikit-learn
├── model_weather.json
├── decision_boundary.png
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
└── uv.lock
```

## Cómo ejecutarlo

Desde la raíz del proyecto, con [uv](https://docs.astral.sh/uv/):

```bash
uv sync
uv run python src/main.py          # ETL: crea data/weather.db
uv run python src/model_numpy.py   # entrena y evalúa la red
uv run python src/baseline.py      # compara con scikit-learn
```

`model_numpy.py` guarda los pesos en `model_weather.json`, imprime accuracy y matriz de confusión, y genera `error.png` y `decision_boundary.png`.

## Próximos pasos

- [ ] API para servir predicciones a partir de `model_weather.json`
- [ ] Contenerizar todo el flujo con Docker
