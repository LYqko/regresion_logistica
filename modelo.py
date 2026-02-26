import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Ejemplo simple con datos ficticios
X = [[0], [1], [2], [3], [4], [5]]
y = [0, 0, 0, 1, 1, 1]

# Separar datos
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Crear modelo
model = LogisticRegression()

# Entrenar modelo
model.fit(X_train, y_train)

# Predecir
predicciones = model.predict(X_test)

# Evaluar
print("Accuracy:", accuracy_score(y_test, predicciones))