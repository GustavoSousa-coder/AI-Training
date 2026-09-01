from sklearn.datasets import make_classification

from src.oia_ml.models.random_forest import RandomForestModel

X, y = make_classification(n_samples=100, n_features=5, random_state=42)
modelo = RandomForestModel(n_estimators=50, random_state=42)
modelo.fit(X, y)
print(modelo.predict(X[:5]))