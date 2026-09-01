from sklearn.ensemble import RandomForestClassifier
from src.oia_ml.core.model import BaseModel


class RandomForestModel(BaseModel):
    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int | None = None,
        random_state: int | None = None,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state

        self._model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
        )
        self._is_fitted = False

    def fit(self, X, y) -> "RandomForestModel":
        self._model.fit(X, y)
        self._is_fitted = True
        return self

    def predict(self, X):
        if not self._is_fitted:
            raise RuntimeError()
        return self._model.predict(X)