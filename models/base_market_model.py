"""Generic sklearn-backed binary classifier, shared by every market instead of
16 near-identical hand-written training blocks. Replaces the legacy hand-rolled
neural net - same zero-cost/local property (a pip package, no API), far less
bug surface, better small-sample behavior for newly onboarded leagues.

Chronological split is ascending by date with the MOST RECENT slice held out
as test - the legacy trainer sorted newest-first and tested on the oldest 20%,
which is backwards for time-series validation. Caller is responsible for
passing features_list/labels already sorted ascending by match date.
"""

from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score

MODELS_DIR = Path(__file__).resolve().parent.parent / "data" / "models"


class MarketModel:
    def __init__(self, market_name: str, feature_columns: list[str]):
        self.market_name = market_name
        self.feature_columns = feature_columns
        self.model: LogisticRegression | None = None
        self.metrics: dict = {}

    def _vectorize(self, features_list: list[dict]) -> np.ndarray:
        return np.array([[float(f.get(c) or 0.0) for c in self.feature_columns] for f in features_list])

    def train(self, features_list: list[dict], labels: list[int], test_holdout_fraction: float = 0.18) -> dict:
        n = len(features_list)
        n_test = max(1, int(n * test_holdout_fraction))
        n_train = n - n_test

        X, y = self._vectorize(features_list), np.array(labels)
        X_train, X_test = X[:n_train], X[n_train:]
        y_train, y_test = y[:n_train], y[n_train:]

        n_pos, n_neg = int(y_train.sum()), int(len(y_train) - y_train.sum())
        self.model = LogisticRegression(class_weight="balanced", max_iter=3000)
        self.model.fit(X_train, y_train)

        self.metrics = {"n_train": n_train, "n_test": n_test, "n_train_positive": n_pos, "n_train_negative": n_neg}
        if len(y_test) > 0:
            probs = self.model.predict_proba(X_test)[:, 1]
            preds = (probs >= 0.5).astype(int)
            self.metrics["accuracy"] = float(accuracy_score(y_test, preds))
            self.metrics["brier_score"] = float(brier_score_loss(y_test, probs))
            if len(set(y_test.tolist())) > 1:
                self.metrics["log_loss"] = float(log_loss(y_test, probs, labels=[0, 1]))
                self.metrics["roc_auc"] = float(roc_auc_score(y_test, probs))
        return self.metrics

    def predict_proba(self, features: dict) -> float:
        if self.model is None:
            raise RuntimeError(f"model for {self.market_name} is not trained/loaded")
        return float(self.model.predict_proba(self._vectorize([features]))[0, 1])

    def save(self, path: Path | None = None) -> Path:
        path = path or MODELS_DIR / f"{self.market_name}.joblib"
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self.model, "feature_columns": self.feature_columns, "metrics": self.metrics}, path)
        return path

    @classmethod
    def load(cls, market_name: str, path: Path | None = None) -> "MarketModel":
        path = path or MODELS_DIR / f"{market_name}.joblib"
        blob = joblib.load(path)
        instance = cls(market_name, blob["feature_columns"])
        instance.model = blob["model"]
        instance.metrics = blob.get("metrics", {})
        return instance
