"""Generic sklearn-backed binary classifier, shared by every market instead of
16 near-identical hand-written training blocks. Replaces the legacy hand-rolled
neural net - same zero-cost/local property (a pip package, no API), far less
bug surface, better small-sample behavior for newly onboarded leagues.

CALIBRATION IS THE POINT HERE, not raw accuracy. The probability this emits is
the actual product: it's shown to the user and subtracted from bookmaker-implied
probability to compute betting edge, so a number that ranks correctly but is
numerically wrong is worse than useless.

This previously used LogisticRegression(class_weight="balanced"), which
reweights training until the effective prior is 50/50. That's a reasonable
choice when you want minority-class recall or ranking - but it destroys
calibration, and it did: measured against 17,789 finished matches, every rare
market collapsed toward ~50% regardless of its true rate (over_55 predicted
48.5% against a true 6.2%; combined_7plus 32.8% against 2.3%). Hence the plain
unweighted fit plus an explicit calibration stage below.

Chronological split is ascending by date - the legacy trainer sorted
newest-first and tested on the oldest 20%, which is backwards for time-series
validation. Caller passes features_list/labels already sorted ascending by
match date. The split is three-way: the oldest slice fits the model, the middle
slice fits the calibrator, and the most recent slice is held out untouched for
honest evaluation.
"""

import logging
from pathlib import Path

import joblib
import numpy as np

# scikit-learn is imported INSIDE train() rather than here, and this is the only
# module in the project that touches it.
#
# It is needed to FIT a model. It is not needed to read a stored prediction out
# of SQLite, which is what 12 of the web tier's 13 routes do - yet a module-level
# import here put the training library on the import path of the entire
# application. When it failed, `create_app()` failed, and with it every page,
# plus the scheduler and all of its ingestion jobs.
#
# That is not hypothetical. Windows Smart App Control began enforcing on the
# development machine and blocked scikit-learn's unsigned native extensions;
# the whole platform stopped booting over a library that the pages being served
# never needed. The same shape of failure would follow a corrupt install or a
# broken wheel on a deploy host.
#
# So: fitting requires scikit-learn and fails loudly without it (see train());
# serving degrades to the market being unavailable (see load_active_model()).
# numpy and joblib stay here - _vectorize needs numpy at class level, and both
# are pure enough to be safe dependencies of merely importing this module.

logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).resolve().parent.parent / "data" / "models"

# Isotonic fits any monotone shape but needs real volume or it overfits the
# calibration slice; Platt/sigmoid has two parameters and stays stable on small
# samples. Below this many calibration rows, prefer sigmoid.
ISOTONIC_MIN_SAMPLES = 1000

# Never let the calibration slice eat the training set - below this many
# remaining training rows, skip calibration rather than fit a calibrator on a
# handful of rows and present the result as trustworthy.
MIN_TRAIN_ROWS_FOR_CALIBRATION = 50


class MarketModel:
    def __init__(self, market_name: str, feature_columns: list[str]):
        self.market_name = market_name
        self.feature_columns = feature_columns
        self.model = None
        self.metrics: dict = {}

    def _vectorize(self, features_list: list[dict]) -> np.ndarray:
        return np.array([[float(f.get(c) or 0.0) for c in self.feature_columns] for f in features_list])

    def train(
        self,
        features_list: list[dict],
        labels: list[int],
        test_holdout_fraction: float = 0.18,
        calibration_fraction: float = 0.15,
        X: np.ndarray | None = None,
    ) -> dict:
        """`X` lets a caller pass rows that are already vectorised.

        features/feature_store.py stores values positionally in FEATURE_COLUMNS
        order - the exact layout _vectorize produces - so decoding them into
        dicts just to convert them straight back cost ~1.5GB of object overhead
        across 223k matches and exhausted a 6GB machine. When X is given,
        features_list is only used for its length.
        """
        # Imported here, not at module scope - see the note at the top of this
        # file. Training genuinely needs scikit-learn, so an ImportError here is
        # correct and must propagate: a retrain that quietly produced nothing
        # would be far worse than one that stops, and this codebase has already
        # been bitten by a model that kept serving when it should not have.
        from sklearn.calibration import CalibratedClassifierCV
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import (
            accuracy_score,
            brier_score_loss,
            log_loss,
            roc_auc_score,
        )
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        y = np.array(labels)
        X = self._vectorize(features_list) if X is None else X
        n = len(y)
        n_test = max(1, int(n * test_holdout_fraction))
        n_calib = max(1, int(n * calibration_fraction))
        if n - n_test - n_calib < MIN_TRAIN_ROWS_FOR_CALIBRATION:
            n_calib = 0
        n_train = n - n_test - n_calib

        X_train, y_train = X[:n_train], y[:n_train]
        X_calib, y_calib = X[n_train:n_train + n_calib], y[n_train:n_train + n_calib]
        X_test, y_test = X[n_train + n_calib:], y[n_train + n_calib:]

        # Standardise before fitting. The features span wildly different scales -
        # referee_matches runs into the hundreds, shots into the tens, while
        # every streak and implied probability sits in [0,1] - and lbfgs on
        # unscaled inputs of that spread does not converge: the retrain logged
        # ConvergenceWarning after 3,000 iterations, meaning those models were
        # underfit relative to what the same data supports.
        #
        # A Pipeline rather than a bare scaler, so the transform is fitted on
        # the TRAIN slice only and travels with the model. Scaling on all rows
        # first would leak the holdout's distribution into training, and a
        # scaler that is not saved alongside the estimator makes every later
        # predict_proba silently wrong.
        base = Pipeline([
            ("scale", StandardScaler()),
            ("lr", LogisticRegression(max_iter=3000)),
        ])
        base.fit(X_train, y_train)

        # Calibration needs both classes present in the calibration slice - a
        # rare market can easily produce an all-negative recent window, and
        # fitting a calibrator on a single class silently yields a constant.
        calibration_method = None
        if n_calib > 0 and len(set(y_calib.tolist())) > 1:
            calibration_method = "isotonic" if n_calib >= ISOTONIC_MIN_SAMPLES else "sigmoid"
            calibrated = CalibratedClassifierCV(estimator=base, method=calibration_method, cv="prefit")
            calibrated.fit(X_calib, y_calib)
            self.model = calibrated
        else:
            self.model = base

        self.metrics = {
            "n_train": n_train,
            "n_test": len(y_test),
            "n_calibration": n_calib,
            "calibration_method": calibration_method,
            "n_train_positive": int(y_train.sum()),
            "n_train_negative": int(len(y_train) - y_train.sum()),
        }

        if len(y_test) > 0:
            probs = self.model.predict_proba(X_test)[:, 1]
            preds = (probs >= 0.5).astype(int)
            self.metrics["accuracy"] = float(accuracy_score(y_test, preds))
            self.metrics["brier_score"] = float(brier_score_loss(y_test, probs))
            # The diagnostic that would have caught the class_weight bug on day
            # one: mean predicted probability against the rate actually observed
            # in the same held-out window. Accuracy cannot see this at all - on a
            # 2.3%-base-rate market, always answering "no" scores 97.7%.
            self.metrics["predicted_mean"] = float(probs.mean())
            self.metrics["observed_rate"] = float(y_test.mean())
            self.metrics["calibration_error"] = float(abs(probs.mean() - y_test.mean()))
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


_active_cache: dict[str, MarketModel | None] = {}


def clear_active_cache() -> None:
    """Drop the memoized models, so a caller starting a fresh pass picks up
    anything retrained or retired since."""
    _active_cache.clear()


def load_active_model(conn, market_name: str) -> MarketModel | None:
    """The APPROVED model for a market, or None.

    model_registry is the authority on what may serve - not the presence of a
    file. Both the scheduler and the Flask star-predictions page used to call
    MarketModel.load() by filename alone, so retiring a model changed nothing:
    scripts/retire_undiscriminating_models.py set is_active=0 on corners_125 for
    a ROC AUC of 0.463 - worse than random - and it kept being written for every
    fixture. Training also saved the artifact before recording the row, which is
    how 32 files came to sit against 13 registry entries; "a file exists" has
    never meant "this model was approved".

    Returning None puts the market on the same path as one that was never
    trained: the caller falls back to a labeled baseline or omits the market,
    which is the honest answer.
    """
    if market_name not in _active_cache:
        active = conn.execute(
            "SELECT 1 FROM model_registry WHERE market=? AND is_active=1 LIMIT 1", (market_name,)
        ).fetchone()
        if active is None:
            _active_cache[market_name] = None
        else:
            try:
                _active_cache[market_name] = MarketModel.load(market_name)
            except FileNotFoundError:
                logger.warning("market %s is active in model_registry but its artifact is missing", market_name)
                _active_cache[market_name] = None
            except ImportError as e:
                # Unpickling a fitted Pipeline imports scikit-learn, so this is
                # the real boundary between "can serve models" and "cannot".
                # Degrading to None keeps every page that only reads stored
                # predictions working, instead of taking the site down over a
                # library those pages never use.
                #
                # ImportError ONLY. A corrupt artifact or an unreadable file must
                # keep failing the way it does now - silently treating a broken
                # model as an absent one is how a bad model goes unnoticed.
                logger.warning(
                    "market %s cannot be loaded - scikit-learn is unavailable (%s). "
                    "Stored predictions are unaffected; live model probabilities are not "
                    "available in this process.", market_name, e)
                _active_cache[market_name] = None
    return _active_cache[market_name]
