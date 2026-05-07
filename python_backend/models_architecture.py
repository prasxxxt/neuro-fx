"""
NeuroFX - Model Architecture
Prashant Kumar, Swansea University (2249164)

Defines the four components of the hybrid forecasting pipeline:

    1. TimeSeriesModel: MLP over a sliding window of technical indicators
    2. FundamentalModel: Gradient-boosted trees on macroeconomic data
    3. SentimentModel: MLP on retail / institutional positioning
    4. EnsembleMetaModel: Stacking classifier that fuses the three above

Each sub-model outputs a probability distribution over the target classes
(Down / Neutral / Up).  The ensemble receives all three distributions plus
hard predictions (12 meta-features) and produces the final forecast.
"""

import os
import numpy as np
import pandas as pd
import joblib
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler

from config import (
    LOOKBACK_WINDOW,
    TIMESERIES_MODEL_PARAMS,
    FUNDAMENTAL_MODEL_PARAMS,
    SENTIMENT_MODEL_PARAMS,
    ENSEMBLE_MODEL_PARAMS,
)


# Shared utility function for creating lagged features for the TimeSeriesModel

def create_lagged_features(df, feature_cols, lookback=LOOKBACK_WINDOW):

    """Expand each feature into `lookback` lag columns.

    For an MLP to learn temporal patterns it needs an explicit
    history window - this function flattens the last N days of
    each indicator into separate columns (feature_lag_1 … feature_lag_N).
    """
    lagged = {}
    for col in feature_cols:
        for lag in range(1, lookback + 1):
            lagged[f"{col}_lag_{lag}"] = df[col].shift(lag)
    return pd.DataFrame(lagged, index=df.index)


# Sub-model 1: Time-series (technical / price-action indicators)

class TimeSeriesModel:

    """MLP trained on a flattened lookback window of technical indicators.

    In a production setting this role would be filled by an LSTM or GRU;
    the MLP with explicit lag features is a practical approximation that
    captures the same sequential dependencies.
    """

    def __init__(self, lookback=LOOKBACK_WINDOW, params=None):
        self.lookback = lookback
        self.model = MLPClassifier(**(params or TIMESERIES_MODEL_PARAMS))
        self.scaler = StandardScaler()
        self.feature_cols = None
        self.lagged_feature_names = None

    # ---- training / inference ----

    def fit(self, X, y):
        self.model.fit(self.scaler.fit_transform(X), y)
        return self

    def predict(self, X):
        return self.model.predict(self.scaler.transform(X))

    def predict_proba(self, X):
        return self.model.predict_proba(self.scaler.transform(X))

    # ---- persistence ----

    def save(self, path):
        joblib.dump({
            "model": self.model, "scaler": self.scaler,
            "feature_cols": self.feature_cols,
            "lagged_feature_names": self.lagged_feature_names,
            "lookback": self.lookback,
        }, path)

    def load(self, path):
        blob = joblib.load(path)
        self.model   = blob["model"]
        self.scaler  = blob["scaler"]
        self.feature_cols = blob["feature_cols"]
        self.lagged_feature_names = blob["lagged_feature_names"]
        self.lookback = blob["lookback"]
        return self


# Sub-model 2: Fundamental

class FundamentalModel:
    
    """Gradient-boosted classifier for macroeconomic drivers.

    Tree-based models excel on tabular, heterogeneous data like
    GDP growth, interest-rate differentials, and trade balances.
    The built-in feature-importance scores aid interpretability.
    """

    def __init__(self, params=None):
        self.model = GradientBoostingClassifier(**(params or FUNDAMENTAL_MODEL_PARAMS))
        self.scaler = StandardScaler()
        self.feature_cols = None

    def fit(self, X, y):
        self.model.fit(self.scaler.fit_transform(X), y)
        return self

    def predict(self, X):
        return self.model.predict(self.scaler.transform(X))

    def predict_proba(self, X):
        return self.model.predict_proba(self.scaler.transform(X))

    def get_feature_importance(self):
        # return {feature_name: importance} for interpretability
        if self.feature_cols:
            return dict(zip(self.feature_cols, self.model.feature_importances_))
        return dict(enumerate(self.model.feature_importances_))

    def save(self, path):
        joblib.dump({"model": self.model, "scaler": self.scaler,
                     "feature_cols": self.feature_cols}, path)

    def load(self, path):
        blob = joblib.load(path)
        self.model  = blob["model"]
        self.scaler = blob["scaler"]
        self.feature_cols = blob["feature_cols"]
        return self


# Sub-model 3: Sentiment / behavioural

class SentimentModel:

    """MLP for retail and institutional positioning data.

    Processes COT (Commitment of Traders) net positioning plus
    retail long/short ratios to capture crowd-psychology signals.
    """

    def __init__(self, params=None):
        self.model = MLPClassifier(**(params or SENTIMENT_MODEL_PARAMS))
        self.scaler = StandardScaler()
        self.feature_cols = None

    def fit(self, X, y):
        self.model.fit(self.scaler.fit_transform(X), y)
        return self

    def predict(self, X):
        return self.model.predict(self.scaler.transform(X))

    def predict_proba(self, X):
        return self.model.predict_proba(self.scaler.transform(X))

    def save(self, path):
        joblib.dump({"model": self.model, "scaler": self.scaler,
                     "feature_cols": self.feature_cols}, path)

    def load(self, path):
        blob = joblib.load(path)
        self.model  = blob["model"]
        self.scaler = blob["scaler"]
        self.feature_cols = blob["feature_cols"]
        return self


# Ensemble meta-learner (stacking)

class EnsembleMetaModel:

    """Gradient-boosted stacking classifier.

    Receives the probability vectors *and* the hard predictions from
    all three sub-models (12 meta features in total) and learns which
    submodel to trust in which market regime.
    """

    def __init__(self, params=None):
        self.model = GradientBoostingClassifier(**(params or ENSEMBLE_MODEL_PARAMS))

    @staticmethod
    def create_meta_features(tech_proba, fund_proba, sent_proba):

        """Stack submodel outputs into a single feature matrix.

        Columns:  tech_p0 tech_p1 tech_p2  fund_p0 …  sent_p2
                  tech_pred            fund_pred            sent_pred
        """
        hard_tech = np.argmax(tech_proba, axis=1).reshape(-1, 1)
        hard_fund = np.argmax(fund_proba, axis=1).reshape(-1, 1)
        hard_sent = np.argmax(sent_proba, axis=1).reshape(-1, 1)
        return np.hstack([
            tech_proba, fund_proba, sent_proba,
            hard_tech, hard_fund, hard_sent,
        ])

    def fit(self, meta_X, y):
        self.model.fit(meta_X, y)
        return self

    def predict(self, meta_X):
        return self.model.predict(meta_X)

    def predict_proba(self, meta_X):
        return self.model.predict_proba(meta_X)

    def predict_with_confidence(self, meta_X):
        """Return (predictions, confidence_scores, full_proba_matrix)."""
        proba = self.predict_proba(meta_X)
        preds = self.model.classes_[np.argmax(proba, axis=1)]
        confs = np.max(proba, axis=1)
        return preds, confs, proba

    def save(self, path):
        joblib.dump({"model": self.model}, path)

    def load(self, path):
        self.model = joblib.load(path)["model"]
        return self


# Convenience wrapper

class NeuroFXForecaster:
    
    """Bundles all four components and handles save / load."""

    def __init__(self):
        self.ts_model   = TimeSeriesModel()
        self.fund_model = FundamentalModel()
        self.sent_model = SentimentModel()
        self.ensemble   = EnsembleMetaModel()
        self.is_trained = False

    def save_all(self, directory="models"):
        os.makedirs(directory, exist_ok=True)
        self.ts_model.save(os.path.join(directory,   "timeseries_model.pkl"))
        self.fund_model.save(os.path.join(directory, "fundamental_model.pkl"))
        self.sent_model.save(os.path.join(directory, "sentiment_model.pkl"))
        self.ensemble.save(os.path.join(directory,   "ensemble_model.pkl"))

    def load_all(self, directory="models"):
        self.ts_model.load(os.path.join(directory,   "timeseries_model.pkl"))
        self.fund_model.load(os.path.join(directory, "fundamental_model.pkl"))
        self.sent_model.load(os.path.join(directory, "sentiment_model.pkl"))
        self.ensemble.load(os.path.join(directory,   "ensemble_model.pkl"))
        self.is_trained = True


# Backward-compatible alias used elsewhere in the codebase
HybridForexForecaster = NeuroFXForecaster
