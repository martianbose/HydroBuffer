from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit

@dataclass
class CVEvaluationResult:
    metrics_df: pd.DataFrame
    oof_predictions: np.ndarray

class StormHorizonForecaster:
    def __init__(self, horizon_hrs: int = 6, random_state: int = 42):
        self.horizon_hrs = int(horizon_hrs)
        self.random_state = int(random_state)
        self.model = HistGradientBoostingRegressor(
            max_iter=150,
            learning_rate=0.05,
            max_depth=4,
            min_samples_leaf=6,
            l2_regularization=0.2,
            random_state=self.random_state,
        )
        self.is_fitted = False

    def build_features(self, rainfall_mm: np.ndarray, et0_mm: np.ndarray, moisture_mm: np.ndarray) -> pd.DataFrame:
        r = pd.Series(np.asarray(rainfall_mm, dtype="float64"))
        e = pd.Series(np.asarray(et0_mm, dtype="float64"))
        m = pd.Series(np.asarray(moisture_mm, dtype="float64"))
        return pd.DataFrame({
            "rain_t0": r,
            "rain_lag1": r.shift(1).fillna(0.0),
            "rain_lag2": r.shift(2).fillna(0.0),
            "rain_lag3": r.shift(3).fillna(0.0),
            "rain_roll3": r.rolling(3, min_periods=1).sum(),
            "rain_roll6": r.rolling(6, min_periods=1).sum(),
            "rain_roll12": r.rolling(12, min_periods=1).sum(),
            "rain_max6": r.rolling(6, min_periods=1).max(),
            "et0_t0": e,
            "et0_roll6": e.rolling(6, min_periods=1).mean(),
            "et0_roll12": e.rolling(12, min_periods=1).mean(),
            "moisture_t0": m,
            "moisture_delta1": m.diff().fillna(0.0),
            "moisture_roll6": m.rolling(6, min_periods=1).mean(),
            "hour_index": np.arange(len(r), dtype="float64"),
        })

    def build_targets(self, rainfall_mm: np.ndarray) -> np.ndarray:
        rain = np.asarray(rainfall_mm, dtype="float64")
        y = np.full(len(rain), np.nan, dtype="float64")
        for i in range(len(rain) - self.horizon_hrs):
            y[i] = float(np.sum(rain[i + 1 : i + 1 + self.horizon_hrs]))
        return y

    def fit(self, rainfall_mm: np.ndarray, et0_mm: np.ndarray, moisture_mm: np.ndarray) -> "StormHorizonForecaster":
        X = self.build_features(rainfall_mm, et0_mm, moisture_mm)
        y = self.build_targets(rainfall_mm)
        valid = ~np.isnan(y)
        self.model.fit(X.loc[valid], y[valid])
        self.is_fitted = True
        return self

    def predict_horizon_series(self, rainfall_mm: np.ndarray, et0_mm: np.ndarray, moisture_mm: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            self.fit(rainfall_mm, et0_mm, moisture_mm)
        X = self.build_features(rainfall_mm, et0_mm, moisture_mm)
        return np.clip(np.asarray(self.model.predict(X), dtype="float64"), 0.0, None)

    def evaluate_cv(self, rainfall_mm: np.ndarray, et0_mm: np.ndarray, moisture_mm: np.ndarray, n_splits: int = 4) -> CVEvaluationResult:
        X = self.build_features(rainfall_mm, et0_mm, moisture_mm)
        y = self.build_targets(rainfall_mm)
        idx = np.where(~np.isnan(y))[0]
        Xv, yv = X.iloc[idx], y[idx]
        rain_v = Xv["rain_t0"].to_numpy(dtype="float64")
        oof = np.full(len(y), np.nan, dtype="float64")
        rows = []
        for fold, (tr, te) in enumerate(TimeSeriesSplit(n_splits=n_splits).split(Xv), start=1):
            m = HistGradientBoostingRegressor(
                max_iter=150,
                learning_rate=0.05,
                max_depth=4,
                min_samples_leaf=6,
                l2_regularization=0.2,
                random_state=self.random_state + fold,
            )
            m.fit(Xv.iloc[tr], yv[tr])
            preds = np.clip(m.predict(Xv.iloc[te]), 0.0, None)
            oof[idx[te]] = preds
            persist_preds = np.clip(rain_v[te] * self.horizon_hrs, 0.0, None)
            clim_preds = np.full(len(te), float(np.mean(yv[tr])), dtype="float64")
            rows.append({
                "fold": fold,
                "test_samples": int(len(te)),
                "mae_mm": round(float(mean_absolute_error(yv[te], preds)), 3),
                "rmse_mm": round(float(root_mean_squared_error(yv[te], preds)), 3),
                "persist_mae_mm": round(float(mean_absolute_error(yv[te], persist_preds)), 3),
                "clim_mae_mm": round(float(mean_absolute_error(yv[te], clim_preds)), 3),
            })
        self.fit(rainfall_mm, et0_mm, moisture_mm)
        return CVEvaluationResult(metrics_df=pd.DataFrame(rows), oof_predictions=oof)
