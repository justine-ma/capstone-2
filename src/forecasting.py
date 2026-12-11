"""Out-of-sample forecast comparison: does adding one market's changes improve forecasts
of the other's next-week change? (scripts/run_weekly.py, step 4)

For a target change y and an added variable x:

  benchmark:  y(t+1) on lags 0..L-1 of y, ret_sp, the volatility control and rv_week
  augmented:  the benchmark features plus lags 0..L-1 of x

Each model is fitted on an expanding window and refitted every `refit_every_weeks`
weeks; a forecast made at week t uses only rows whose target week is at or before t.
Both a linear regression and a gradient-boosted tree model are compared, with
hyperparameters fixed in config.yaml (not tuned).

Reported for each comparison: the out-of-sample R^2 of augmented relative to benchmark,
1 - SSE_aug / SSE_bench, and one-sided tests that the augmented model forecasts better:
Clark-West (2007), designed for nested linear models, and Diebold-Mariano. Both use
Newey-West variances.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from src.utils import newey_west_lags
from src.weekly_panel import contiguous

FitPredict = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]
BASE_FEATURES = ["ret_sp", "rv_week"]   # plus the target itself and the volatility control


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

def forecast_frame(panel: pd.DataFrame, target: str, extra: str, base: list[str], lags: int
                   ) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Rows = weeks t. Column y = target(t+1); features {v}_L{l} = v(t-l), l = 0..lags-1.

    Rows with any missing value are dropped, so the benchmark and augmented models are
    compared on the same weeks. Returns the frame, the benchmark columns and the augmented columns.
    """
    if not contiguous(panel.index):
        raise ValueError("forecast_frame needs a contiguous weekly panel")
    cols = {}
    for v in dict.fromkeys([target] + base):
        for l in range(lags):
            cols[f"{v}_L{l}"] = panel[v].shift(l)
    bench = list(cols)
    for l in range(lags):
        cols[f"{extra}_L{l}"] = panel[extra].shift(l)
    frame = pd.DataFrame(cols, index=panel.index)
    frame["y"] = panel[target].shift(-1)
    frame["target_date"] = panel["date"].shift(-1)
    frame = frame.dropna()
    return frame, bench, list(cols)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

def _standardize(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Scale by training-window mean and sd only (no information from the test rows)."""
    mu, sd = train.mean(axis=0), train.std(axis=0, ddof=0)
    sd = np.where(sd > 0, sd, 1.0)
    return (train - mu) / sd, (test - mu) / sd


def linear_fit_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """OLS with an intercept."""
    Xs, Xt = _standardize(X_train, X_test)
    A = np.column_stack([np.ones(len(Xs)), Xs])
    beta, *_ = np.linalg.lstsq(A, y_train, rcond=None)
    return np.column_stack([np.ones(len(Xt)), Xt]) @ beta


class GBMFitPredict:
    """Gradient-boosted regression trees (scikit-learn HistGradientBoostingRegressor) with fixed
    hyperparameters.

    The target is scaled by its training-window mean and sd before fitting and scaled back
    after prediction; tree splits do not depend on the scale of the features. A class rather
    than a closure so that jobs can be sent to worker processes.
    """

    def __init__(self, params: dict):
        self.params = dict(params)

    def __call__(self, X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
        from sklearn.ensemble import HistGradientBoostingRegressor

        mu, sd = y_train.mean(), y_train.std(ddof=0) or 1.0
        model = HistGradientBoostingRegressor(**self.params).fit(X_train, (y_train - mu) / sd)
        return model.predict(X_test) * sd + mu


def expanding_window_predictions(X: np.ndarray, y: np.ndarray, fit_predict: FitPredict,
                                 initial: int, refit_every: int) -> np.ndarray:
    """Forecasts for rows initial..n-1; NaN for the training-only rows before `initial`.

    Rows are in time order and row j forecasts the target of the week after j. A model
    refitted at row `origin` is trained on rows 0..origin-1 (targets observed by week
    `origin`) and forecasts rows origin..origin+refit_every-1.
    """
    n = len(y)
    pred = np.full(n, np.nan)
    for origin in range(initial, n, refit_every):
        stop = min(origin + refit_every, n)
        pred[origin:stop] = fit_predict(X[:origin], y[:origin], X[origin:stop])
    return pred


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def hac_mean_test(x: np.ndarray, nw_setting="auto") -> tuple[float, float]:
    """t-statistic that mean(x) > 0 with a Newey-West variance, and its one-sided p-value."""
    lags = newey_west_lags(len(x), nw_setting)
    fit = sm.OLS(x, np.ones((len(x), 1))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    t = float(fit.tvalues[0])
    return t, float(stats.norm.sf(t))


def compare_forecasts(y: np.ndarray, pred_bench: np.ndarray, pred_aug: np.ndarray,
                      nw_setting="auto") -> dict:
    """Out-of-sample R^2 of augmented vs benchmark, Clark-West and Diebold-Mariano tests."""
    e_b, e_a = y - pred_bench, y - pred_aug
    dm_t, dm_p = hac_mean_test(e_b ** 2 - e_a ** 2, nw_setting)
    cw_t, cw_p = hac_mean_test(e_b ** 2 - (e_a ** 2 - (pred_bench - pred_aug) ** 2), nw_setting)
    return {"oos_r2_vs_benchmark": 1 - np.sum(e_a ** 2) / np.sum(e_b ** 2),
            "cw_t": cw_t, "cw_p": cw_p, "dm_t": dm_t, "dm_p": dm_p}


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def _predictions_job(X: np.ndarray, y: np.ndarray, fit_predict: FitPredict, initial: int,
                     refit_every: int) -> np.ndarray:
    """One expanding-window run in a worker process, limited to one thread per process."""
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        return expanding_window_predictions(X, y, fit_predict, initial, refit_every)


def run_forecasts(panel: pd.DataFrame, cfg: dict, n_jobs: int = -1) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Both directions for every downside measure, with the linear and the tree model.

    The expanding-window runs are independent and run in parallel (joblib, n_jobs workers).
    Returns the comparison table and the out-of-sample predictions (long format).
    """
    from joblib import Parallel, delayed

    w = cfg["weekly"]
    fc = w["forecasting"]
    credit, vol = w["credit_var"], w["volatility_control"]
    base = BASE_FEATURES + [vol]
    models = {"linear": linear_fit_predict, "gradient boosting": GBMFitPredict(fc["gbm"])}

    specs, jobs = [], []
    for m in w["downside_risk_vars"]:
        for direction, target, extra in ((f"{credit} -> {m}", m, credit), (f"{m} -> {credit}", credit, m)):
            frame, bench_cols, aug_cols = forecast_frame(panel, target, extra, base, fc["lags"])
            y = frame["y"].to_numpy()
            for model_name, fit_predict in models.items():
                specs.append((direction, target, extra, model_name, frame, y))
                for cols in (bench_cols, aug_cols):
                    jobs.append(delayed(_predictions_job)(frame[cols].to_numpy(), y, fit_predict,
                                                          fc["initial_train_weeks"], fc["refit_every_weeks"]))
    results = Parallel(n_jobs=n_jobs)(jobs)

    rows, preds = [], []
    for i, (direction, target, extra, model_name, frame, y) in enumerate(specs):
        p_b, p_a = results[2 * i], results[2 * i + 1]
        oos = ~np.isnan(p_b)
        stats_ = compare_forecasts(y[oos], p_b[oos], p_a[oos], cfg["newey_west"]["lags"])
        rows.append({"direction": direction, "target": target, "added": extra, "model": model_name,
                     "oos_start": frame["target_date"][oos].min().date(),
                     "oos_end": frame["target_date"][oos].max().date(),
                     "N_oos": int(oos.sum()), **stats_})
        preds.append(pd.DataFrame({"direction": direction, "model": model_name,
                                   "target_date": frame["target_date"][oos], "y": y[oos],
                                   "pred_benchmark": p_b[oos], "pred_augmented": p_a[oos]}))
    return pd.DataFrame(rows), pd.concat(preds, ignore_index=True)
