"""Unit tests for the weekly panel, local projections and the out-of-sample forecast machinery.

All inputs are small hand-built series, so expected values can be checked by hand.
"""

import math

import numpy as np
import pandas as pd
import pytest

from src.forecasting import compare_forecasts, expanding_window_predictions, forecast_frame
from src.weekly_analysis import lp_frame
from src.weekly_panel import (CORE_DAILY, add_weekly_differences, realized_variance,
                              resolve_weekly_sample, variance_risk_premium, weekly_levels,
                              weekly_sample_days)


# ---------------------------------------------------------------------------
# Daily measures
# ---------------------------------------------------------------------------

def test_realized_variance_trailing_window():
    close = pd.Series([100.0, 101.0, 99.0, 102.0], index=pd.bdate_range("2024-01-01", periods=4))
    r = np.log(close).diff()
    rv = realized_variance(close, window=2)
    assert np.isnan(rv.iloc[1])                      # only one return so far
    expected = (252 / 2) * (r.iloc[1] ** 2 + r.iloc[2] ** 2) * 1e4
    assert rv.iloc[2] == pytest.approx(expected)
    assert rv.iloc[3] == pytest.approx((252 / 2) * (r.iloc[2] ** 2 + r.iloc[3] ** 2) * 1e4)


def test_variance_risk_premium_units():
    # VIX 20 -> 400 (%^2); realized vol 15% -> 225 (%^2)
    assert variance_risk_premium(20.0, 225.0) == pytest.approx(175.0)


# ---------------------------------------------------------------------------
# Weekly sampling
# ---------------------------------------------------------------------------

def _daily(dates, overrides: dict | None = None) -> pd.DataFrame:
    """CORE_DAILY columns on `dates`; overrides maps (column, day) -> value."""
    idx = pd.DatetimeIndex(dates)
    df = pd.DataFrame({c: np.arange(1.0, len(idx) + 1) for c in CORE_DAILY}, index=idx)
    for (col, day), value in (overrides or {}).items():
        df.loc[pd.Timestamp(day), col] = value
    return df


def test_sample_day_is_last_common_day_of_week():
    # Weeks ending Wednesday: (Thu 2024-01-04 .. Wed 01-10), (.. Wed 01-17), (.. Wed 01-24).
    dates = pd.bdate_range("2024-01-04", "2024-01-24")
    daily = _daily(dates, {("baa10y", "2024-01-17"): np.nan})   # bond holiday on the second Wednesday
    days = weekly_sample_days(daily, "WED")
    assert list(days) == [pd.Timestamp("2024-01-10"), pd.Timestamp("2024-01-16"), pd.Timestamp("2024-01-24")]
    # The same holiday in the final week makes that week partial (conservative rule).
    assert list(weekly_sample_days(daily.loc[:"2024-01-17"], "WED")) == [pd.Timestamp("2024-01-10")]


def test_week_without_common_day_is_kept_as_missing():
    dates = pd.bdate_range("2024-01-04", "2024-01-24")
    gap = {("skew_index", str(d.date())): np.nan for d in pd.bdate_range("2024-01-11", "2024-01-17")}
    days = weekly_sample_days(_daily(dates, gap), "WED")
    assert len(days) == 3 and pd.isna(days.iloc[1])
    assert days.index.equals(pd.period_range(days.index[0], periods=3, freq="W-WED"))


def test_partial_final_week_dropped():
    dates = pd.bdate_range("2024-01-04", "2024-01-15")      # second week stops on Monday
    days = weekly_sample_days(_daily(dates), "WED")
    assert list(days) == [pd.Timestamp("2024-01-10")]


def test_weekly_return_and_realized_variance_use_all_days_between_sample_days():
    dates = pd.bdate_range("2024-01-04", "2024-01-17")
    close = pd.Series(100 * np.exp(np.linspace(0, 0.1, len(dates))), index=dates)
    daily = _daily(dates)
    daily["sp500"] = close
    for c in ["vix", "skew_index", "skew_std", "var30", "m3_proxy", "rv", "vrp", "vvix"]:
        daily[c] = 1.0
    levels = weekly_levels(daily, weekly_sample_days(daily, "WED"))
    r = np.log(close).diff()
    between = (r.index > pd.Timestamp("2024-01-10")) & (r.index <= pd.Timestamp("2024-01-17"))
    assert levels["ret_sp"].iloc[1] == pytest.approx(math.log(close["2024-01-17"] / close["2024-01-10"]))
    assert levels["rv_week"].iloc[1] == pytest.approx((r[between] ** 2).sum() * 1e4)
    assert np.isnan(levels["ret_sp"].iloc[0])


def test_weekly_differences_refuse_gaps():
    idx = pd.PeriodIndex(["2024-01-10", "2024-01-24"], freq="W-WED")
    panel = pd.DataFrame({v: [1.0, 2.0] for v in
                          ["baa10y", "vix", "var30", "skew_std", "m3_proxy", "vrp", "vvix"]}, index=idx)
    with pytest.raises(ValueError):
        add_weekly_differences(panel)


def test_alternative_week_ending_is_clipped_to_last_complete_week():
    idx = pd.period_range("2026-10-02", "2026-10-23", freq="W-FRI")
    days = pd.Series(idx.end_time.normalize(), index=idx)
    start, end = resolve_weekly_sample(days, {"start": "2026-10-02", "end": "2026-10-28"}, "FRI", strict=False)
    assert end == pd.Period("2026-10-23", freq="W-FRI")
    with pytest.raises(ValueError):
        resolve_weekly_sample(days, {"start": "2026-10-02", "end": "2026-10-28"}, "FRI", strict=True)


# ---------------------------------------------------------------------------
# Local projections
# ---------------------------------------------------------------------------

def _encoded_panel(n: int = 12) -> pd.DataFrame:
    """Each value encodes its own week number, so timing can be read off directly."""
    idx = pd.period_range("2024-01-03", periods=n, freq="W-WED")
    t = np.arange(n, dtype=float)
    return pd.DataFrame({"y": 100 + t, "s": 200 + t, "c": 300 + t, "v": 400 + t}, index=idx)


def test_lp_frame_cumulative_and_post_impact_timing():
    panel = _encoded_panel()
    h = 3
    cum = lp_frame(panel, "y", "s", h, lags=2, contemporaneous=["c"], lagged=["v"])
    post = lp_frame(panel, "y", "s", h, lags=2, contemporaneous=["c"], lagged=["v"], post_impact=True)
    t = 5
    assert cum["dep"].iloc[t] == (100 + t + h) - (100 + t - 1)
    assert post["dep"].iloc[t] == (100 + t + h) - (100 + t)
    assert cum["s"].iloc[t] == 200 + t and cum["c_L0"].iloc[t] == 300 + t
    assert cum["v_L1"].iloc[t] == 400 + t - 1 and cum["v_L2"].iloc[t] == 400 + t - 2
    # No regressor carries information from after week t.
    regressors = cum.drop(columns="dep").iloc[t]
    assert all((x % 100) <= t for x in regressors)


def test_lp_frame_requires_contiguous_weeks():
    panel = _encoded_panel().drop(pd.Period("2024-01-17", freq="W-WED"))
    with pytest.raises(ValueError):
        lp_frame(panel, "y", "s", 1, 1, ["c"], ["v"])


# ---------------------------------------------------------------------------
# Forecasting
# ---------------------------------------------------------------------------

def test_forecast_frame_alignment():
    panel = _encoded_panel()
    panel["date"] = panel.index.end_time.normalize()
    frame, bench, aug = forecast_frame(panel, "y", "s", base=["c"], lags=2)
    row = frame.iloc[0]                      # first complete row is week 1 (lag 1 needs week 0)
    t = 1
    assert row["y"] == 100 + t + 1
    assert row["y_L0"] == 100 + t and row["y_L1"] == 100 + t - 1
    assert bench == ["y_L0", "y_L1", "c_L0", "c_L1"] and aug == bench + ["s_L0", "s_L1"]
    assert all((frame.iloc[0][aug] % 100) <= t)


def test_expanding_window_never_trains_on_the_forecast_row_or_later():
    n, initial, step = 20, 8, 3
    seen = []

    def spy(X_train, y_train, X_test):
        seen.append((len(X_train), X_test[:, 0].astype(int).tolist()))
        return np.zeros(len(X_test))

    X = np.arange(n, dtype=float).reshape(-1, 1)      # column 0 = row number
    pred = expanding_window_predictions(X, np.zeros(n), spy, initial, step)
    assert np.isnan(pred[:initial]).all() and not np.isnan(pred[initial:]).any()
    for n_train, test_rows in seen:
        assert n_train == test_rows[0]                # trained on rows 0..first_test_row-1
        assert len(test_rows) <= step


def test_compare_forecasts_extremes():
    rng = np.random.default_rng(0)
    y = rng.normal(size=200)
    bench = np.zeros(200)
    assert compare_forecasts(y, bench, bench)["oos_r2_vs_benchmark"] == pytest.approx(0.0)
    perfect = compare_forecasts(y, bench, y)
    assert perfect["oos_r2_vs_benchmark"] == pytest.approx(1.0)
    assert perfect["dm_p"] < 0.001 and perfect["cw_p"] < 0.001
