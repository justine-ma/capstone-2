"""Unit tests for transforms, monthly aggregation, differencing and lead-lag construction.

All inputs are small hand-built series, so every expected value can be checked by hand.
"""

import math

import numpy as np
import pandas as pd
import pytest

from src.build_panel import (add_differences, daily_to_monthly, last_complete_month,
                             monthly_log_return, skew_to_std, third_moment_proxy, vix_to_var30)
from src.regressions import lead_lag_frame
from src.utils import newey_west_lags


# ---------------------------------------------------------------------------
# Transforms
# ---------------------------------------------------------------------------

def test_skew_std_conversion():
    assert skew_to_std(100.0) == 0.0
    assert skew_to_std(130.0) == pytest.approx(-3.0)


def test_var30_conversion():
    assert vix_to_var30(20.0) == pytest.approx(0.04 * 30 / 365)


def test_m3_proxy():
    # skew_std = -3, var30 = 0.04  ->  -3 * 0.04^1.5 = -3 * 0.008 = -0.024
    assert third_moment_proxy(-3.0, 0.04) == pytest.approx(-0.024)


def test_newey_west_lag_rule():
    assert newey_west_lags(100) == 4                     # floor(4 * 1^(2/9))
    assert newey_west_lags(440) == math.floor(4 * 4.4 ** (2 / 9)) == 5
    assert newey_west_lags(440, 12) == 12                # integer override from config


# ---------------------------------------------------------------------------
# Monthly aggregation
# ---------------------------------------------------------------------------

def _daily(values: dict) -> pd.Series:
    return pd.Series(list(values.values()), index=pd.to_datetime(list(values.keys())))


def test_monthly_mean_and_partial_month_dropped():
    daily = _daily({
        "2024-01-02": 10.0, "2024-01-15": 20.0, "2024-01-16": np.nan, "2024-01-31": 30.0,  # mean 20
        "2024-02-01": 1.0, "2024-02-29": 3.0,                                              # mean 2
        "2024-03-01": 100.0, "2024-03-15": 200.0,  # March 2024 ends on Fri 29th -> partial
    })
    monthly = daily_to_monthly(daily, "mean")
    assert list(monthly.index.astype(str)) == ["2024-01", "2024-02"]
    assert monthly["2024-01"] == pytest.approx(20.0)     # the NaN day is ignored
    assert monthly["2024-02"] == pytest.approx(2.0)


def test_end_of_month_aggregation():
    daily = _daily({"2024-01-02": 10.0, "2024-01-31": 30.0, "2024-02-01": 1.0, "2024-02-29": 3.0})
    monthly = daily_to_monthly(daily, "eom")
    assert monthly["2024-01"] == 30.0
    assert monthly["2024-02"] == 3.0


def test_final_month_kept_when_it_reaches_last_weekday():
    # Last weekday of February 2024 is Thursday the 29th.
    assert last_complete_month(_daily({"2024-02-01": 1.0, "2024-02-29": 3.0})) == pd.Period("2024-02", "M")
    assert last_complete_month(_daily({"2024-02-01": 1.0, "2024-02-28": 3.0})) == pd.Period("2024-01", "M")
    # Last weekday of August 2026 is Monday the 31st; data through Friday the 28th are partial.
    assert last_complete_month(_daily({"2026-08-28": 1.0})) == pd.Period("2026-07", "M")


def test_monthly_log_return_uses_month_end_closes():
    close = _daily({"2023-12-15": 90.0, "2023-12-29": 100.0,
                    "2024-01-10": 999.0, "2024-01-31": 110.0,
                    "2024-02-29": 99.0})
    ret = monthly_log_return(close)
    assert ret["2024-01"] == pytest.approx(math.log(110 / 100))
    assert ret["2024-02"] == pytest.approx(math.log(99 / 110))
    assert np.isnan(ret["2023-12"])


# ---------------------------------------------------------------------------
# Differencing
# ---------------------------------------------------------------------------

def _panel(n: int = 6) -> pd.DataFrame:
    idx = pd.period_range("2020-01", periods=n, freq="M", name="month")
    return pd.DataFrame({"baa10y": [1.0, 1.5, 1.2, 2.0, 2.5, 2.4][:n],
                         "vix": [10.0, 12.0, 11.0, 20.0, 18.0, 15.0][:n]}, index=idx)


def test_differences_align_with_levels():
    out = add_differences(_panel())
    assert np.isnan(out.loc["2020-01", "d_baa10y"])
    for t in range(1, len(out)):
        assert out["d_baa10y"].iloc[t] == pytest.approx(out["baa10y"].iloc[t] - out["baa10y"].iloc[t - 1])
    assert out.loc["2020-04", "d_vix"] == pytest.approx(20.0 - 11.0)


def test_differences_refuse_gaps():
    gappy = _panel().drop(pd.Period("2020-03", "M"))
    with pytest.raises(ValueError):
        add_differences(gappy)


# ---------------------------------------------------------------------------
# Lead-lag construction
# ---------------------------------------------------------------------------

def test_lead_lag_frame_has_no_look_ahead():
    # Each value encodes its own month number, so timing can be read off directly.
    idx = pd.period_range("2020-01", periods=8, freq="M", name="month")
    month_no = np.arange(8, dtype=float)
    panel = pd.DataFrame({"y": 100 + month_no, "x": 200 + month_no, "c": 300 + month_no}, index=idx)
    frame = lead_lag_frame(panel, target="y", driver="x", p=3, control="c")

    for t in range(8):
        row = frame.iloc[t]
        # Dependent: next month's value of y.
        if t + 1 < 8:
            assert row["y_lead1"] == 100 + t + 1
        else:
            assert np.isnan(row["y_lead1"])
        # Regressors: months t, t-1, t-2 only.
        for k in range(3):
            expected_x = 200 + t - k if t - k >= 0 else np.nan
            expected_y = 100 + t - k if t - k >= 0 else np.nan
            np.testing.assert_equal(row[f"x_lag{k}"], expected_x)
            np.testing.assert_equal(row[f"y_lag{k}"], expected_y)
        assert row["c"] == 300 + t
        # No regressor carries information from after month t.
        regressors = row.drop("y_lead1").dropna()
        assert all((v % 100) <= t for v in regressors)


def test_lead_lag_frame_requires_contiguous_months():
    idx = pd.PeriodIndex(["2020-01", "2020-02", "2020-04"], freq="M", name="month")
    panel = pd.DataFrame({"y": [1.0, 2.0, 3.0], "x": [1.0, 2.0, 3.0], "c": [1.0, 2.0, 3.0]}, index=idx)
    with pytest.raises(ValueError):
        lead_lag_frame(panel, "y", "x", 1, "c")
