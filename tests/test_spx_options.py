"""Put-skew construction from end-of-day SPX option rows (src/spx_options.py)."""

import numpy as np
import pandas as pd
import pytest

from src.spx_options import (constant_maturity, eligible_puts, expiry_ivs, interpolate_total_variance,
                             iv_at_delta)


def smile_rows(day: str, expiry: str, years: float, slope: float, atm: float) -> pd.DataFrame:
    """Puts with volatility linear in delta: `atm` at delta -0.5, plus `slope` per unit of delta above
    -0.5 (slope > 0: the out-of-the-money put wing is above the at-the-money volatility)."""
    deltas = np.round(np.arange(-0.9, -0.05, 0.05), 4)
    return pd.DataFrame({"tradingDate": pd.Timestamp(day), "okey_date": pd.Timestamp(expiry), "okey_cp": "Put",
                         "years": years, "de": deltas, "srVol": atm + slope * (deltas + 0.5),
                         "error": 0})


def test_iv_at_delta_interpolates_and_requires_span():
    d, v = np.array([-0.6, -0.4, -0.2]), np.array([0.10, 0.12, 0.14])
    assert iv_at_delta(d, v, -0.3) == pytest.approx(0.13)
    assert np.isnan(iv_at_delta(d, v, -0.1))
    # equal deltas are averaged before interpolating
    assert iv_at_delta(np.array([-0.6, -0.4, -0.4, -0.2]), np.array([0.1, 0.11, 0.13, 0.14]), -0.4) \
        == pytest.approx(0.12)


def test_total_variance_interpolation():
    flat = interpolate_total_variance(np.array([20, 50]) / 365, np.array([0.2, 0.2]), 30 / 365)
    assert flat == pytest.approx(0.2)
    t, v = np.array([10, 40]) / 365, np.array([0.1, 0.2])
    w = 0.1 ** 2 * t[0] + (0.2 ** 2 * t[1] - 0.1 ** 2 * t[0]) * (30 / 365 - t[0]) / (t[1] - t[0])
    assert interpolate_total_variance(t, v, 30 / 365) == pytest.approx(np.sqrt(w / (30 / 365)))


def test_eligible_puts_filters():
    rows = smile_rows("2020-01-02", "2020-01-17", 15 / 365, slope=0.1, atm=0.15)
    rows.loc[0, "error"] = 1
    rows.loc[1, "srVol"] = 0.0
    short = smile_rows("2020-01-02", "2020-01-06", 4 / 365, slope=0.1, atm=0.15)   # 4 days: too short
    calls = rows.assign(okey_cp="Call")
    out = eligible_puts(pd.concat([rows, short, calls]), min_days=7)
    assert len(out) == len(rows) - 2
    assert (out["okey_date"] == pd.Timestamp("2020-01-17")).all()


def test_put_skew_from_two_expirations():
    # The 25-delta put is 2.5 vol points above the 50-delta put in both expirations, so the 30-day
    # put skew is 2.5.
    a = smile_rows("2020-01-02", "2020-01-17", 15 / 365, slope=0.1, atm=0.15)
    b = smile_rows("2020-01-02", "2020-02-21", 50 / 365, slope=0.1, atm=0.15)
    ivs = expiry_ivs(pd.concat([a, b]), put_delta=-0.25, atm_delta=-0.5)
    assert ivs["iv_put"].to_numpy() == pytest.approx([0.175, 0.175])
    out = constant_maturity(ivs, target_days=30)
    assert out["put_skew"].iloc[0] == pytest.approx(2.5)
    assert (out["near_days"].iloc[0], out["far_days"].iloc[0]) == (15, 50)


def test_inverted_expiration_dropped():
    good = smile_rows("2020-01-02", "2020-01-17", 15 / 365, slope=0.1, atm=0.15)
    bad = smile_rows("2020-01-02", "2020-02-21", 50 / 365, slope=-0.1, atm=0.15)   # put wing below ATM
    ivs = expiry_ivs(pd.concat([good, bad]), put_delta=-0.25, atm_delta=-0.5)
    assert list(ivs["expiry"]) == [pd.Timestamp("2020-01-17")]
    assert constant_maturity(ivs, target_days=30).empty            # one expiration: no 30-day value


def test_extrapolates_when_both_expirations_beyond_target():
    a = smile_rows("2020-01-02", "2020-02-07", 36 / 365, slope=0.1, atm=0.15)
    b = smile_rows("2020-01-02", "2020-03-06", 64 / 365, slope=0.1, atm=0.15)
    out = constant_maturity(expiry_ivs(pd.concat([a, b]), -0.25, -0.5), target_days=30)
    assert out["near_days"].iloc[0] == 36
    assert out["iv_atm"].iloc[0] == pytest.approx(0.15)
