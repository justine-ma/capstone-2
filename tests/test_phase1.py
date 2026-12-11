"""Unit tests for Phase 1: ETF credit-loss measures, weekly alignment, manual exports, level transforms."""

import numpy as np
import pandas as pd
import pytest

from src.data_sources import load_manual_series
from src.phase1 import add_credit_measures, common_start, credit_loss_level, levels_frame


def test_credit_loss_is_minus_excess_log_return_in_percent():
    days = pd.bdate_range("2024-01-01", periods=3)
    bond = pd.Series([100.0, 99.0, 99.0], index=days)       # bond ETF falls 1%, then flat
    tsy = pd.Series([50.0, 50.0, 50.5], index=days)         # Treasury ETF flat, then up 1%
    d = credit_loss_level(bond, tsy).diff()
    assert d.iloc[1] == pytest.approx(-100 * np.log(0.99))  # loss > 0: credit weakened
    assert d.iloc[2] == pytest.approx(100 * np.log(1.01))   # Treasuries outperform: loss > 0
    # Days on which only one ETF trades are dropped
    assert len(credit_loss_level(bond, tsy.iloc[:2])) == 2


def test_add_credit_measures_uses_weekly_sample_days():
    weeks = pd.period_range("2024-01-03", periods=4, freq="W-WED")
    dates = pd.Series(pd.to_datetime(["2024-01-03", "2024-01-10", None, "2024-01-24"]), index=weeks)
    panel = pd.DataFrame({"date": dates})
    daily = pd.Series([1.0, 1.5, 2.0, 9.0, 4.0],
                      index=pd.to_datetime(["2024-01-03", "2024-01-09", "2024-01-10", "2024-01-17", "2024-01-24"]))
    out = add_credit_measures(panel, {"hy_loss": daily})
    assert out["hy_loss"].tolist()[:2] == [1.0, 2.0]          # value on the sample day, not the day before
    assert np.isnan(out["hy_loss"].iloc[2])                   # week without a sample day
    assert out["d_hy_loss"].iloc[1] == pytest.approx(1.0)
    assert out["d_hy_loss"].iloc[2:].isna().all()             # no change across the missing week
    assert common_start(out, ["d_hy_loss"]) == weeks[1]


def test_load_manual_series_reads_bloomberg_style_export(tmp_path):
    path = tmp_path / "bloomberg_LF98TRUU_oas.csv"
    path.write_text("Dates,INDEX_OAS_TSY_BP\n01/03/2024,\"1,012.5\"\n01/02/2024,350\n01/04/2024,#N/A N/A\n\n")
    raw = load_manual_series(path, "hy_oas", "Bloomberg", "LF98TRUU")
    assert raw.data.index.tolist() == list(pd.to_datetime(["2024-01-02", "2024-01-03"]))
    assert raw.data.tolist() == [350.0, 1012.5]
    assert load_manual_series(tmp_path / "missing.csv", "x", "Bloomberg", "X") is None


def test_levels_frame_twelve_month_changes_and_return():
    months = pd.period_range("2020-01", periods=14, freq="M")
    panel = pd.DataFrame({"baa10y": np.arange(14.0), "ret_sp": np.full(14, 0.01)}, index=months)
    d12 = levels_frame(panel, ["baa10y"], "d12")
    assert d12["baa10y"].iloc[:12].isna().all()
    assert d12["baa10y"].iloc[12] == pytest.approx(12.0)
    assert d12["ret12"].iloc[11] == pytest.approx(0.12)       # sum of the 12 monthly log returns to t
    assert levels_frame(panel, ["baa10y"], "level")["baa10y"].iloc[0] == 0.0
    with pytest.raises(ValueError):
        levels_frame(panel.drop(months[5]), ["baa10y"], "d12")
