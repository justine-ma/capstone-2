"""Checks on the monthly panel written by scripts/run_all.py (skipped if it has not been built yet)."""

import numpy as np
import pandas as pd
import pytest

from src.build_panel import DIFF_VARS, REQUIRED_LEVELS, load_panel
from src.utils import load_config, repo_path

CFG = load_config()
PANEL_PATH = repo_path(CFG, "processed") / "monthly_panel.csv"

pytestmark = pytest.mark.skipif(not PANEL_PATH.exists(),
                                reason="run `python scripts/run_all.py` first to build the panel")


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    return load_panel(PANEL_PATH)


def test_no_duplicate_months(panel):
    assert not panel.index.duplicated().any()


def test_months_are_contiguous_and_match_config(panel):
    expected = pd.period_range(panel.index.min(), panel.index.max(), freq="M")
    assert panel.index.equals(expected)
    assert panel.index.min() == pd.Period(CFG["sample"]["start"], freq="M")
    if CFG["sample"]["end"] != "auto":
        assert panel.index.max() == pd.Period(CFG["sample"]["end"], freq="M")


def test_required_columns_present(panel):
    required = REQUIRED_LEVELS + [f"d_{v}" for v in DIFF_VARS if v not in ("gz_spread", "ebp")]
    if CFG["ebp"]["enabled"]:
        required += ["gz_spread", "ebp", "d_gz_spread", "d_ebp"]
    missing = [c for c in required if c not in panel.columns]
    assert not missing, f"missing columns: {missing}"
    for v in CFG["downside_risk_vars"] + [CFG["credit_var"], CFG["volatility_control"]]:
        assert v in panel.columns


def test_required_levels_have_no_gaps(panel):
    assert not panel[REQUIRED_LEVELS].isna().any().any()


def test_saved_differences_match_levels(panel):
    for v in DIFF_VARS:
        if v in panel.columns:
            np.testing.assert_allclose(panel[f"d_{v}"].iloc[1:], panel[v].diff().iloc[1:], rtol=1e-9, atol=1e-12)
            assert np.isnan(panel[f"d_{v}"].iloc[0])


def test_option_transforms_consistent(panel):
    # With monthly averaging, the mean of a linear transform equals the transform of the mean.
    if CFG["aggregation"] == "mean":
        np.testing.assert_allclose(panel["skew_std"], (100 - panel["skew_index"]) / 10, rtol=1e-9)
    assert (panel["var30"] > 0).all()
    assert set(panel["usrec"].unique()) <= {0, 1}
