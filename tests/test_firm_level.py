"""Firm-level strand (src/firm_level.py): fixed effects, clustered errors, equity measures, bond filters."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from src.firm_level import (bond_firm_months, cluster_cov, demean, equity_measures, fe_regression,
                             treasury_at)

CFG = {"firm_level": {"bonds": {"maturity_years": [1, 30]}}}


def panel(n_firms=60, n_months=40, seed=0):
    rng = np.random.default_rng(seed)
    firm = np.repeat(np.arange(n_firms), n_months)
    month = np.tile(pd.period_range("2010-01", periods=n_months, freq="M"), n_firms)
    month_code = np.tile(np.arange(n_months), n_firms)
    x1, x2 = rng.normal(size=len(firm)), rng.normal(size=len(firm))
    a_firm, a_month = rng.normal(size=n_firms) * 3, rng.normal(size=n_months) * 2
    y = 2.0 * x1 - 0.5 * x2 + a_firm[firm] + a_month[month_code] + rng.normal(size=len(firm))
    return pd.DataFrame({"permno": firm, "month": month, "x1": x1, "x2": x2, "y": y})


def test_demean_two_way_matches_dummy_regression():
    d = panel()
    codes = [pd.factorize(d["month"])[0], d["permno"].to_numpy()]
    Z = demean(d[["y", "x1", "x2"]].to_numpy(), codes)
    beta = np.linalg.lstsq(Z[:, 1:], Z[:, 0], rcond=None)[0]
    dummies = pd.get_dummies(d[["permno", "month"]].astype(str), drop_first=True, dtype=float)
    full = sm.OLS(d["y"], sm.add_constant(pd.concat([d[["x1", "x2"]], dummies], axis=1))).fit()
    assert beta == pytest.approx(full.params[["x1", "x2"]].to_numpy(), abs=1e-8)


def test_one_way_cluster_matches_statsmodels_and_two_way_reduces_to_it():
    d = panel()
    X = sm.add_constant(d[["x1", "x2"]]).to_numpy()
    fit = sm.OLS(d["y"].to_numpy(), X).fit(cov_type="cluster", cov_kwds={"groups": d["permno"].to_numpy()})
    V, G = cluster_cov(X, fit.resid, [d["permno"].to_numpy()])
    assert np.sqrt(np.diag(V)) == pytest.approx(fit.bse, rel=1e-10)
    assert G == 60
    # a second dimension with one observation per cluster adds V_B and subtracts the same V_AB
    V2, _ = cluster_cov(X, fit.resid, [d["permno"].to_numpy(), np.arange(len(d))])
    assert V2 == pytest.approx(V, rel=1e-10)


def test_fe_regression_recovers_coefficients_and_standardizes():
    d = panel(n_firms=200, n_months=60, seed=1)
    r = fe_regression(d, "y", ["x1", "x2"], fe=("month", "permno"))
    c = r["coefs"]
    assert c.loc["x1", "coef"] == pytest.approx(2.0, abs=0.05)
    assert c.loc["x2", "coef"] == pytest.approx(-0.5, abs=0.05)
    assert c.loc["x1", "std_coef"] == pytest.approx(c.loc["x1", "coef"] * d["x1"].std() / d["y"].std())
    assert r["min_clusters"] == 60 and r["n"] == len(d)


def test_fe_regression_drops_absorbed_dummies():
    d = panel()
    d["grade"] = np.where(d["permno"] < 30, "A", "B")     # constant within firm: absorbed by firm FE
    r = fe_regression(d, "y", ["x1"], categorical="grade", fe=("month", "permno"))
    assert list(r["coefs"].index) == ["x1"]


def test_equity_measures_at_month_end():
    rng = np.random.default_rng(2)
    days = pd.bdate_range("2019-01-01", "2020-06-30")
    ret = rng.standard_t(4, size=len(days)) * 0.01
    daily = pd.DataFrame({"permno": 1, "dlycaldt": days, "dlyret": ret, "siccd": 2000})
    eq = {"window_days": 126, "min_obs": 100, "ret12_days": 252, "ret12_min_obs": 200}
    out = equity_measures(daily, eq).set_index("month")
    i = days.get_loc(days[days.to_period("M") == pd.Period("2020-03")][-1])
    w = pd.Series(ret[i - 125:i + 1])
    row = out.loc[pd.Period("2020-03")]
    assert row["vol"] == pytest.approx(w.std() * np.sqrt(252) * 100)
    assert row["skew"] == pytest.approx(w.skew())
    assert row["ret12"] == pytest.approx((np.prod(1 + ret[i - 251:i + 1]) - 1) * 100)
    # too few observations in the first months
    assert np.isnan(out.loc[pd.Period("2019-03"), "vol"])


def test_bond_firm_months_filters_weights_and_links():
    me = pd.Timestamp("2015-06-30")
    bonds = pd.DataFrame({
        "date": me, "cusip": ["A1", "A2", "A3", "A4", "A5", "B1", "C1"],
        "conv": [0, 0, 1, 0, 0, 0, 0], "tmt": [5, 10, 5, 0.5, 5, 5, 5],
        "amount_outstanding": [100, 300, 100, 100, 100, np.nan, 100], "offering_amt": [0, 0, 0, 0, 0, 50, 0],
        "rating_num": [8, np.nan, 8, 8, 8, 12, 9], "rating_cat": "x",
        "yield": [0.030, 0.040, 0.07, 0.07, 0.07, 0.05, 0.06],
        "default_date": [pd.NaT, pd.NaT, pd.NaT, pd.NaT, pd.Timestamp("2015-01-01"), pd.NaT, pd.NaT]})
    early, late = pd.Timestamp("2000-01-01"), pd.Timestamp("2030-01-01")
    link = pd.DataFrame({
        "cusip": ["A1", "A2", "A3", "A4", "A5", "B1", "C1", "C1"],
        "permno": [1, 1, 1, 1, 1, 2, 3, 4],
        "link_startdt": early, "link_enddt": [late] * 5 + [pd.Timestamp("2016-01-01"), late, late]})
    curve = pd.DataFrame({1.0: [2.0], 30.0: [2.0]}, index=pd.PeriodIndex(["2015-06"], freq="M"))  # flat 2%
    out, steps = bond_firm_months(bonds, link, CFG, curve)
    out = out.set_index("permno")
    # A3 convertible, A4 under 1 year, A5 defaulted; C1 linked to two firms -> dropped
    assert list(out.index) == [1, 2]
    assert out.loc[1, "spread"] == pytest.approx((100 * 100 + 300 * 200) / 400)
    assert out.loc[1, "n_bonds"] == 2
    assert out.loc[1, "rating"] == "8"               # the unrated bond is left out of the rating average
    assert out.loc[2, "spread"] == pytest.approx(300)  # weight falls back to offering_amt
    assert [s["rows"] for s in steps] == [7, 6, 5, 4, 3, 3]


def test_treasury_at_interpolates_within_each_month_and_is_flat_outside():
    curve = pd.DataFrame({2.0: [1.0, 3.0], 10.0: [3.0, np.nan], 20.0: [4.0, 5.0]},
                         index=pd.PeriodIndex(["2005-01", "2005-02"], freq="M"))
    mat = pd.Series([6.0, 1.0, 25.0, 10.0])
    month = pd.Series(pd.PeriodIndex(["2005-01", "2005-01", "2005-01", "2005-02"], freq="M"))
    out = treasury_at(mat, month, curve)
    # 2005-02 has no 10-year value: interpolate between 2 and 20 years
    assert out.tolist() == pytest.approx([2.0, 1.0, 4.0, 3.0 + 2.0 * 8 / 18])
