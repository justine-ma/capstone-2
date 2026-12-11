"""VAR lag selection and pairwise Granger causality tests.

Variable order: credit change, volatility change, downside-risk change, S&P 500 return.
No impulse responses are produced in this version (they depend on the Cholesky ordering).

Each Granger test is reported two ways:
  - statsmodels' VAR F-test (homoskedastic OLS covariance), and
  - a Wald test with Newey-West covariance on the same equation, so that the
    project's "HAC everywhere" rule also holds here. Each VAR equation is OLS on
    the same lagged regressors, so the equation is re-estimated by OLS with HAC
    covariance; the code checks that its coefficients equal the VAR's.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.api import VAR

from src.utils import ols_hac, save_table, wald_test_zero


def var_variables(cfg: dict, downside: str) -> list[str]:
    return [cfg["credit_var"], cfg["volatility_control"], downside, "ret_sp"]


def lagged_design(data: pd.DataFrame, lags: int) -> pd.DataFrame:
    """Columns {var}_L{l} for l = 1..lags, ordered like statsmodels' VAR (by lag, then variable)."""
    cols = {}
    for l in range(1, lags + 1):
        for v in data.columns:
            cols[f"{v}_L{l}"] = data[v].shift(l)
    return pd.DataFrame(cols, index=data.index)


def hac_granger(data: pd.DataFrame, lags: int, caused: str, causing: str, var_params: pd.Series,
                lags_setting="auto") -> dict:
    """HAC Wald test that all lags of `causing` are zero in the `caused` equation."""
    design = lagged_design(data, lags)
    frame = pd.concat([data[[caused]], design], axis=1).dropna()
    regressors = list(design.columns)
    res = ols_hac(frame, caused, regressors, lags_setting)
    if not np.allclose(res.fit.params.values, var_params.values, rtol=1e-8, atol=1e-12):
        raise RuntimeError(f"OLS re-estimate of the {caused} equation does not match the VAR coefficients")
    terms = [f"{causing}_L{l}" for l in range(1, lags + 1)]
    out = wald_test_zero(res, terms)
    out["hac_lags"] = res.hac_lags
    return out


def run_var(panel: pd.DataFrame, cfg: dict, downside: str) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    names = var_variables(cfg, downside)
    data = panel[names].dropna()
    expected = pd.period_range(data.index.min(), data.index.max(), freq="M")
    if not data.index.equals(expected):
        raise ValueError("VAR data must be consecutive months without gaps")

    model = VAR(data.reset_index(drop=True))
    selection = model.select_order(maxlags=cfg["var"]["max_lags"])
    chosen = selection.selected_orders
    ic_table = pd.DataFrame(selection.ics)
    ic_table.index.name = "lags"
    ic_table.columns = [c.upper() for c in ic_table.columns]
    ic_table.insert(0, "system", downside)

    bic_lag, aic_lag = int(chosen["bic"]), int(chosen["aic"])
    lag_used = max(bic_lag, 1)   # Granger tests need at least one lag
    fit = model.fit(lag_used)
    lag_info = {"system": downside, "bic_lag": bic_lag, "aic_lag": aic_lag, "lag_used": lag_used,
                "N": int(fit.nobs), "max_lags": cfg["var"]["max_lags"]}

    data_reset = data.reset_index(drop=True)
    rows = []
    for caused in names:
        for causing in names:
            if caused == causing:
                continue
            f_test = fit.test_causality(caused, [causing], kind="f")
            hac = hac_granger(data_reset, lag_used, caused, causing, fit.params[caused],
                              cfg["newey_west"]["lags"])
            main = {caused, causing} == {cfg["credit_var"], downside}
            rows.append({"system": downside, "causing": causing, "caused": caused, "main_pair": main,
                         "var_lags": lag_used, "F_stat": float(f_test.test_statistic),
                         "F_df": f"({f_test.df[0]}, {f_test.df[1]})", "F_p": float(f_test.pvalue),
                         "hac_wald_chi2": hac["wald_chi2"], "hac_df": hac["df"], "hac_p": hac["p"],
                         "hac_lags": hac["hac_lags"]})
    return pd.DataFrame(rows), lag_info, ic_table


def run(panel: pd.DataFrame, cfg: dict, tables_dir: Path) -> dict:
    granger, lag_rows, ics = [], [], []
    for downside in cfg["downside_risk_vars"]:
        g, info, ic = run_var(panel, cfg, downside)
        granger.append(g)
        lag_rows.append(info)
        ics.append(ic)
    granger = pd.concat(granger, ignore_index=True)
    lag_table = pd.DataFrame(lag_rows)
    ic_table = pd.concat(ics)

    save_table(granger, "granger_all_pairs", tables_dir, index=False)
    save_table(granger[granger["main_pair"]].drop(columns="main_pair"), "granger_main_pairs",
               tables_dir, index=False)
    save_table(lag_table, "var_lag_selection", tables_dir, index=False)
    save_table(ic_table, "var_information_criteria", tables_dir)
    return {"granger": granger, "lag_selection": lag_table, "information_criteria": ic_table}
