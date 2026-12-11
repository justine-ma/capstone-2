"""Contemporaneous (Models A/B/C) and lead-lag regressions, all with Newey-West standard errors.

Every function takes the credit variable and the downside-risk variables from
the config, so a new downside-risk column in the panel needs no code change.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.utils import ols_hac, save_table, stars, wald_test_zero


# ---------------------------------------------------------------------------
# Core contemporaneous regressions
# ---------------------------------------------------------------------------

def model_regressors(model: str, credit: str, vol: str) -> list[str]:
    """Model A: credit + ret_sp.  Model B: A + volatility.  Model C: B + d_term_spread."""
    specs = {
        "A": [credit, "ret_sp"],
        "B": [credit, "ret_sp", vol],
        "C": [credit, "ret_sp", vol, "d_term_spread"],
    }
    return specs[model]


def core_regressions(panel: pd.DataFrame, cfg: dict, credit: str | None = None,
                     models: tuple[str, ...] = ("A", "B", "C")) -> pd.DataFrame:
    """Long table: one row per (dependent variable, model, term)."""
    credit = credit or cfg["credit_var"]
    vol = cfg["volatility_control"]
    rows = []
    for y in cfg["downside_risk_vars"]:
        for model in models:
            res = ols_hac(panel, y, model_regressors(model, credit, vol), cfg["newey_west"]["lags"])
            for term, r in res.table.iterrows():
                rows.append({"dep": y, "model": model, "term": term, "coef": r["coef"], "se_hac": r["se"],
                             "t_hac": r["t"], "p": r["p"], "std_coef": r["std_coef"],
                             "N": res.nobs, "R2": res.r2, "hac_lags": res.hac_lags})
    return pd.DataFrame(rows)


def wide_regression_table(long: pd.DataFrame) -> pd.DataFrame:
    """Display table: dependent variables as panels, models as columns.

    For each regressor: coefficient (with significance stars), HAC t-stat,
    p-value, and standardized coefficient. Then N, R-squared, HAC lags.
    """
    models = sorted(long["model"].unique())
    records = []   # (dependent, row label, one formatted cell per model)

    def cells(sub: pd.DataFrame, term: str, fmt) -> list[str]:
        out = []
        for m in models:
            r = sub[(sub["model"] == m) & (sub["term"] == term)]
            out.append(fmt(r.iloc[0]) if len(r) else "")
        return out

    for y in long["dep"].unique():
        sub = long[long["dep"] == y]
        terms = [t for t in sub["term"].unique() if t != "const"] + ["const"]
        for term in terms:
            records.append((y, term, cells(sub, term, lambda r: f"{r['coef']:.4g}{stars(r['p'])}")))
            records.append((y, "  t (HAC)", cells(sub, term, lambda r: f"{r['t_hac']:.2f}")))
            records.append((y, "  p-value", cells(sub, term, lambda r: f"{r['p']:.3f}")))
            if term != "const":
                records.append((y, "  std. coef", cells(sub, term, lambda r: f"{r['std_coef']:.3f}")))
        model_rows = [sub[sub["model"] == m].iloc[0] for m in models]
        records.append((y, "N", [f"{r['N']:d}" for r in model_rows]))
        records.append((y, "R-squared", [f"{r['R2']:.3f}" for r in model_rows]))
        records.append((y, "HAC lags", [f"{r['hac_lags']:d}" for r in model_rows]))

    index = pd.MultiIndex.from_tuples([(y, label) for y, label, _ in records], names=["dependent", "row"])
    return pd.DataFrame([vals for _, _, vals in records], index=index,
                        columns=[f"Model {m}" for m in models])


def collinearity(panel: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Correlation between the credit change and the volatility control (common sample)."""
    a, b = cfg["credit_var"], cfg["volatility_control"]
    data = panel[[a, b]].dropna()
    return pd.DataFrame({"var_1": [a], "var_2": [b], "correlation": [data[a].corr(data[b])],
                         "N": [len(data)]})


# ---------------------------------------------------------------------------
# Lead-lag regressions
# ---------------------------------------------------------------------------

def lead_lag_frame(panel: pd.DataFrame, target: str, driver: str, p: int, control: str) -> pd.DataFrame:
    """Regression frame indexed by month t.

    Columns:
      {target}_lead1      target at t+1 (the dependent variable)
      {driver}_lag{k}     driver at t-k, k = 0..p-1
      {target}_lag{k}     target at t-k, k = 0..p-1
      {control}           control at t
    Shifts are positional, so the panel must be one row per consecutive month.
    """
    expected = pd.period_range(panel.index.min(), panel.index.max(), freq="M")
    if not panel.index.equals(expected):
        raise ValueError("lead_lag_frame needs a contiguous monthly panel")
    frame = pd.DataFrame(index=panel.index)
    frame[f"{target}_lead1"] = panel[target].shift(-1)
    for k in range(p):
        frame[f"{driver}_lag{k}"] = panel[driver].shift(k)
    for k in range(p):
        frame[f"{target}_lag{k}"] = panel[target].shift(k)
    frame[control] = panel[control]
    return frame


def lead_lag_regression(panel: pd.DataFrame, target: str, driver: str, p: int, control: str,
                        lags_setting="auto") -> tuple[pd.DataFrame, dict]:
    """target_{t+1} on driver_{t-k}, target_{t-k} (k < p) and control_t.

    Returns the driver coefficients b_k and the HAC Wald test that all b_k = 0.
    """
    frame = lead_lag_frame(panel, target, driver, p, control)
    dep = f"{target}_lead1"
    driver_terms = [f"{driver}_lag{k}" for k in range(p)]
    regressors = driver_terms + [f"{target}_lag{k}" for k in range(p)] + [control]
    res = ols_hac(frame, dep, regressors, lags_setting)
    coefs = res.table.loc[driver_terms].reset_index()
    wald = wald_test_zero(res, driver_terms)
    wald.update({"N": res.nobs, "R2": res.r2, "hac_lags": res.hac_lags})
    return coefs, wald


def lead_lag_regressions(panel: pd.DataFrame, cfg: dict, credit: str | None = None
                         ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Both directions, for each downside-risk variable and each p in the config."""
    credit = credit or cfg["credit_var"]
    control = cfg["volatility_control"]
    lags = cfg["newey_west"]["lags"]
    coef_rows, wald_rows = [], []
    for p in cfg["lead_lag"]["p"]:
        for y in cfg["downside_risk_vars"]:
            for direction, target, driver in ((f"{credit} -> {y}", y, credit),
                                              (f"{y} -> {credit}", credit, y)):
                coefs, wald = lead_lag_regression(panel, target, driver, p, control, lags)
                for _, r in coefs.iterrows():
                    coef_rows.append({"direction": direction, "lags": p, "dep": f"{target}(t+1)",
                                      "term": r["term"], "coef": r["coef"], "t_hac": r["t"],
                                      "p_value": r["p"], "std_coef": r["std_coef"]})
                wald_rows.append({"direction": direction, "lags": p, "dep": f"{target}(t+1)",
                                  "wald_chi2": wald["wald_chi2"], "df": wald["df"], "p_value": wald["p"],
                                  "N": wald["N"], "R2": wald["R2"], "hac_lags": wald["hac_lags"]})
    return pd.DataFrame(coef_rows), pd.DataFrame(wald_rows)


# ---------------------------------------------------------------------------
# Robustness
# ---------------------------------------------------------------------------

def credit_coefficients(long: pd.DataFrame, credit: str, variant: str) -> pd.DataFrame:
    """The credit-measure rows of a core-regression long table, labelled with the variant."""
    out = long[long["term"] == credit].copy()
    out.insert(0, "variant", variant)
    return out


def robustness(panel: pd.DataFrame, eom_panel: pd.DataFrame | None, cfg: dict,
               main_label: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Core regressions and lead-lag Wald tests under the configured variations.

    - Subsamples of the main panel (leads and lags built inside each subsample).
    - End-of-month aggregation (eom_panel).
    - GZ spread and EBP replacing d_baa10y in Models A/B.
    """
    rb = cfg["robustness"]
    core_rows, wald_rows = [], []

    def add(variant: str, data: pd.DataFrame, credit: str, models=("A", "B", "C"), lead_lag=True):
        long = core_regressions(data, cfg, credit=credit, models=models)
        core_rows.append(credit_coefficients(long, credit, variant))
        if lead_lag:
            _, wald = lead_lag_regressions(data, cfg, credit=credit)
            wald.insert(0, "variant", variant)
            wald_rows.append(wald)

    add(f"main ({main_label})", panel, cfg["credit_var"])
    for sub in rb["subsamples"]:
        start = pd.Period(sub["start"], freq="M")
        end = pd.Period(sub["end"], freq="M") if sub["end"] else panel.index.max()
        add(f"subsample {sub['name']}", panel.loc[start:end], cfg["credit_var"])
    if rb["end_of_month"] and eom_panel is not None:
        add("end-of-month aggregation", eom_panel, cfg["credit_var"])
    if rb["ebp_credit_measures"] and cfg["ebp"]["enabled"]:
        for credit in ("d_gz_spread", "d_ebp"):
            add(f"credit measure {credit}", panel, credit, models=("A", "B"), lead_lag=False)

    return pd.concat(core_rows, ignore_index=True), pd.concat(wald_rows, ignore_index=True)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def run(panel: pd.DataFrame, eom_panel: pd.DataFrame | None, cfg: dict, tables_dir: Path,
        main_label: str) -> dict:
    core_long = core_regressions(panel, cfg)
    core_wide = wide_regression_table(core_long)
    save_table(core_long, "core_regressions_long", tables_dir, index=False)
    save_table(core_wide, "core_regressions", tables_dir)
    coll = collinearity(panel, cfg)
    save_table(coll, "collinearity_credit_vs_var30", tables_dir, index=False, floatfmt=".3f")

    ll_coefs, ll_wald = lead_lag_regressions(panel, cfg)
    save_table(ll_coefs, "lead_lag_coefficients", tables_dir, index=False)
    save_table(ll_wald, "lead_lag_wald", tables_dir, index=False)

    out = {"core_long": core_long, "core_wide": core_wide, "collinearity": coll,
           "lead_lag_coefs": ll_coefs, "lead_lag_wald": ll_wald}

    if cfg["robustness"]["run"]:
        rob_core, rob_wald = robustness(panel, eom_panel, cfg, main_label)
        save_table(rob_core, "robustness_core_credit_coefficients", tables_dir, index=False)
        save_table(rob_wald, "robustness_lead_lag_wald", tables_dir, index=False)
        out.update({"robustness_core": rob_core, "robustness_wald": rob_wald})
    return out
