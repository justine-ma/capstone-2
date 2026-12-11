"""Weekly analysis: core regressions, local projections, state dependence, structural break,
rolling coefficients, robustness and primary tests (scripts/run_weekly.py).

All regressions are OLS with Newey-West standard errors through `src.utils.ols_hac`.
The credit variable, volatility control and downside-risk measures come from
`config.yaml` (section `weekly`), so a new measure only needs a panel column and a
config entry.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from src.regressions import core_regressions
from src.utils import newey_west_lags, ols_hac
from src.weekly_panel import contiguous

CONTEMPORANEOUS_CONTROLS = ["ret_sp", "rv_week"]   # plus the volatility control


# ---------------------------------------------------------------------------
# Configuration helpers
# ---------------------------------------------------------------------------

def measures(cfg: dict) -> list[str]:
    return list(cfg["weekly"]["downside_risk_vars"])


def expected_sign(cfg: dict, measure: str) -> int:
    return int(cfg["weekly"]["downside_risk_vars"][measure])


def level_of(change: str) -> str:
    """d_skew_std -> skew_std."""
    return change.removeprefix("d_")


def regression_cfg(cfg: dict) -> dict:
    """The keys `src.regressions.core_regressions` reads, taken from the weekly section."""
    w = cfg["weekly"]
    return {"credit_var": w["credit_var"], "volatility_control": w["volatility_control"],
            "downside_risk_vars": measures(cfg), "newey_west": cfg["newey_west"]}


def _by_date(panel: pd.DataFrame, start, end) -> pd.DataFrame:
    """Rows whose sample date lies in [start, end]; end None = through the sample end."""
    mask = panel["date"] >= pd.Timestamp(start)
    if end is not None:
        mask &= panel["date"] <= pd.Timestamp(end)
    return panel[mask]


def _sign_columns(df: pd.DataFrame, cfg: dict, coef_col: str = "coef") -> pd.DataFrame:
    df = df.copy()
    df["expected_sign"] = [expected_sign(cfg, m) for m in df["dep"]]
    df["sign_as_hypothesised"] = np.sign(df[coef_col]) == df["expected_sign"]
    return df


# ---------------------------------------------------------------------------
# Timing diagnostics
# ---------------------------------------------------------------------------

def autocorrelations(panel: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """First-order autocorrelation of each weekly change (pairs with both weeks observed)."""
    rows = [{"variable": c, "ar1": panel[c].autocorr(1), "N": int((panel[c].notna() & panel[c].shift(1).notna()).sum())}
            for c in columns]
    return pd.DataFrame(rows).set_index("variable")


def return_lead_check(panel: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """d_baa10y(t+1) on ret_sp(t) and d_baa10y(t).

    In the monthly panel, ret_sp -> d_baa10y was the largest Granger statistic (F = 62.5),
    which the timing overlap of averaged changes can produce. This is the weekly analogue.
    """
    credit = cfg["weekly"]["credit_var"]
    frame = pd.DataFrame({"lead": panel[credit].shift(-1), "ret_sp": panel["ret_sp"], credit: panel[credit]})
    res = ols_hac(frame, "lead", ["ret_sp", credit], cfg["newey_west"]["lags"])
    out = res.table.loc[["ret_sp", credit], ["coef", "t", "p", "std_coef"]].copy()
    out["N"], out["R2"] = res.nobs, res.r2
    out.index.name = f"regressor (dependent: {credit}(t+1))"
    return out


# ---------------------------------------------------------------------------
# Core contemporaneous regressions (Models A and B)
# ---------------------------------------------------------------------------

def weekly_core(panel: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Models A and B for every measure; the long table of src.regressions.core_regressions."""
    long = core_regressions(panel, regression_cfg(cfg), models=("A", "B"))
    long["expected_sign"] = [expected_sign(cfg, m) for m in long["dep"]]
    return long


def credit_rows(long: pd.DataFrame, cfg: dict, label: str) -> pd.DataFrame:
    credit = cfg["weekly"]["credit_var"]
    out = long[long["term"] == credit].copy()
    out.insert(0, "variant", label)
    out["sign_as_hypothesised"] = np.sign(out["coef"]) == out["expected_sign"]
    return out


# ---------------------------------------------------------------------------
# Local projections
# ---------------------------------------------------------------------------

def lp_frame(panel: pd.DataFrame, response: str, shock: str, h: int, lags: int,
             contemporaneous: list[str], lagged: list[str], post_impact: bool = False) -> pd.DataFrame:
    """Regression frame for one local projection at horizon h (rows = weeks t).

    dep:              response(t+h) - response(t-1)   cumulative response (impulse response at h)
                      response(t+h) - response(t)     if post_impact (movement after week t only)
    {shock}:          the shock variable at t
    {c}_L0:           contemporaneous controls at t
    {v}_L{l}:         lagged variables at t-l, l = 1..lags
    Shifts are positional, so the weekly index must be contiguous.
    """
    if not contiguous(panel.index):
        raise ValueError("lp_frame needs a contiguous weekly panel")
    base = panel[response] if post_impact else panel[response].shift(1)
    frame = pd.DataFrame({"dep": panel[response].shift(-h) - base, shock: panel[shock]}, index=panel.index)
    for c in contemporaneous:
        frame[f"{c}_L0"] = panel[c]
    for v in lagged:
        for l in range(1, lags + 1):
            frame[f"{v}_L{l}"] = panel[v].shift(l)
    return frame


def local_projection(panel: pd.DataFrame, response: str, shock: str, h: int, lags: int,
                     contemporaneous: list[str], lagged: list[str], nw_setting="auto",
                     post_impact: bool = False) -> dict:
    """One local projection. Newey-West lags are at least h + 1, because the dependent
    variables of neighbouring weeks overlap for h > 0 (MA(h) errors under the null)."""
    frame = lp_frame(panel, response, shock, h, lags, contemporaneous, lagged, post_impact)
    regressors = [c for c in frame.columns if c != "dep"]
    used = frame.dropna()
    hac = max(newey_west_lags(len(used), nw_setting), h + 1)
    res = ols_hac(frame, "dep", regressors, hac)
    b = res.table.loc[shock]
    sd_shock = used[shock].std(ddof=1)
    return {"coef": b["coef"], "se": b["se"], "t": b["t"], "p": b["p"],
            "per_sd_shock": b["coef"] * sd_shock, "se_per_sd_shock": b["se"] * sd_shock,
            "sd_shock": sd_shock, "N": res.nobs, "hac_lags": res.hac_lags}


def run_local_projections(panel: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Both directions for every measure: cumulative responses for h = 0..H and
    post-impact responses for h = 1..H.

    credit -> measure: response = measure level, shock = credit change.
    measure -> credit: response = credit level,  shock = measure change.
    Controls in both: ret_sp, rv_week and the volatility control at t; lags 1..L of the
    credit change, the measure change, ret_sp, the volatility control and rv_week.
    """
    w = cfg["weekly"]
    credit, vol = w["credit_var"], w["volatility_control"]
    lp = w["local_projections"]
    contemporaneous = CONTEMPORANEOUS_CONTROLS + [vol]
    rows = []
    for m in measures(cfg):
        lagged = [credit, m, "ret_sp", vol, "rv_week"]
        for direction, response, shock in ((f"{credit} -> {m}", level_of(m), credit),
                                           (f"{m} -> {credit}", level_of(credit), m)):
            for kind, horizons in (("cumulative", range(0, lp["max_horizon_weeks"] + 1)),
                                   ("post_impact", range(1, lp["max_horizon_weeks"] + 1))):
                for h in horizons:
                    r = local_projection(panel, response, shock, h, lp["lags"], contemporaneous, lagged,
                                         cfg["newey_west"]["lags"], post_impact=(kind == "post_impact"))
                    rows.append({"direction": direction, "measure": m, "response": response, "shock": shock,
                                 "kind": kind, "h": h, **r})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Primary tests
# ---------------------------------------------------------------------------

def primary_tests(core_long: pd.DataFrame, lps: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """The three pre-specified families, each with a Holm correction across the measures.

    1. contemporaneous: credit coefficient in the configured model (B);
    2. credit -> measure: post-impact local projection at the configured horizon;
    3. measure -> credit: the same in the other direction.
    """
    w = cfg["weekly"]
    credit, h = w["credit_var"], w["primary"]["lead_horizon_weeks"]
    model = w["primary"]["contemporaneous_model"]
    alpha = cfg["thresholds"]["significance"]

    core = core_long[(core_long["term"] == credit) & (core_long["model"] == model)]
    fam1 = pd.DataFrame({"family": f"1. contemporaneous (Model {model})", "measure": core["dep"],
                         "coef": core["coef"], "t": core["t_hac"], "p": core["p"], "N": core["N"]})
    post = lps[(lps["kind"] == "post_impact") & (lps["h"] == h)]
    fams = [fam1]
    for label, is_forward in ((f"2. {credit} -> measure, post-impact h = {h}", True),
                              (f"3. measure -> {credit}, post-impact h = {h}", False)):
        sub = post[(post["shock"] == credit) == is_forward]
        fams.append(pd.DataFrame({"family": label, "measure": sub["measure"], "coef": sub["coef"],
                                  "t": sub["t"], "p": sub["p"], "N": sub["N"]}))

    out = []
    for fam in fams:
        fam = fam.reset_index(drop=True)
        fam["p_holm"] = multipletests(fam["p"], method="holm")[1]
        fam["significant_holm"] = fam["p_holm"] < alpha
        out.append(fam)
    out = pd.concat(out, ignore_index=True)
    out["expected_sign"] = [expected_sign(cfg, m) if not f.startswith("3.") else np.nan
                            for m, f in zip(out["measure"], out["family"])]
    out["sign_as_hypothesised"] = [bool(np.sign(c) == s) if not np.isnan(s) else None
                                   for c, s in zip(out["coef"], out["expected_sign"])]
    return out


# ---------------------------------------------------------------------------
# State dependence
# ---------------------------------------------------------------------------

def state_dependence(panel: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Model B with the credit coefficient allowed to differ in high-stress weeks.

    y = a + b*credit + b_s*credit*stress + g*stress + ret_sp + vol,  stress(t) = 1 if
    VIX(t-1) >= the configured quantile of VIX(t-1) over the regression sample.
    """
    w = cfg["weekly"]
    credit, vol, q = w["credit_var"], w["volatility_control"], w["state_dependence"]["stress_quantile"]
    rows = []
    for m in measures(cfg):
        df = panel[[m, credit, "ret_sp", vol]].copy()
        df["vix_lag1"] = panel["vix"].shift(1)
        df = df.dropna()
        threshold = df["vix_lag1"].quantile(q)
        df["stress"] = (df["vix_lag1"] >= threshold).astype(float)
        df["credit_x_stress"] = df[credit] * df["stress"]
        res = ols_hac(df, m, [credit, "credit_x_stress", "stress", "ret_sp", vol], cfg["newey_west"]["lags"])
        V = res.fit.cov_params()
        b_calm, b_diff = res.fit.params[credit], res.fit.params["credit_x_stress"]
        se_stress = np.sqrt(V.loc[credit, credit] + V.loc["credit_x_stress", "credit_x_stress"]
                            + 2 * V.loc[credit, "credit_x_stress"])
        t_stress = (b_calm + b_diff) / se_stress
        rows.append({"dep": m, "vix_threshold": threshold, "stress_weeks": int(df["stress"].sum()),
                     "coef_calm": b_calm, "t_calm": res.table.loc[credit, "t"], "p_calm": res.table.loc[credit, "p"],
                     "coef_stress": b_calm + b_diff, "t_stress": t_stress,
                     "p_stress": 2 * stats.norm.sf(abs(t_stress)),
                     "diff": b_diff, "t_diff": res.table.loc["credit_x_stress", "t"],
                     "p_diff": res.table.loc["credit_x_stress", "p"], "N": res.nobs, "hac_lags": res.hac_lags})
    return _sign_columns(pd.DataFrame(rows), cfg, "coef_stress")


# ---------------------------------------------------------------------------
# Structural break and rolling windows
# ---------------------------------------------------------------------------

def break_test(panel: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Model B with every coefficient interacted with a post-period dummy (Chow-type test).

    Pre and post periods are the configured windows; weeks between them (2008) are left out.
    The test is the HAC t-test on credit x post. A measure without data in the pre period
    (VVIX starts in 2007) gets no test.
    """
    w = cfg["weekly"]
    credit, vol, bt = w["credit_var"], w["volatility_control"], w["break_test"]
    base = [credit, "ret_sp", vol]
    pre = _by_date(panel, bt["pre"]["start"], bt["pre"]["end"])
    post = _by_date(panel, bt["post"]["start"], bt["post"]["end"])
    rows = []
    for m in measures(cfg):
        n_pre = int(pre[[m] + base].dropna().shape[0])
        if n_pre < 52:
            rows.append({"dep": m, "N_pre": n_pre, "note": "too few pre-period weeks (measure starts later)"})
            continue
        df = pd.concat([pre.assign(post=0.0), post.assign(post=1.0)])[[m, "post"] + base]
        for x in base:
            df[f"{x}_x_post"] = df[x] * df["post"]
        res = ols_hac(df, m, base + ["post"] + [f"{x}_x_post" for x in base], cfg["newey_west"]["lags"])
        b_pre, b_diff = res.fit.params[credit], res.fit.params[f"{credit}_x_post"]
        rows.append({"dep": m, "N_pre": n_pre, "N_post": int(res.nobs - n_pre),
                     "coef_pre": b_pre, "t_pre": res.table.loc[credit, "t"],
                     "coef_post": b_pre + b_diff, "diff": b_diff,
                     "t_diff": res.table.loc[f"{credit}_x_post", "t"], "p_diff": res.table.loc[f"{credit}_x_post", "p"],
                     "hac_lags": res.hac_lags, "note": ""})
    return pd.DataFrame(rows)


def rolling_coefficients(panel: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Model B credit coefficient over rolling windows of `window_weeks` observations."""
    w = cfg["weekly"]
    credit, vol = w["credit_var"], w["volatility_control"]
    window, step = w["rolling"]["window_weeks"], w["rolling"]["step_weeks"]
    rows = []
    for m in measures(cfg):
        data = panel[["date", m, credit, "ret_sp", vol]].dropna()
        for end in range(window, len(data) + 1, step):
            sub = data.iloc[end - window:end]
            res = ols_hac(sub, m, [credit, "ret_sp", vol], cfg["newey_west"]["lags"])
            b = res.table.loc[credit]
            rows.append({"dep": m, "window_start": sub["date"].iloc[0], "window_end": sub["date"].iloc[-1],
                         "coef": b["coef"], "se": b["se"], "t": b["t"], "std_coef": b["std_coef"]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Robustness
# ---------------------------------------------------------------------------

def robustness(panel: pd.DataFrame, alt_panel: pd.DataFrame | None, cfg: dict) -> pd.DataFrame:
    """Model A and B credit coefficients: main panel, alternative week ending, common VVIX sample."""
    w = cfg["weekly"]
    rob = w["robustness"]
    parts = [credit_rows(weekly_core(panel, cfg), cfg, f"main (weeks ending {w['week_ending']})")]
    if alt_panel is not None:
        parts.append(credit_rows(weekly_core(alt_panel, cfg), cfg, f"weeks ending {rob['alt_week_ending']}"))
    if rob["common_sample"]:
        common = _by_date(panel, w["vvix_start"], None)
        parts.append(credit_rows(weekly_core(common, cfg), cfg, f"common sample from {w['vvix_start'][:4]}"))
    return pd.concat(parts, ignore_index=True)
