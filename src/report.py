"""Writes reports/results_summary.md from the in-memory results of run_all.py.

The text states signs, magnitudes and significance only; it does not interpret.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd

from src.data_sources import RawSeries
from src.utils import sample_label, stars, to_markdown

SIGN_CONVENTIONS = """\
- **Weaker credit** means `d_baa10y > 0` (the Baa-Treasury spread widens).
- **More downside skew** means `d_skew_std < 0` and `d_m3_proxy < 0` (more negative skewness / third moment).
- `skew_std = (100 - SKEW) / 10` is typically negative; more negative means more left-skewed.
- `var30 = (VIX/100)^2 * 30/365` is the 30-day risk-neutral variance.
- `m3_proxy = skew_std * var30^(3/2)` is an **approximation** of the unstandardized third moment:
  SKEW and VIX use different strike ranges and methodology, so the product is not an exact third moment.
- `skew_std`, `var30` and `m3_proxy` are computed from daily values before monthly aggregation.
"""


def _p(p: float, name: str = "p") -> str:
    return f"{name} < 0.001" if p < 0.001 else f"{name} = {p:.3f}"


def _sig(p: float, alpha: float) -> str:
    return f"significant at the {alpha:.0%} level" if p < alpha else f"not significant at the {alpha:.0%} level"


def _sign(x: float) -> str:
    return "positive" if x > 0 else "negative" if x < 0 else "zero"


def _rel(path: Path, reports_dir: Path) -> str:
    return path.relative_to(reports_dir).as_posix()


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------

def data_section(raw: dict[str, RawSeries], panel: pd.DataFrame, agg_label: str) -> str:
    rows = [{"Variable(s)": r.name, "Source": r.source, "Identifier": r.identifier, "URL": r.url,
             "Raw file": f"data/raw/{r.path.name}", "Downloaded": r.download_date}
            for r in raw.values()]
    n_changes = int(panel["d_baa10y"].notna().sum())
    return (
        "## Data and sample\n\n"
        f"- Sample: **{sample_label(panel.index)}** ({len(panel)} months in levels, {n_changes} in changes).\n"
        f"- Main panel aggregation of daily series: **{agg_label}**.\n"
        "- Data-quality tables: [data_quality](tables/data_quality.md), "
        "[VIX/SKEW date alignment](tables/vix_skew_alignment.md).\n\n"
        + to_markdown(pd.DataFrame(rows), index=False) + "\n"
    )


def core_section(reg: dict, cfg: dict, alpha: float) -> str:
    credit = cfg["credit_var"]
    long = reg["core_long"]
    lines = ["## 1. Core contemporaneous regressions\n",
             "Model A: `y = a + b*d_baa10y + d*ret_sp`. Model B adds `d_var30`. Model C adds `d_term_spread`. "
             "Newey-West standard errors. Standardized coefficient = coefficient with all variables z-scored.\n"]
    for y in cfg["downside_risk_vars"]:
        sub = long[(long["dep"] == y) & (long["term"] == credit)].set_index("model")
        a, b = sub.loc["A"], sub.loc["B"]
        text = (f"- **{y}**: in Model A the coefficient on `{credit}` is {a['coef']:.4g} "
                f"({_sign(a['coef'])}; HAC t = {a['t_hac']:.2f}, {_p(a['p'])}, {_sig(a['p'], alpha)}; "
                f"standardized {a['std_coef']:.3f}; R² = {a['R2']:.3f}). "
                f"Adding `{cfg['volatility_control']}` (Model B) gives {b['coef']:.4g} "
                f"({_sign(b['coef'])}; t = {b['t_hac']:.2f}, {_p(b['p'])}, {_sig(b['p'], alpha)}; "
                f"standardized {b['std_coef']:.3f}; R² = {b['R2']:.3f}).")
        if (a["coef"] > 0) != (b["coef"] > 0):
            text += " The sign of the credit coefficient changes between Model A and Model B."
        else:
            text += f" The Model B coefficient is {b['coef'] / a['coef']:.0%} of the Model A coefficient."
        if "C" in sub.index:
            c = sub.loc["C"]
            text += (f" Model C (adding `d_term_spread`): {c['coef']:.4g} (t = {c['t_hac']:.2f}, "
                     f"{_p(c['p'])}).")
        lines.append(text)
    coll = reg["collinearity"].iloc[0]
    lines.append(f"- Correlation between `{coll['var_1']}` and `{coll['var_2']}`: "
                 f"**{coll['correlation']:.3f}** (N = {coll['N']}).\n")
    lines.append("Stars: \\* p < 0.10, \\*\\* p < 0.05, \\*\\*\\* p < 0.01.\n")
    lines.append(to_markdown(reg["core_wide"]))
    lines.append("Full precision: [tables/core_regressions_long.csv](tables/core_regressions_long.csv).\n")
    return "\n".join(lines) + "\n"


def standardization_section(desc: dict, alpha: float, fig: Path, reports_dir: Path) -> str:
    lines = ["## 2. Standardization check\n",
             "Regression of each downside-risk change on `d_vix` (HAC).\n"]
    for y, r in desc["standardization_check"].iterrows():
        lines.append(f"- `{y}` on `d_vix`: slope {r['coef']:.4g} ({_sign(r['coef'])}; HAC t = {r['t_hac']:.2f}, "
                     f"{_p(r['p'])}, {_sig(r['p'], alpha)}; R² = {r['R2']:.3f}; N = {r['N']}).")
    lines.append(f"\n![Standardization check]({_rel(fig, reports_dir)})\n")
    return "\n".join(lines) + "\n"


def lead_lag_section(reg: dict, alpha: float) -> str:
    wald = reg["lead_lag_wald"]
    lines = ["## 3. Lead-lag regressions\n",
             "`target(t+1)` on `driver(t-k)` and `target(t-k)` for k = 0..p-1 (column `lags` = p), plus `d_var30(t)`. "
             "Joint HAC Wald test that all driver coefficients b_k = 0.\n"]
    for _, r in wald.iterrows():
        lines.append(f"- {r['direction']}, lags p = {r['lags']}: chi2({r['df']}) = {r['wald_chi2']:.2f}, "
                     f"{_p(r['p_value'], 'p-value')} ({_sig(r['p_value'], alpha)}); N = {r['N']}.")
    lines.append("")
    lines.append(to_markdown(wald, index=False, floatfmt=".3f"))
    lines.append("Individual b_k coefficients: [tables/lead_lag_coefficients.md](tables/lead_lag_coefficients.md).\n")
    return "\n".join(lines) + "\n"


def var_section(var: dict, alpha: float) -> str:
    lag = var["lag_selection"]
    main = var["granger"][var["granger"]["main_pair"]].drop(columns="main_pair")
    lines = ["## 4. VAR and Granger causality\n",
             "Variables in order: `d_baa10y`, `d_var30`, downside-risk measure, `ret_sp`. Lag order by BIC "
             "(max 6); AIC shown for reference. Granger tests are reported with the standard VAR F-test and "
             "with a HAC Wald test on the same equation. The F-test is statsmodels' `test_causality`, whose "
             "denominator degrees of freedom are counted over the whole system (all equations). "
             "No impulse responses are produced.\n"]
    for _, r in lag.iterrows():
        note = "" if r["bic_lag"] == r["lag_used"] else f" (BIC chose {r['bic_lag']}; 1 lag used so Granger tests are defined)"
        lines.append(f"- System with `{r['system']}`: BIC selects {r['bic_lag']} lag(s), AIC selects "
                     f"{r['aic_lag']}; VAR estimated with {r['lag_used']} lag(s){note}, N = {r['N']}.")
    lines.append("")
    for _, r in main.iterrows():
        lines.append(f"- `{r['causing']}` → `{r['caused']}` ({r['var_lags']} lag(s)): F = {r['F_stat']:.2f}, "
                     f"{_p(r['F_p'])} ({_sig(r['F_p'], alpha)}); HAC chi2({r['hac_df']}) = "
                     f"{r['hac_wald_chi2']:.2f}, {_p(r['hac_p'])} ({_sig(r['hac_p'], alpha)}).")
    lines.append("")
    lines.append(to_markdown(main, index=False, floatfmt=".3f"))
    lines.append("All pairs: [tables/granger_all_pairs.md](tables/granger_all_pairs.md). "
                 "Information criteria by lag: [tables/var_information_criteria.md](tables/var_information_criteria.md).\n")
    return "\n".join(lines) + "\n"


def episodes_section(epi: dict, cfg: dict, fig: Path, reports_dir: Path) -> str:
    table = epi["episodes"]
    peak_var = cfg["episodes"]["peak_variable"]
    to_peak = table.pivot_table(index=["episode", "pre_month", "peak_month"], columns="variable",
                                values="change_pre_to_peak", sort=False)[cfg["episodes"]["variables"]]
    to_end = table.pivot_table(index=["episode", "pre_month", "window"], columns="variable",
                               values="change_pre_to_end", sort=False)[cfg["episodes"]["variables"]]
    return (
        "## 5. Stress episodes\n\n"
        f"Changes from the month before each window to the peak-stress month (the month of maximum "
        f"`{peak_var}` inside the window) and to the last month of the window.\n\n"
        "**Change from pre-window month to peak-stress month**\n\n"
        + to_markdown(to_peak, floatfmt=".4g") +
        "\n**Change from pre-window month to window end**\n\n"
        + to_markdown(to_end, floatfmt=".4g") +
        f"\nLevels in each month: [tables/episodes.md](tables/episodes.md).\n\n"
        f"![Stress episodes]({_rel(fig, reports_dir)})\n\n"
    )


def robustness_section(reg: dict, cfg: dict, alpha: float) -> str:
    if "robustness_core" not in reg:
        return "## 6. Robustness\n\nRobustness runs are switched off in config.yaml.\n\n"
    core = reg["robustness_core"].copy()
    core["cell"] = [f"{c:.3g}{stars(p)} (t={t:.2f})" for c, p, t in zip(core["coef"], core["p"], core["t_hac"])]
    core["column"] = core["dep"] + " " + core["model"]
    core_wide = core.pivot_table(index="variant", columns="column", values="cell", aggfunc="first", sort=False)
    n_obs = core.groupby("variant", sort=False)["N"].first()
    core_wide.insert(0, "N", n_obs)

    wald = reg["robustness_wald"].copy()
    wald["column"] = wald["direction"] + ", lags=" + wald["lags"].astype(str)
    wald_wide = wald.pivot_table(index="variant", columns="column", values="p_value", sort=False)

    lines = ["## 6. Robustness\n",
             "Coefficient on the credit measure (the `d_baa10y` row, or the replacement credit measure) "
             "in each core model. HAC t-statistics in parentheses.\n",
             to_markdown(core_wide),
             "\nLead-lag joint Wald test p-values by variant:\n",
             to_markdown(wald_wide, floatfmt=".3f")]
    sig = core[core["p"] < alpha]
    lines.append(f"\nCredit coefficients with p < {alpha}: "
                 + ("; ".join(f"{r['variant']} / {r['dep']} Model {r['model']} ({_sign(r['coef'])})"
                              for _, r in sig.iterrows()) or "none") + ".\n")
    lines.append("Full tables: [tables/robustness_core_credit_coefficients.md](tables/robustness_core_credit_coefficients.md), "
                 "[tables/robustness_lead_lag_wald.md](tables/robustness_lead_lag_wald.md).\n")
    return "\n".join(lines) + "\n"


def descriptives_section(desc: dict, alpha: float, reports_dir: Path) -> str:
    pers = desc["persistence"]
    levels = pers.loc["level"]
    changes = pers.loc["change"]
    nonstat = [f"`{v}` (ADF {_p(p)})" for v, p in levels["adf_p"].items() if p >= alpha]
    lines = ["## 7. Descriptives and persistence\n",
             f"- Level series with ADF p ≥ {alpha}: " + (", ".join(nonstat) or "none") + ".",
             f"- Largest ADF p-value among change series: {changes['adf_p'].max():.2g}.",
             f"- AR(1) coefficients: levels {levels['ar1'].min():.2f} to {levels['ar1'].max():.2f}; "
             f"changes {changes['ar1'].min():.2f} to {changes['ar1'].max():.2f}.\n",
             to_markdown(pers, floatfmt=".3g"),
             "\nTables: [summary statistics](tables/summary_statistics.md), "
             "[correlations, levels](tables/correlations_levels.md), "
             "[correlations, changes](tables/correlations_changes.md).\n",
             "Figures:\n"]
    for f in desc["figures"]:
        lines.append(f"- [{f.stem}]({_rel(f, reports_dir)})")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def write_results_summary(path: Path, cfg: dict, raw: dict[str, RawSeries], panel: pd.DataFrame,
                          desc: dict, reg: dict, var: dict, epi: dict, agg_label: str) -> None:
    alpha = cfg["thresholds"]["significance"]
    reports_dir = path.parent
    std_fig = next(f for f in desc["figures"] if f.stem == "standardization_check")
    parts = [
        "# Results summary: S&P 500 implied skewness vs. aggregate credit spreads\n\n"
        f"_Auto-generated by `src/report.py` on {dt.date.today().isoformat()} "
        "(`python scripts/run_all.py`). Do not edit by hand; flags and open questions are in "
        "[notes_for_review.md](notes_for_review.md)._\n\n",
        data_section(raw, panel, agg_label),
        "## Sign conventions\n\n" + SIGN_CONVENTIONS + "\n",
        core_section(reg, cfg, alpha),
        standardization_section(desc, alpha, std_fig, reports_dir),
        lead_lag_section(reg, alpha),
        var_section(var, alpha),
        episodes_section(epi, cfg, epi["figures"][0], reports_dir),
        robustness_section(reg, cfg, alpha),
        descriptives_section(desc, alpha, reports_dir),
    ]
    path.write_text("".join(parts))
