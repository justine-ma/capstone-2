"""Figure and reports/results_phase1.md for Phase 1, Strand A (scripts/run_phase1.py).

As in src/report.py, the text states signs, magnitudes and significance only; it does not interpret.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data_sources import RawSeries
from src.phase1 import LABELS
from src.utils import COLORS, apply_plot_style, to_markdown
from src.weekly_figures import LABELS as MEASURE_LABELS

MARKER_SIZE = 8


def _claim_title(claim: str, measure: str, sign: int) -> str:
    rel = "> 0" if sign > 0 else "< 0"
    if claim == "A1":
        return f"A1  equity return(t) → credit(t+1)\nliterature: coefficient {rel}"
    return f"A2  {MEASURE_LABELS[measure].replace(' (x 1e-4)', '')}\nhypothesis: coefficient {rel}"


def claims_figure(claims: pd.DataFrame, credits: list[str], path: Path, sample: str = "common") -> Path:
    """One panel per claim: standardized coefficient and 95% interval for each credit measure.

    Filled marker = verified (expected sign and p below the threshold, Holm-corrected for A2).
    """
    apply_plot_style()
    sub = claims[claims["sample"] == sample]
    panels = list(dict.fromkeys(zip(sub["claim"], sub["measure"])))
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), sharey=True, layout="constrained")
    y = np.arange(len(credits))[::-1]
    for ax, (claim, measure) in zip(axes.flat, panels):
        rows = sub[(sub["claim"] == claim) & (sub["measure"] == measure)].set_index("credit").loc[credits]
        b, half = rows["std_coef"].to_numpy(), 1.96 * rows["se_std_coef"].to_numpy()
        ax.axvline(0, color=COLORS["ink_secondary"], lw=0.8)
        ax.hlines(y, b - half, b + half, color=COLORS["series1"], lw=2)
        filled = rows["verified"].to_numpy()
        ax.plot(b[filled], y[filled], "o", ms=MARKER_SIZE, color=COLORS["series1"],
                mec=COLORS["surface"], mew=1.5, ls="none")
        ax.plot(b[~filled], y[~filled], "o", ms=MARKER_SIZE, mfc=COLORS["surface"],
                mec=COLORS["series1"], mew=2, ls="none")
        ax.set_title(_claim_title(claim, measure, int(rows["expected_sign"].iloc[0])), loc="left", fontsize=13)
        ax.set_yticks(y, [LABELS[c] for c in credits])
        ax.grid(axis="y", visible=False)
    for ax in list(axes.flat)[len(panels):]:
        ax.axis("off")
    last = list(axes.flat)[-1]
    last.text(0, 0.5, "Standardized coefficient, 95% interval (Newey-West).\n"
              "Filled: verified (expected sign, p < 0.05;\nHolm across the four measures for A2).\n"
              "Hollow: not verified.", fontsize=12, color=COLORS["ink_secondary"], va="center")
    fig.suptitle(f"Phase 1, Strand A: weekly tests by credit measure ({sample} sample)",
                 x=0.01, ha="left", fontsize=15)
    fig.savefig(path)
    plt.close(fig)
    return path


def put_skew_series_figure(panel: pd.DataFrame, cfg: dict, path: Path) -> Path:
    """Weekly put skew, the SKEW-based comparison measure and a credit spread, on the put-skew weeks."""
    apply_plot_style()
    cmp = cfg["phase1"]["put_skew"]["comparison_measure"].removeprefix("d_")
    sub = panel.loc[panel["put_skew"].first_valid_index():]
    credit, credit_label = ("hy_oas", "HY OAS (Bloomberg), pp") if "hy_oas" in sub and sub["hy_oas"].notna().any() \
        else ("baa10y", "Baa − 10Y spread, pp")
    rows = [("put_skew", "30-day put skew: 25-delta put minus at-the-money implied volatility (vol points)"),
            (cmp, "skew_std from the Cboe SKEW index, (100 − SKEW)/10 (more negative = more left skew)"),
            (credit, credit_label)]
    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True, layout="constrained")
    for ax, (col, label) in zip(axes, rows):
        ax.plot(sub["date"], sub[col], color=COLORS["series1"], lw=1.2)
        ax.set_title(label, loc="left", fontsize=13)
    axes[-1].set_xlabel("Weekly values on the sample day of each week. Gap in early 2019: no option "
                        "volatilities in the source files.")
    fig.savefig(path)
    plt.close(fig)
    return path


def put_skew_coef_figure(ps: dict, path: Path) -> Path:
    """P1 (weekly) and P2 (monthly, 12-month changes): standardized coefficient and 95% interval for put
    skew and, on the same weeks or months, the SKEW-based comparison measure."""
    apply_plot_style()
    weekly = ps["claims"].copy()
    monthly = ps["levels"][(ps["levels"]["transform"] == "d12") & (ps["levels"]["role"] != "B1")].copy()
    monthly["se_std_coef"] = (monthly["std_coef"] / monthly["t"]).abs()
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), layout="constrained")
    panels = ((axes[0], weekly, "credit", LABELS, "P1 weekly: credit coefficient in Model B"),
              (axes[1], monthly, "credit", LEVEL_LABELS, "P2 monthly, 12-month changes: coefficient on the measure"))
    for ax, df, key, labels, title in panels:
        credits = list(dict.fromkeys(df[key]))
        y = np.arange(len(credits))[::-1]
        for role, offset, color, name in (("put_skew", 0.15, COLORS["series1"], "put skew (claim)"),
                                          ("comparison", -0.15, COLORS["muted"], "skew_std from SKEW (comparison)")):
            r = df[df["role"] == role].set_index(key).loc[credits]
            # skew_std is expected negative: flip its sign so that right = more priced downside risk for both
            sign = r["expected_sign"].to_numpy()
            b, half = sign * r["std_coef"].to_numpy(), 1.96 * r["se_std_coef"].to_numpy()
            ax.hlines(y + offset, b - half, b + half, color=color, lw=2)
            filled = (r["verified"] == True).to_numpy()  # noqa: E712 (object column with None)
            ax.plot(b[filled], (y + offset)[filled], "o", ms=MARKER_SIZE, color=color, mec=COLORS["surface"],
                    mew=1.5, ls="none")
            ax.plot(b[~filled], (y + offset)[~filled], "o", ms=MARKER_SIZE, mfc=COLORS["surface"], mec=color,
                    mew=2, ls="none", label=name)
        ax.axvline(0, color=COLORS["ink_secondary"], lw=0.8)
        ax.set_yticks(y, [labels[c] for c in credits])
        ax.grid(axis="y", visible=False)
        ax.set_title(title, loc="left", fontsize=13)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper right", ncol=2, frameon=False)
    fig.supxlabel("Standardized coefficient × expected sign (right = hypothesis direction), 95% interval "
                  "(Newey-West). Filled = verified.", fontsize=12, color=COLORS["ink_secondary"])
    fig.suptitle("S&P 500 put skew vs the SKEW index, same weeks and months", x=0.01, ha="left", fontsize=15)
    fig.savefig(path)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------

def _cell(row: pd.Series) -> str:
    mark = "verified" if row["verified"] else ("wrong sign" if not row["sign_as_expected"] else "n.s.")
    return f"{row['std_coef']:+.3f} (t {row['t']:.2f}, p {row['p_used']:.3f}) {mark}"


def claims_table(claims: pd.DataFrame, credits: list[str], sample: str) -> pd.DataFrame:
    sub = claims[claims["sample"] == sample]
    out = {}
    for (claim, measure), g in sub.groupby(["claim", "measure"], sort=False):
        g = g.set_index("credit")
        out[(claim, measure)] = {LABELS[c]: _cell(g.loc[c]) for c in credits if c in g.index}
    table = pd.DataFrame(out).T
    table.index = [f"{c} {MEASURE_LABELS.get(m, m)}" for c, m in table.index]
    table.index.name = "claim"
    return table


LEVEL_LABELS = {"baa10y": "Baa − 10Y", "gz_spread": "GZ spread", "ebp": "Excess bond premium",
                "ig_oas": "IG OAS (Bloomberg)", "hy_oas": "HY OAS (Bloomberg)"}


def levels_table(levels: pd.DataFrame, how: str) -> pd.DataFrame:
    sub = levels[levels["transform"] == how]
    out = {}
    for (claim, measure), g in sub.groupby(["claim", "measure"], sort=False):
        g = g.set_index("credit")
        label = MEASURE_LABELS.get(f"d_{measure}", measure)
        out[f"{claim} {label}"] = {LEVEL_LABELS[c]: _cell(g.loc[c]) for c in g.index}
    table = pd.DataFrame(out).T
    table.index.name = "claim"
    return table


def levels_section(levels: pd.DataFrame, cfg: dict) -> str:
    lv = cfg["phase1"]["levels"]
    b1 = levels[levels["claim"] == "B1"]
    spans = b1[["transform", "credit", "first_month", "last_month", "N"]]
    verdict = []
    for (how, credit), g in levels.groupby(["transform", "credit"], sort=False):
        verdict.append({"transform": how, "credit": LEVEL_LABELS[credit],
                        "B1 verified": "yes" if g[g["claim"] == "B1"]["verified"].all() else "no",
                        "B2 verified (of 4)": int(g[g["claim"] == "B2"]["verified"].sum())})
    return (
        "## Strand B: spread levels (monthly)\n\n"
        "Credit level as the dependent variable; regressors are monthly means of daily option measures and "
        "`ret12`, the 12-month S&P 500 log return. Primary: 12-month changes (`d12`); robustness: levels. "
        f"Newey-West with {lv['hac_lags']} lags in both (overlapping changes; persistent levels).\n\n"
        "- **B1** `credit ~ var30 + ret12`: coefficient on implied variance expected positive "
        "(Collin-Dufresne, Goldstein & Martin 2001; Campbell & Taksler 2003).\n"
        "- **B2** `credit ~ X + var30 + ret12` for each weekly downside measure X, signs as in the weekly "
        "analysis, Holm across the four.\n\n"
        + to_markdown(pd.DataFrame(verdict), index=False) + "\n"
        "### 12-month changes: standardized coefficient (t, p used)\n\n"
        + to_markdown(levels_table(levels, "d12")) + "\n"
        "### Levels\n\n"
        + to_markdown(levels_table(levels, "level")) + "\n"
        "Samples of B1 (B2 with VVIX starts in 2007; with 12-month changes, in 2008):\n\n"
        + to_markdown(spans, index=False) + "\n"
        "Full table: [phase1_levels](tables/phase1_levels.md).\n\n"
    )


def _plain_cell(row: pd.Series) -> str:
    """Coefficient cell for rows without a verdict (comparison measure)."""
    if row.get("verified") is None:
        return f"{row['std_coef']:+.3f} (t {row['t']:.2f}, p {row['p']:.3f})"
    return _cell(row)


def put_skew_tables(ps: dict) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    w = ps["claims"]
    weekly = pd.DataFrame({
        "credit measure": [LABELS[c] for c in ps["credits"]],
        "P1 put skew": [_plain_cell(w[(w["role"] == "put_skew") & (w["credit"] == c)].iloc[0]) for c in ps["credits"]],
        "skew_std (comparison)": [_plain_cell(w[(w["role"] == "comparison") & (w["credit"] == c)].iloc[0])
                                  for c in ps["credits"]],
        "weeks": [int(w[(w["role"] == "put_skew") & (w["credit"] == c)]["N"].iloc[0]) for c in ps["credits"]],
    })
    lv, monthly = ps["levels"], {}
    for how in ("d12", "level"):
        sub = lv[lv["transform"] == how]
        credits = list(dict.fromkeys(sub["credit"]))
        cell = {role: [_plain_cell(sub[(sub["role"] == role) & (sub["credit"] == c)].iloc[0]) for c in credits]
                for role in ("B1", "put_skew", "comparison")}
        first = sub[sub["role"] == "put_skew"].set_index("credit")
        monthly[how] = pd.DataFrame({"credit": [LEVEL_LABELS[c] for c in credits],
                                     "B1 var30 (same months)": cell["B1"], "P2 put skew": cell["put_skew"],
                                     "skew_std (comparison)": cell["comparison"],
                                     "months": [f"{first.loc[c, 'first_month']} to {first.loc[c, 'last_month']} "
                                                f"(N = {first.loc[c, 'N']})" for c in credits]})
    return weekly, monthly


def _t_cell(t: float, p: float) -> str:
    return "" if np.isnan(t) else f"{t:+.2f}{' *' if p < 0.05 else ''}"


def robustness_section(ps: dict) -> str:
    rw, rm = ps["robust_weekly"], ps["robust_monthly"]
    weekly = {}
    for (measure, credit), g in rw.groupby(["measure", "credit"], sort=False):
        r = g.iloc[0]
        weekly.setdefault(LABELS[credit], {})[f"{measure}: Model B"] = _t_cell(r["model_B_t"], r["model_B_p"])
        weekly[LABELS[credit]][f"{measure}: credit → measure, h = 4"] = _t_cell(r["credit_to_measure_h4_t"],
                                                                               r["credit_to_measure_h4_p"])
    weekly = pd.DataFrame(weekly).T.loc[:, lambda d: (d != "").any()]
    weekly.index.name = "credit measure"
    monthly = rm.assign(cell=[_t_cell(t, p) for t, p in zip(rm["t"], rm["p"])],
                        credit=rm["credit"].map(LEVEL_LABELS))
    monthly = monthly.pivot_table(index=["transform", "credit"], columns="spec", values="cell", aggfunc="first",
                                  sort=False)[["P2 as specified", "relative skew", "put skew + implied vol control"]]
    return (
        "### Robustness added after the results (not pre-specified)\n\n"
        "Put skew in volatility points rises with the level of volatility (weekly correlation with VIX "
        f"{ps['corr_vix']['put_skew']:.2f}; relative skew, put skew divided by at-the-money volatility: "
        f"{ps['corr_vix']['rel_skew']:.2f}). HAC t-statistics; * = p < 0.05.\n\n"
        "**Weekly** (same weeks as P1; VIX: response only):\n\n" + to_markdown(weekly) + "\n"
        "**Monthly** (same months as P2; coefficient on the skew measure):\n\n" + to_markdown(monthly) + "\n"
        "Tables: [phase1_put_skew_robust_weekly](tables/phase1_put_skew_robust_weekly.md), "
        "[phase1_put_skew_robust_monthly](tables/phase1_put_skew_robust_monthly.md).\n\n"
    )


def put_skew_section(ps: dict, cfg: dict, reports_dir: Path) -> str:
    p = cfg["phase1"]["put_skew"]
    weekly, monthly = put_skew_tables(ps)
    figs = "".join(f"![put skew]({f.relative_to(reports_dir).as_posix()})\n\n" for f in ps["figures"])
    n_p1 = int(ps["claims"].query("role == 'put_skew'")["verified"].eq(True).sum())
    n_p2 = int(ps["levels"].query("role == 'put_skew' and transform == 'd12'")["verified"].eq(True).sum())
    return (
        "## S&P 500 put skew in place of SKEW (claims P1 and P2)\n\n"
        f"`put_skew` = 100 × (implied volatility at put delta {p['put_delta']} − at put delta {p['atm_delta']}), "
        f"{p['target_days']}-day constant maturity, from end-of-day SPX option files (fitted volatilities, "
        f"expirations at least {p['min_days_to_expiry']} days out, linear in total variance across "
        "expirations). Higher = steeper put skew = more priced downside risk. Construction and data-quality "
        "rules: `config.yaml`, `phase1.put_skew`; code: `src/spx_options.py`.\n\n"
        "- **P1** weekly Model B with `d_put_skew` as the dependent variable: credit coefficient expected "
        "positive. One measure, no Holm correction.\n"
        "- **P2** monthly `credit ~ put_skew + var30 + ret12`: coefficient on put skew expected positive; "
        "12-month changes primary, levels robustness.\n"
        "- `skew_std` (from SKEW) is run on the same weeks and months for comparison only (expected sign "
        "negative; no verdict).\n\n"
        f"Weeks with put skew: {ps['first_week'].date()} to {ps['last_week'].date()}. "
        f"P1 verified for {n_p1} of {len(ps['credits'])} credit measures; P2 (12-month changes) for {n_p2} of "
        f"{monthly['d12'].shape[0]} credit levels.\n\n"
        "### P1: weekly, standardized coefficient (t, p)\n\n" + to_markdown(weekly, index=False) + "\n"
        "### P2: monthly 12-month changes, standardized coefficient (t, p)\n\n"
        + to_markdown(monthly["d12"], index=False) + "\n"
        "### P2: monthly levels\n\n" + to_markdown(monthly["level"], index=False) + "\n"
        + figs + robustness_section(ps) +
        "Coverage by year: [phase1_put_skew_coverage](tables/phase1_put_skew_coverage.md). Full tables: "
        "[phase1_put_skew_weekly](tables/phase1_put_skew_weekly.md), "
        "[phase1_put_skew_levels](tables/phase1_put_skew_levels.md); the three weekly primary families "
        "with put skew: [phase1_put_skew_primary](tables/phase1_put_skew_primary.md).\n\n"
    )


def write_phase1_summary(path: Path, cfg: dict, etf_raw: dict[str, RawSeries],
                         oas_raw: dict[str, RawSeries | None], results: dict, fig: Path,
                         tables_dir: Path, levels: pd.DataFrame | None = None,
                         put_skew: dict | None = None) -> None:
    reports_dir = path.parent
    credits, alpha = results["credits"], cfg["thresholds"]["significance"]
    claims = results["claims"]

    src_rows = [{"Series": r.name, "Source": r.source, "Identifier": r.identifier,
                 "Raw file": f"data/raw/{r.path.name}", "Downloaded": r.download_date} for r in etf_raw.values()]
    for name, r in oas_raw.items():
        src_rows.append({"Series": name, "Source": "Bloomberg (manual export)" if r else "not provided",
                         "Identifier": r.identifier if r else "", "Raw file": str(r.path) if r else "",
                         "Downloaded": r.download_date if r else ""})

    verdict = []
    for sample in ("common", "own"):
        sub = claims[claims["sample"] == sample]
        for c in credits:
            s = sub[sub["credit"] == c]
            verdict.append({"sample": sample, "credit measure": LABELS[c],
                            "A1 verified": "yes" if s[s["claim"] == "A1"]["verified"].all() else "no",
                            "A2 verified (of 4)": int(s[s["claim"] == "A2"]["verified"].sum())})

    a3 = results["a3"].copy()
    text = [
        "# Phase 1: high-yield credit (Strand A, weekly) and spread levels (Strand B, monthly)\n\n",
        f"_Auto-generated by `src/report_phase1.py` on {dt.date.today().isoformat()} "
        "(`python scripts/run_phase1.py`). Do not edit by hand. The claims, signs and the rule for "
        "\"verified\" are in `config.yaml`, section `phase1`, written before any Phase 1 data were "
        "downloaded._\n\n",
        "## Question\n\n"
        "Does this project's weekly pipeline find the equity-credit link where the literature reports it, "
        "for high-yield credit? Every test is the weekly test of "
        "[results_summary_weekly.md](results_summary_weekly.md) with the credit variable replaced.\n\n"
        "- **A1** equity returns lead credit (Kwan 1996; Downing, Underwood & Xing 2009): coefficient on "
        "`ret_sp(t)` in `credit(t+1) ~ ret_sp(t) + credit(t)`, expected negative.\n"
        "- **A2** weaker credit goes with more priced downside risk (weekly Model B: measure change on "
        "credit change, `ret_sp`, `d_var30`), Holm across the four measures (Collin-Dufresne, Goldstein & "
        "Martin 2001; Wang, Zhou & Zhou 2013).\n"
        "- **A3** A1 and A2 are larger for high yield than for investment grade (standardized "
        "coefficients, common sample; descriptive).\n"
        f"- **Verified** = expected sign and p < {alpha} (Holm-corrected for A2).\n\n",
        "## Credit measures\n\n"
        "- `d_baa10y`: weekly change in Moody's Baa yield minus the 10-year Treasury yield (pp), as in the "
        "weekly analysis.\n"
        "- `d_ig_loss`, `d_hy_loss`: minus the weekly log return of a corporate-bond ETF in excess of a "
        "Treasury ETF of similar duration, in percent (dividend-adjusted closes). Positive = weaker "
        "credit. An excess return is approximately minus duration times the spread change, so these are "
        "spread changes scaled by duration; standardized coefficients make them comparable with `d_baa10y`.\n"
        "- `d_ig_oas`, `d_hy_oas`: weekly change in Bloomberg index option-adjusted spreads (pp), when "
        "the export files exist.\n"
        f"- Common sample: weeks from **{results['common_start'].end_time.date()}** (first week with every "
        "credit measure).\n\n",
        to_markdown(pd.DataFrame(src_rows), index=False), "\n",
        to_markdown(results["spans"], index=False), "\n",
        "## Verdicts\n\n", to_markdown(pd.DataFrame(verdict), index=False), "\n",
        "## Common sample: standardized coefficient (t, p used) by credit measure\n\n"
        "p used is Holm-corrected for A2. Full table: "
        "[phase1_claims](tables/phase1_claims.md).\n\n",
        to_markdown(claims_table(claims, credits, "common")), "\n",
        f"![claims]({fig.relative_to(reports_dir).as_posix()})\n\n",
        "## Own sample (each measure from its first week)\n\n",
        to_markdown(claims_table(claims, credits, "own")), "\n",
        "## A3: high yield vs investment grade (common sample)\n\n",
        to_markdown(a3, index=False, floatfmt=".3f") if len(a3) else "No pair available.\n", "\n",
        levels_section(levels, cfg) if levels is not None else "",
        put_skew_section(put_skew, cfg, reports_dir) if put_skew is not None else "",
        "## Also computed\n\n"
        "The three primary weekly families (contemporaneous Model B; post-impact local projections at "
        f"h = {cfg['weekly']['primary']['lead_horizon_weeks']} in both directions) for every credit "
        "measure and sample: [phase1_primary_by_credit](tables/phase1_primary_by_credit.md). These are "
        "the weekly hypothesis tests, not Phase 1 claims.\n\n",
        "## Notes on construction\n\n"
        "- ETF closes can move away from the value of the underlying bonds in stress (e.g. March 2020), "
        "and ETFs trade at the same time as stocks, while index spreads and Moody's yields come from "
        "end-of-day bond quotes.\n"
        "- Model B has the downside measure as the dependent variable, as in the weekly analysis. With one "
        "regressor of interest, its t-statistic is close to that of the reverse regression (credit on the "
        "measure and the same controls) used by Collin-Dufresne, Goldstein & Martin.\n",
    ]
    path.write_text("".join(text))
