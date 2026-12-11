"""Figures and reports/results_firm_level.md for the firm-level strand (scripts/run_firm_level.py).

As in the other report modules, the text states signs, magnitudes and significance only.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils import COLORS, apply_plot_style, to_markdown

SPECS = ["main", "firm FE", "investment grade", "high yield"]
SPEC_LABELS = {"main": "Main model (claims)", "firm FE": "+ firm fixed effects",
               "investment grade": "Investment-grade firms", "high yield": "High-yield firms"}
TERM_LABELS = {"vol": "Stock volatility", "skew": "Stock return skewness", "ret12": "12-month stock return",
               "maturity": "Years to maturity"}


def coef_figure(res: dict, cfg: dict, path: Path) -> Path:
    """Standardized coefficients on volatility (F1) and skewness (F2), 95% interval, by specification.
    Values are multiplied by the expected sign so that right = the hypothesis direction in both panels."""
    apply_plot_style()
    alpha = cfg["thresholds"]["significance"]
    signs = cfg["firm_level"]["expected_signs"]
    t = res["table"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), layout="constrained", sharey=True)
    y = np.arange(len(SPECS))[::-1]
    for ax, (term, claim) in zip(axes, (("vol", "F1"), ("skew", "F2"))):
        r = t[t["term"] == term].set_index("spec").loc[SPECS]
        b = signs[term] * r["std_coef"].to_numpy()
        half = 1.96 * r["se_std_coef"].to_numpy()
        ax.hlines(y, b - half, b + half, color=COLORS["series1"], lw=2)
        sig = ((np.sign(b) > 0) & (r["p"].to_numpy() < alpha))
        ax.plot(b[sig], y[sig], "o", ms=8, color=COLORS["series1"], mec=COLORS["surface"], mew=1.5, ls="none")
        ax.plot(b[~sig], y[~sig], "o", ms=8, mfc=COLORS["surface"], mec=COLORS["series1"], mew=2, ls="none")
        ax.axvline(0, color=COLORS["ink_secondary"], lw=0.8)
        ax.set_yticks(y, [SPEC_LABELS[s] for s in SPECS])
        ax.grid(axis="y", visible=False)
        want = "wider spread with higher volatility" if term == "vol" else "wider spread with more negative skewness"
        ax.set_title(f"{claim}  {TERM_LABELS[term]}\nright = {want}", loc="left", fontsize=13)
    fig.supxlabel("Standardized coefficient × expected sign (SDs of spread per SD of the measure), 95% interval "
                  f"(clustered by firm and month). Filled = expected sign and p < {alpha}.",
                  fontsize=11, color=COLORS["ink_secondary"])
    fig.suptitle("Firm bond spreads on firm stock risk, monthly firm panel", x=0.01, ha="left", fontsize=15)
    fig.savefig(path)
    plt.close(fig)
    return path


def series_figure(medians: pd.DataFrame, path: Path) -> Path:
    """Cross-sectional medians by month: spread, volatility, skewness (one panel each)."""
    apply_plot_style()
    x = medians.index.to_timestamp(how="end")
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True, layout="constrained")
    for ax, col, title in zip(axes, ("spread", "vol", "skew"),
                              ("Median bond spread (bp)", "Median stock volatility, past 6 months (% a year)",
                               "Median stock return skewness, past 6 months")):
        ax.plot(x, medians[col], color=COLORS["series1"], lw=2)
        ax.set_title(title, loc="left", fontsize=12)
    axes[2].axhline(0, color=COLORS["ink_secondary"], lw=0.8)
    fig.suptitle(f"Firms in the panel: median across firms each month "
                 f"({int(medians['firms'].min())} to {int(medians['firms'].max())} firms a month)",
                 x=0.01, ha="left", fontsize=14)
    fig.savefig(path)
    plt.close(fig)
    return path


def _claim_cell(r: pd.Series) -> str:
    mark = "**verified**" if r["verified"] else ("wrong sign" if not r["sign_as_expected"] else "not significant")
    return mark


def write_report(path: Path, cfg: dict, construction: pd.DataFrame, desc: pd.DataFrame, res: dict,
                 info: dict, figs: dict[str, Path]) -> None:
    fl, alpha = cfg["firm_level"], cfg["thresholds"]["significance"]
    reports_dir = path.parent
    claims = res["claims"].copy()
    main = res["fits"]["main"]
    reg = res["sample"]

    claims_view = pd.DataFrame({
        "claim": claims["claim"], "measure": claims["term"].map(TERM_LABELS),
        "expected sign": claims["expected_sign"].map({1: "+", -1: "−"}),
        "coefficient": claims["coef"].map(lambda v: f"{v:+.3f}"),
        "bp per SD": claims["bp_per_sd"].map(lambda v: f"{v:+.1f}"),
        "std. coef.": claims["std_coef"].map(lambda v: f"{v:+.3f}"),
        "t": claims["t"].map(lambda v: f"{v:.2f}"), "p": claims["p"].map(lambda v: f"{v:.2g}"),
        "Holm p": claims["p_holm"].map(lambda v: f"{v:.2g}"),
        "result": claims.apply(_claim_cell, axis=1)})

    t = res["table"]
    wide = []
    for spec in SPECS:
        s = t[t["spec"] == spec].set_index("term")
        row = {"specification": SPEC_LABELS[spec]}
        for term in ("vol", "skew", "ret12", "maturity"):
            row[term] = f"{s.loc[term, 'coef']:+.2f} (t {s.loc[term, 't']:.1f})"
        row["N"] = f"{int(s['N'].iloc[0]):,}"
        row["firms"] = f"{int(s['firms'].iloc[0]):,}"
        row["within R²"] = f"{s['r2_within'].iloc[0]:.2f}"
        wide.append(row)
    wide = pd.DataFrame(wide)

    cons = construction.copy()
    cons["rows"] = cons["rows"].map(lambda v: f"{v:,}")
    first, last = reg["month"].min(), reg["month"].max()
    ret = claims.set_index("claim")
    text = [
        "# Firm level: firm bond spreads and firm stock risk\n\n",
        f"_Auto-generated by `src/report_firm_level.py` on {dt.date.today().isoformat()} "
        "(`python scripts/run_firm_level.py`). Do not edit by hand. The claims, signs and the rule for "
        "\"verified\" are in `config.yaml`, section `firm_level`, written on 2026-12-11 before any firm-level "
        "data were downloaded._\n\n",
        "## Question\n\n"
        "Across firms, do bond spreads line up with the risk in the firm's own stock, and does the shape of the "
        "left tail matter beyond volatility? The stock measures come from past daily returns, not option "
        "prices (OptionMetrics was not available).\n\n"
        "- **F1** firms with more volatile stocks have wider spreads (Campbell & Taksler 2003): coefficient on "
        "volatility > 0.\n"
        "- **F2** beyond volatility, a fatter left tail (more negative skewness) goes with a wider spread: "
        "coefficient on skewness < 0.\n"
        f"- **Verified** = expected sign and Holm-corrected p < {alpha} (Holm across F1 and F2).\n\n"
        "Model, one row per firm and month: spread (bp) on volatility, skewness, 12-month stock return and years "
        "to maturity, with month fixed effects and rating fixed effects (one per notch, plus not rated). "
        "Standard errors are clustered by firm and by month; p-values use a t distribution with "
        f"{main['min_clusters'] - 1} degrees of freedom (the smaller number of clusters minus one).\n\n",
        "## Data\n\n"
        f"- WRDS Bond Returns (month-end bond yields, from TRACE), the WRDS bond-to-CRSP link "
        f"table and CRSP daily stock returns (`crsp.dsf_v2`); downloaded {info.get('downloaded', '?')}. "
        "Licensed; kept in `data/raw/wrds/` and not committed.\n"
        "- Bond spread = yield to maturity minus the Treasury yield at the same remaining maturity (FRED "
        "constant-maturity yields, 1 to 30 years, month end, interpolated linearly in maturity). "
        "**Correction to the specification, made before any regression:** it first named the table's "
        "`t_spread` column, which turned out to be the bid-ask spread (see `config.yaml`).\n"
        f"- Regression sample: **{first} to {last}**, {main['n']:,} firm-months, {main['n_firms']:,} firms "
        f"({int(reg.groupby('month').size().median())} firms in the median month).\n"
        "- Firm spread = average over the firm's bonds weighted by amount outstanding. Volatility and skewness "
        f"from the past {fl['equity']['window_days']} trading days of daily returns (at least "
        f"{fl['equity']['min_obs']}); spread, volatility, skewness and the 12-month return winsorized at the "
        f"{fl['winsorize'][0]:.0%} and {fl['winsorize'][1]:.0%} quantiles.\n\n",
        "### Sample construction\n\n", to_markdown(cons, index=False), "\n",
        "### Regression sample, after winsorizing\n\n", to_markdown(desc, floatfmt=".3g"), "\n",
        f"![Monthly medians]({figs['series'].relative_to(reports_dir)})\n\n",
        "## Claims\n\n", to_markdown(claims_view, index=False), "\n",
        f"- F1: one standard deviation more volatility goes with a spread {ret.loc['F1', 'bp_per_sd']:+.0f} bp "
        f"different (standardized {ret.loc['F1', 'std_coef']:+.2f}).\n"
        f"- F2: one standard deviation more skewness goes with a spread {ret.loc['F2', 'bp_per_sd']:+.1f} bp "
        f"different (standardized {ret.loc['F2', 'std_coef']:+.3f}); the hypothesis expects a negative sign.\n\n",
        f"![Coefficients]({figs['coef'].relative_to(reports_dir)})\n\n",
        "## All specifications (secondary ones without verdicts)\n\n"
        "Coefficient (t). Units: bp of spread per percentage point of volatility, per unit of skewness, per "
        "percentage point of 12-month return, per year to maturity. Full table: "
        "[firm_level_coefficients](tables/firm_level_coefficients.md).\n\n",
        to_markdown(wide, index=False), "\n",
    ]
    path.write_text("".join(text))
