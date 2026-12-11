"""Figures for reports/final_writeup_draft.md (reports/figures/writeup_fig*.png).

Plain-language versions of results the pipelines already produce: no new estimates. Run after
run_all.py, run_phase1.py and run_firm_level.py (it reads their saved panels and tables).

Usage:
    python scripts/make_writeup_figures.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from src import firm_level as fl  # noqa: E402
from src import phase1  # noqa: E402
from src.utils import COLORS, apply_plot_style, load_config, shade_recessions  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
PROC = ROOT / "data" / "processed"
TABLES = ROOT / "reports" / "tables"
NOTE = COLORS["ink_secondary"]


def _dot(ax, x, y, label, va="bottom", color=COLORS["series1"], side=None):
    """Marker plus value label: above/below (va) or, with side="left"/"right", beside the marker."""
    ax.plot([x], [y], "o", ms=8, color=color, mec=COLORS["surface"], mew=1.5, zorder=3)
    if side:
        offset, ha, va = ((-10, 6), "right", "bottom") if side == "left" else ((10, 0), "left", "center")
    else:
        offset, ha = (0, 9 if va == "bottom" else -9), "center"
    ax.annotate(label.replace("-", "\u2212"), (x, y), xytext=offset, textcoords="offset points", ha=ha, va=va,
                fontsize=12, color=NOTE, zorder=4,
                bbox=dict(boxstyle="round,pad=0.15", fc=COLORS["surface"], ec="none", alpha=0.85))


# ---------------------------------------------------------------------------
# Figure 1: two crises (Section 3)
# ---------------------------------------------------------------------------

def fig_crises(path: Path) -> Path:
    m = pd.read_csv(PROC / "monthly_panel.csv", index_col="month")
    m.index = pd.PeriodIndex(m.index, freq="M")
    windows = {"2008 financial crisis": ("2008-01", "2009-06", "2008-08", "2008-11"),
               "2020 pandemic shock": ("2019-08", "2021-01", "2020-01", "2020-03")}
    rows = [("baa10y", "Baa − 10-year Treasury spread (percentage points)", "{:.2f}"),
            ("vix", "VIX (expected 30-day volatility, %)", "{:.1f}"),
            ("skew_std", "Standardized skewness from Cboe SKEW (more negative = leans toward large losses)",
             "{:.2f}")]
    apply_plot_style()
    fig, axes = plt.subplots(3, 2, figsize=(13, 10), sharey="row", sharex="col", layout="constrained")
    for j, (title, (start, end, a, b)) in enumerate(windows.items()):
        sub = m.loc[start:end]
        x = sub.index.to_timestamp()
        for i, (col, label, fmt) in enumerate(rows):
            ax = axes[i, j]
            ax.axvspan(pd.Period(a).to_timestamp(), pd.Period(b).to_timestamp(), color=COLORS["recession"],
                       alpha=0.8, lw=0, zorder=0)
            ax.plot(x, sub[col], color=COLORS["series1"])
            for p in (a, b):
                v = m.loc[p, col]
                neighbours = m.loc[[pd.Period(p) - 1, pd.Period(p) + 1], col]
                _dot(ax, pd.Period(p).to_timestamp(), v, fmt.format(v), va="top" if v < neighbours.min() else "bottom")
            if j == 0:
                ax.set_title(label, loc="left", fontsize=13, x=0)
            ax.margins(y=0.18)
        axes[0, j].text(0, 1.2, title, transform=axes[0, j].transAxes, fontsize=15, ha="left")
        axes[-1, j].xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%b %Y"))
        axes[-1, j].xaxis.set_major_locator(plt.matplotlib.dates.MonthLocator(bymonth=[1, 7]))
    fig.supxlabel("Monthly averages. Shaded: the months compared in the text (dots).", fontsize=12, color=NOTE)
    fig.savefig(path)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Figure 2: Strand 1, lead test and same-week skewness by credit measure (common dates)
# ---------------------------------------------------------------------------

CREDIT_ROWS = [("d_baa10y", "Baa − 10-year Treasury", "ink_secondary"),
               ("d_ig_loss", "Investment-grade ETF loss", "series1"),
               ("d_ig_oas", "Investment-grade index spread", "series1"),
               ("d_hy_loss", "High-yield ETF loss", "series2"),
               ("d_hy_oas", "High-yield index spread", "series2")]


def fig_strand1(path: Path) -> Path:
    c = pd.read_csv(TABLES / "phase1_claims.csv")
    c = c[c["sample"] == "common"]
    panels = [(c[c["claim"] == "A1"], "Weak stock return this week,\nweaker credit next week"),
              (c[(c["claim"] == "A2") & (c["measure"] == "d_skew_std")],
               "Same-week change in standardized skewness\nwhen credit weakens")]
    apply_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True, layout="constrained")
    y = np.arange(len(CREDIT_ROWS))[::-1]
    for ax, (df, title) in zip(axes, panels):
        df = df.set_index("credit")
        for yi, (key, _, color) in zip(y, CREDIT_ROWS):
            r = df.loc[key]
            b, half = r["std_coef"], 1.96 * r["se_std_coef"]
            col = COLORS[color]
            ax.hlines(yi, b - half, b + half, color=col, lw=2)
            if bool(r["verified"]):
                ax.plot(b, yi, "o", ms=9, color=col, mec=COLORS["surface"], mew=1.5)
            else:
                ax.plot(b, yi, "o", ms=9, mfc=COLORS["surface"], mec=col, mew=2)
        ax.axvline(0, color=COLORS["ink_secondary"], lw=0.8)
        ax.grid(axis="y", visible=False)
        ax.set_title(title, loc="left", fontsize=14)
        ax.set_xlabel("Standardized coefficient, 95% interval\n(expected direction: below zero)", color=NOTE)
    axes[0].set_yticks(y, [label for _, label, _ in CREDIT_ROWS])
    handles = [Line2D([], [], marker="o", ls="none", ms=9, color=COLORS["ink_secondary"], mec=COLORS["surface"],
                      label="Significant in the expected direction"),
               Line2D([], [], marker="o", ls="none", ms=9, mfc=COLORS["surface"], mec=COLORS["ink_secondary"],
                      mew=2, label="Not significant")]
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False)
    fig.savefig(path)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Figure 3: Strand 2, 12-month changes in the Baa spread and implied variance
# ---------------------------------------------------------------------------

def fig_annual_changes(path: Path) -> Path:
    m = pd.read_csv(PROC / "monthly_panel.csv", index_col="month")
    m.index = pd.PeriodIndex(m.index, freq="M")
    d = pd.DataFrame({"baa": m["baa10y"].diff(12), "var": m["var30"].diff(12)}).dropna()
    z = (d - d.mean()) / d.std()
    x = z.index.to_timestamp()
    apply_plot_style()
    fig, ax = plt.subplots(figsize=(13, 5), layout="constrained")
    shade_recessions(ax, m["usrec"].loc[z.index.min():])
    ax.axhline(0, color=COLORS["ink_secondary"], lw=0.8)
    ax.plot(x, z["var"], color=COLORS["series2"], lw=1.8, label="Implied variance (from VIX)")
    ax.plot(x, z["baa"], color=COLORS["series1"], lw=2.2, label="Baa − 10-year Treasury spread")
    ax.set_ylabel("Change over 12 months\n(standard deviations)")
    handles, labels = ax.get_legend_handles_labels()
    handles.append(plt.Rectangle((0, 0), 1, 1, color=COLORS["recession"]))
    labels.append("Recession (NBER)")
    ax.legend(handles[::-1][1:] + [handles[-1]], labels[::-1][1:] + [labels[-1]], loc="upper left", ncol=3)
    ax.margins(x=0.01)
    ax.set_ylim(top=z.max().max() * 1.25)
    fig.savefig(path)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Figure 4: Strand 3, put skew in points vs as a share of at-the-money volatility
# ---------------------------------------------------------------------------

def fig_put_skew(path: Path) -> Path:
    w = pd.read_csv(PROC / "phase1_weekly_panel.csv", parse_dates=["date"])
    w = w[w["date"] >= "2014-01-01"].set_index("date")
    # keep the weeks without option data (early 2019) as gaps
    rows = [("vix", "VIX (expected 30-day volatility, %)", 1, "{:.0f}"),
            ("put_skew", "Put skew: downside put minus at-the-money put (volatility points)", 1, "{:.1f}"),
            ("rel_skew", "Put skew as a share of at-the-money volatility (%)", 100, "{:.0f}%")]
    apply_plot_style()
    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True, layout="constrained")
    peak = w["vix"].idxmax()
    before = w.loc[:peak].index[-7]
    for ax, (col, title, scale, fmt) in zip(axes, rows):
        s = w[col] * scale
        ax.axvspan(before, peak, color=COLORS["recession"], alpha=0.8, lw=0, zorder=0)
        ax.plot(s.index, s, color=COLORS["series1"], lw=1.4)
        ax.set_title(title, loc="left", fontsize=13)
        _dot(ax, before, s.loc[before], fmt.format(s.loc[before]), side="left")
        _dot(ax, peak, s.loc[peak], fmt.format(s.loc[peak]), side="right")
        ax.margins(y=0.15)
    axes[-1].set_xlim(w.index.min() - pd.Timedelta(days=30), w.index.max() + pd.Timedelta(days=30))
    fig.supxlabel(f"Weekly, 30-day S&P 500 options. Shaded: the six weeks to {peak:%d %B %Y} (dots: start and "
                  "end). Gap in early 2019: no volatilities in the source files.", fontsize=12, color=NOTE)
    fig.savefig(path)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Figure 5: Strand 3, 12-month changes in the Baa spread against put skew in points and as a share
# ---------------------------------------------------------------------------

def _residual(y: pd.Series, controls: pd.DataFrame) -> pd.Series:
    X = np.column_stack([np.ones(len(controls)), controls.to_numpy(float)])
    beta = np.linalg.lstsq(X, y.to_numpy(float), rcond=None)[0]
    return y - X @ beta


def fig_put_skew_changes(path: Path) -> Path:
    cfg = load_config()
    m = pd.read_csv(PROC / "monthly_panel.csv", index_col="month")
    m.index = pd.PeriodIndex(m.index, freq="M")
    ps = pd.read_csv(PROC / "spx_put_skew_daily.csv", index_col="date", parse_dates=True)
    m["put_skew"] = phase1.monthly_means(ps["put_skew"]).reindex(m.index)
    # relative skew as in run_phase1.py: put skew / at-the-money volatility, here in percent
    m["rel_skew"] = phase1.monthly_means(ps["put_skew"] / ps["iv_atm"]).reindex(m.index)
    sample = phase1.put_skew_sample(m, cfg, level=True)
    frame = phase1.levels_frame(sample, ["baa10y", "var30", "put_skew", "rel_skew"], "d12")
    frame["baa10y"] *= 100   # percentage points -> basis points
    levels = pd.read_csv(TABLES / "phase1_put_skew_levels.csv")
    robust = pd.read_csv(TABLES / "phase1_put_skew_robust_monthly.csv")
    p_points = levels.query("transform == 'd12' and credit == 'baa10y' and claim == 'P2'")["p"].item()
    p_share = robust.query("transform == 'd12' and credit == 'baa10y' and spec == 'relative skew'")["p"].item()
    panels = [("put_skew", "Put skew in volatility points (prespecified)",
               "Change over 12 months (volatility points)", "point", p_points),
              ("rel_skew", "Put skew as a share of at-the-money volatility (added after the results)",
               "Change over 12 months (percentage points)", "percentage point", p_share)]
    apply_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), sharey=True, layout="constrained")
    for ax, (x, title, xlabel, unit, p) in zip(axes, panels):
        d = frame[["baa10y", x, "var30", "ret12"]].dropna()
        controls = d[["var30", "ret12"]]
        yr = _residual(d["baa10y"], controls) + d["baa10y"].mean()
        xr = _residual(d[x], controls) + d[x].mean()
        slope = np.polyfit(xr, yr, 1)[0]
        xs = np.array([xr.min(), xr.max()])
        ax.plot(xr, yr, "o", ms=8, color=COLORS["series1"], alpha=0.55, mec=COLORS["surface"], mew=1)
        ax.plot(xs, yr.mean() + slope * (xs - xr.mean()), color=COLORS["series1"], lw=2.2)
        ax.set_xlabel(xlabel)
        ax.set_title(title, loc="left", fontsize=13)
        ptxt = "p < 0.001" if p < 0.001 else f"p = {p:.2f}"
        ax.text(0.03, 0.04, f"{slope:+.1f} basis points per {unit} ({ptxt})".replace("-", "−"),
                transform=ax.transAxes, va="bottom", fontsize=13, color=COLORS["ink"], zorder=4,
                bbox=dict(boxstyle="round,pad=0.2", fc=COLORS["surface"], ec="none", alpha=0.9))
    axes[0].set_ylabel("Change in Baa spread over 12 months\n(basis points)")
    lo, hi = axes[0].get_ylim()
    axes[0].set_ylim(lo - 0.12 * (hi - lo), hi)   # room for the slope labels below the dots
    used = frame[["baa10y", "put_skew", "rel_skew", "var30", "ret12"]].dropna().index
    fig.supxlabel(f"Each dot: one month, {used.min().strftime('%B %Y')} to {used.max().strftime('%B %Y')} "
                  f"({len(used)} months), holding the change in implied variance and the 12-month "
                  "S&P 500 return fixed.\nNeighbouring months share 11 of their 12 months, so the dots are not "
                  "independent; p-values allow for this. Line: regression slope.", fontsize=12, color=NOTE)
    fig.savefig(path)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Figure 6: Strand 4, binned scatter of company spreads on volatility and on skewness
# ---------------------------------------------------------------------------

def _partial_out(reg: pd.DataFrame, target: str, controls: pd.DataFrame, codes: list[np.ndarray]) -> np.ndarray:
    Z = fl.demean(np.column_stack([reg[target].to_numpy(float), controls.to_numpy(float)]), codes)
    beta = np.linalg.lstsq(Z[:, 1:], Z[:, 0], rcond=None)[0]
    return Z[:, 0] - Z[:, 1:] @ beta


def fig_firm_binscatter(path: Path, n_bins: int = 20) -> Path:
    cfg = load_config()
    panel = pd.read_parquet(ROOT / cfg["firm_level"]["panel_cache"])
    panel["month"] = pd.PeriodIndex(panel["month"], freq="M")
    reg = fl.regression_sample(panel, cfg).reset_index(drop=True)
    claims = pd.read_csv(TABLES / "firm_level_claims.csv").set_index("term")
    codes = [pd.factorize(reg["month"])[0]]
    ratings = pd.get_dummies(reg["rating"], prefix="r", drop_first=True, dtype=float)
    panels = [("vol", "Stock volatility, past six months (% a year)", "skew"),
              ("skew", "Skewness of daily stock returns, past six months", "vol")]
    apply_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), sharey=True, layout="constrained")
    for ax, (x, xlabel, other) in zip(axes, panels):
        controls = pd.concat([reg[[other, "ret12", "maturity"]], ratings], axis=1)
        yr = _partial_out(reg, "spread", controls, codes) + reg["spread"].mean()
        xr = _partial_out(reg, x, controls, codes) + reg[x].mean()
        bins = pd.qcut(xr, n_bins, labels=False, duplicates="drop")
        means = pd.DataFrame({"x": xr, "y": yr, "b": bins}).groupby("b").mean()
        slope = claims.loc[x, "coef"]
        xs = np.array([means["x"].min(), means["x"].max()])
        ax.plot(xs, reg["spread"].mean() + slope * (xs - xr.mean()), color=COLORS["series1"], lw=2, alpha=0.6)
        ax.plot(means["x"], means["y"], "o", ms=8, color=COLORS["series1"], mec=COLORS["surface"], mew=1.5)
        ax.set_xlabel(xlabel)
        unit = "point" if x == "vol" else "unit"
        p = claims.loc[x, "p"]
        ptxt = "p < 0.001" if p < 0.001 else f"p = {p:.2f}"
        ax.text(0.03, 0.95, f"{slope:+.1f} basis points per {unit} ({ptxt})", transform=ax.transAxes,
                va="top", fontsize=13, color=COLORS["ink"])
    axes[0].set_ylabel("Bond spread (basis points)")
    fig.supxlabel(f"Each dot: one {100 // n_bins}% slice of {len(reg):,} company-months, comparing companies with "
                  "the same rating in the same month and holding the other measures fixed. Line: regression slope.",
                  fontsize=12, color=NOTE)
    fig.savefig(path)
    plt.close(fig)
    return path


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    for f, name in ((fig_crises, "writeup_fig1_crises.png"), (fig_strand1, "writeup_fig2_strand1.png"),
                    (fig_annual_changes, "writeup_fig3_annual_changes.png"),
                    (fig_put_skew, "writeup_fig4_put_skew.png"),
                    (fig_put_skew_changes, "writeup_fig5_put_skew_changes.png"),
                    (fig_firm_binscatter, "writeup_fig6_firm.png")):
        print("wrote", f(FIG / name).relative_to(ROOT))


if __name__ == "__main__":
    main()
