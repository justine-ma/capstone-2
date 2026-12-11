"""Descriptive statistics, persistence tests, time-series plots, and the standardization check."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
from statsmodels.tsa.stattools import adfuller

from src.utils import (COLORS, apply_plot_style, ols_hac, sample_label, save_table,
                       shade_recessions)

M3_DISPLAY_SCALE = 1e4   # m3_proxy is plotted in units of 1e-4 so tick labels stay short


def level_and_change_columns(panel: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Level columns (everything except d_*, ret_sp, usrec) and change columns (d_* plus ret_sp)."""
    levels = [c for c in panel.columns if not c.startswith("d_") and c not in ("ret_sp", "usrec")]
    changes = [c for c in panel.columns if c.startswith("d_")] + ["ret_sp"]
    return levels, changes


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

def summary_statistics(panel: pd.DataFrame) -> pd.DataFrame:
    levels, changes = level_and_change_columns(panel)
    rows = []
    for group, cols in (("level", levels), ("change", changes)):
        for c in cols:
            s = panel[c].dropna()
            rows.append({"group": group, "variable": c, "N": len(s), "mean": s.mean(), "sd": s.std(),
                         "min": s.min(), "p25": s.quantile(0.25), "median": s.median(),
                         "p75": s.quantile(0.75), "max": s.max(), "skewness": s.skew()})
    return pd.DataFrame(rows).set_index(["group", "variable"])


def correlation_tables(panel: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Correlations among credit, VIX, the downside-risk measures and the S&P 500 return,
    in levels and in changes (pairwise complete observations)."""
    credit = cfg["credit_var"]
    downside = cfg["downside_risk_vars"]
    change_vars = [credit, "d_vix"] + downside + ["ret_sp"]
    level_vars = [v.removeprefix("d_") for v in [credit, "d_vix"] + downside] + ["ret_sp"]
    return panel[level_vars].corr(), panel[change_vars].corr()


def ar1_coefficient(series: pd.Series) -> float:
    """Slope from OLS of x_t on a constant and x_{t-1}."""
    frame = pd.DataFrame({"x": series, "x_lag1": series.shift(1)})
    return float(ols_hac(frame, "x", ["x_lag1"]).table.loc["x_lag1", "coef"])


def persistence_table(panel: pd.DataFrame) -> pd.DataFrame:
    """AR(1) coefficient and ADF test (constant, lag length by AIC) for levels and changes."""
    levels, changes = level_and_change_columns(panel)
    rows = []
    for group, cols in (("level", levels), ("change", changes)):
        for c in cols:
            s = panel[c].dropna()
            adf_stat, adf_p, adf_lags, adf_nobs, _, _ = adfuller(s, regression="c", autolag="AIC")
            rows.append({"group": group, "variable": c, "N": len(s), "ar1": ar1_coefficient(panel[c]),
                         "adf_stat": adf_stat, "adf_p": adf_p, "adf_lags": adf_lags})
    return pd.DataFrame(rows).set_index(["group", "variable"])


# ---------------------------------------------------------------------------
# Time-series figures
# ---------------------------------------------------------------------------

def _x(panel: pd.DataFrame):
    """Plot months at the middle of the month."""
    return panel.index.to_timestamp(how="start") + pd.Timedelta(days=14)


def _twin_axis_plot(panel, left, left_label, right, right_label, title, path) -> None:
    fig, ax = plt.subplots(figsize=(12, 5.5))
    shade_recessions(ax, panel["usrec"])
    x = _x(panel)
    l1, = ax.plot(x, panel[left], color=COLORS["series1"], label=left_label)
    ax2 = ax.twinx()
    l2, = ax2.plot(x, panel[right], color=COLORS["series2"], label=right_label)
    ax2.grid(False)
    ax2.spines["right"].set_visible(True)
    ax.set_ylabel(f"{left_label}  (left axis)")
    ax2.set_ylabel(f"{right_label}  (right axis)")
    ax.set_xlabel("Month")
    ax.set_title(title, loc="left")
    rec = Patch(color=COLORS["recession"], label="NBER recession")
    # Legend below the plot so it never covers either line.
    fig.legend(handles=[l1, l2, rec], loc="upper center", ncols=3, bbox_to_anchor=(0.5, 0.0))
    fig.savefig(path)
    plt.close(fig)


def plot_timeseries(panel: pd.DataFrame, fig_dir: Path, agg_label: str) -> list[Path]:
    period = sample_label(panel.index)
    paths = [fig_dir / "ts_a_baa10y_vix.png", fig_dir / "ts_b_skew_std_vix.png", fig_dir / "ts_c_m3_proxy.png"]

    _twin_axis_plot(panel, "baa10y", "Baa - 10Y Treasury spread (pp)", "vix", "VIX (index points)",
                    f"(a) Baa-10Y spread and VIX, {agg_label}, {period}", paths[0])
    _twin_axis_plot(panel, "skew_std", "skew_std = (100 - SKEW)/10 (unitless)", "vix", "VIX (index points)",
                    f"(b) Standardized implied skewness and VIX, {agg_label}, {period}", paths[1])

    fig, ax = plt.subplots(figsize=(12, 5.5))
    shade_recessions(ax, panel["usrec"])
    ax.plot(_x(panel), panel["m3_proxy"] * M3_DISPLAY_SCALE, color=COLORS["series1"])
    ax.axhline(0, color=COLORS["axis"], lw=0.8)
    ax.set_ylabel("m3_proxy = skew_std x var30^1.5  (x 1e-4)")
    ax.set_xlabel("Month")
    ax.set_title(f"(c) Third-moment proxy (approximation), {agg_label}, {period}", loc="left")
    ax.legend(handles=[Patch(color=COLORS["recession"], label="NBER recession")], loc="lower left")
    fig.savefig(paths[2])
    plt.close(fig)
    return paths


def plot_correlations(level_corr: pd.DataFrame, change_corr: pd.DataFrame, period: str, path: Path) -> None:
    cmap = LinearSegmentedColormap.from_list(
        "blue_gray_red", [COLORS["diverging_neg"], COLORS["diverging_mid"], COLORS["diverging_pos"]])
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5), layout="constrained")
    for ax, corr, title in ((axes[0], level_corr, "Levels"), (axes[1], change_corr, "Changes")):
        im = ax.imshow(corr.values, cmap=cmap, vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr)), corr.columns, rotation=35, ha="right")
        ax.set_yticks(range(len(corr)), corr.index)
        ax.grid(False)
        for i in range(len(corr)):
            for j in range(len(corr)):
                r = corr.values[i, j]
                ax.text(j, i, f"{r:.2f}", ha="center", va="center", fontsize=12,
                        color="#ffffff" if abs(r) > 0.6 else COLORS["ink"])
        ax.set_title(title, loc="left")
    fig.colorbar(im, ax=axes, shrink=0.8, label="Pearson correlation")
    fig.suptitle(f"Correlations, monthly, {period}", x=0.02, ha="left", fontsize=15)
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Standardization check
# ---------------------------------------------------------------------------

def standardization_check(panel: pd.DataFrame, cfg: dict, fig_dir: Path) -> tuple[pd.DataFrame, Path]:
    """HAC regressions of each downside-risk change on d_vix, with scatter plots."""
    lags = cfg["newey_west"]["lags"]
    downside = cfg["downside_risk_vars"]
    rows = []
    fig, axes = plt.subplots(1, len(downside), figsize=(7.5 * len(downside), 6.5), layout="constrained")
    axes = np.atleast_1d(axes)
    for ax, y in zip(axes, downside):
        res = ols_hac(panel, y, ["d_vix"], lags)
        coef = res.table.loc["d_vix"]
        rows.append({"dep": y, "regressor": "d_vix", "coef": coef["coef"], "t_hac": coef["t"],
                     "p": coef["p"], "std_coef": coef["std_coef"], "const": res.table.loc["const", "coef"],
                     "N": res.nobs, "R2": res.r2, "hac_lags": res.hac_lags})

        scale = M3_DISPLAY_SCALE if y == "d_m3_proxy" else 1.0
        data = panel[["d_vix", y]].dropna()
        ax.scatter(data["d_vix"], data[y] * scale, s=28, color=COLORS["series1"], alpha=0.6,
                   edgecolors=COLORS["surface"], linewidths=1.0, label="Months")
        grid = np.linspace(data["d_vix"].min(), data["d_vix"].max(), 50)
        fitted = (res.table.loc["const", "coef"] + coef["coef"] * grid) * scale
        ax.plot(grid, fitted, color=COLORS["series2"], label="OLS fit")
        ax.axhline(0, color=COLORS["axis"], lw=0.8)
        ax.axvline(0, color=COLORS["axis"], lw=0.8)
        ax.set_xlabel("d_vix: monthly change in VIX (index points)")
        ax.set_ylabel(f"{y}" + ("  (x 1e-4)" if scale != 1.0 else "  (unitless)"))
        ax.set_title(f"{y} on d_vix\nslope = {coef['coef']:.3g}, HAC t = {coef['t']:.2f}, "
                     f"p = {coef['p']:.3f}, N = {res.nobs}, R² = {res.r2:.2f}", loc="left", fontsize=13)
        ax.legend(loc="upper right")
    fig.suptitle(f"Standardization check, monthly changes, {sample_label(panel.index)}",
                 x=0.02, ha="left", fontsize=15)
    path = fig_dir / "standardization_check.png"
    fig.savefig(path)
    plt.close(fig)
    return pd.DataFrame(rows).set_index("dep"), path


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def run(panel: pd.DataFrame, cfg: dict, tables_dir: Path, fig_dir: Path, agg_label: str) -> dict:
    apply_plot_style()
    period = sample_label(panel.index)

    summary = summary_statistics(panel)
    save_table(summary, "summary_statistics", tables_dir)

    level_corr, change_corr = correlation_tables(panel, cfg)
    save_table(level_corr, "correlations_levels", tables_dir, floatfmt=".2f")
    save_table(change_corr, "correlations_changes", tables_dir, floatfmt=".2f")
    corr_fig = fig_dir / "correlations_levels_vs_changes.png"
    plot_correlations(level_corr, change_corr, period, corr_fig)

    persistence = persistence_table(panel)
    save_table(persistence, "persistence", tables_dir, floatfmt=".3f")

    ts_figs = plot_timeseries(panel, fig_dir, agg_label)

    std_check, std_fig = standardization_check(panel, cfg, fig_dir)
    save_table(std_check, "standardization_check", tables_dir)

    return {"summary": summary, "level_corr": level_corr, "change_corr": change_corr,
            "persistence": persistence, "standardization_check": std_check,
            "figures": ts_figs + [corr_fig, std_fig]}
