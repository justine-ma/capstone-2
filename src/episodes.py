"""Stress-episode table and figure.

For each window: the value in the month before the window starts ("pre"),
in the peak-stress month (the month in which the configured peak variable is
highest inside the window), and in the last month of the window.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from src.utils import COLORS, apply_plot_style, save_table

# Axis labels for the figure. skew_index is left out of the figure: with monthly
# averaging it is an exact linear function of skew_std (skew_index = 100 - 10 * skew_std).
FIGURE_VARIABLES = {
    "baa10y": ("Baa-10Y spread (pp)", 1.0),
    "vix": ("VIX (index points)", 1.0),
    "skew_std": ("skew_std (unitless)", 1.0),
    "m3_proxy": ("m3_proxy (x 1e-4)", 1e4),
}


def episode_table(panel: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    peak_var = cfg["episodes"]["peak_variable"]
    rows = []
    for w in cfg["episodes"]["windows"]:
        start, end = pd.Period(w["start"], freq="M"), pd.Period(w["end"], freq="M")
        pre = start - 1
        peak = panel.loc[start:end, peak_var].idxmax()
        for var in cfg["episodes"]["variables"]:
            v_pre, v_peak, v_end = panel.at[pre, var], panel.at[peak, var], panel.at[end, var]
            rows.append({"episode": w["label"], "window": f"{start} to {end}", "pre_month": str(pre),
                         "peak_month": str(peak), "variable": var, "value_pre": v_pre,
                         "value_peak": v_peak, "value_end": v_end,
                         "change_pre_to_peak": v_peak - v_pre, "change_pre_to_end": v_end - v_pre})
    return pd.DataFrame(rows)


def plot_episodes(panel: pd.DataFrame, cfg: dict, table: pd.DataFrame, path: Path, agg_label: str) -> None:
    windows = cfg["episodes"]["windows"]
    pad = cfg["episodes"]["plot_padding_months"]
    variables = [v for v in FIGURE_VARIABLES if v in panel.columns]
    fig, axes = plt.subplots(len(variables), len(windows), figsize=(4.2 * len(windows), 2.8 * len(variables)),
                             sharex="col", squeeze=False)
    for j, w in enumerate(windows):
        start, end = pd.Period(w["start"], freq="M"), pd.Period(w["end"], freq="M")
        months = pd.period_range(start - 1 - pad, end + pad, freq="M")
        sub = panel.reindex(months)
        x = sub.index.to_timestamp() + pd.Timedelta(days=14)
        peak = pd.Period(table.loc[table["episode"] == w["label"], "peak_month"].iloc[0], freq="M")
        for i, var in enumerate(variables):
            label, scale = FIGURE_VARIABLES[var]
            ax = axes[i, j]
            ax.axvspan(start.start_time, end.end_time, color=COLORS["recession"], alpha=0.8, lw=0, zorder=0)
            ax.plot(x, sub[var] * scale, color=COLORS["series1"])
            peak_x = peak.start_time + pd.Timedelta(days=14)
            ax.plot([peak_x], [sub.at[peak, var] * scale], "o", ms=8, color=COLORS["series2"],
                    mec=COLORS["surface"], mew=2, zorder=3)
            if j == 0:
                ax.set_ylabel(label, fontsize=12)
            if i == 0:
                ax.set_title(f"{w['label']}\n{start} to {end}", loc="left", fontsize=13)
            ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3 if len(months) <= 18 else 4))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
            ax.tick_params(labelsize=10)
    fig.suptitle(f"Stress episodes, {agg_label}. Shaded: episode window. Dot: peak-stress month "
                 f"(maximum {cfg['episodes']['peak_variable']} in window).", x=0.01, ha="left", fontsize=14)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def run(panel: pd.DataFrame, cfg: dict, tables_dir: Path, fig_dir: Path, agg_label: str) -> dict:
    apply_plot_style()
    table = episode_table(panel, cfg)
    save_table(table, "episodes", tables_dir, index=False)
    path = fig_dir / "episodes.png"
    plot_episodes(panel, cfg, table, path, agg_label)
    return {"episodes": table, "figures": [path]}
