"""Figures for the weekly analysis. Small multiples only: one series per panel, one y-axis each."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils import COLORS, apply_plot_style, shade_recessions

BAND_ALPHA = 0.18
LABELS = {
    "d_skew_std": "skew_std (standardized skew)",
    "d_m3_proxy": "m3_proxy (x 1e-4)",
    "d_vrp": "VRP (VIX² − realized variance, %²)",
    "d_vvix": "VVIX (index points)",
    "baa10y": "Baa − 10Y spread (pp)",
}
SCALE = {"m3_proxy": 1e4}   # display scale for tiny units


def _monthly_usrec(usrec: pd.Series) -> pd.Series:
    s = usrec.dropna().copy()
    s.index = s.index.to_period("M")
    return s


def _sign_text(sign: int) -> str:
    return "hypothesis: response > 0" if sign > 0 else "hypothesis: response < 0"


def time_series_new_measures(panel: pd.DataFrame, usrec: pd.Series, path: Path) -> Path:
    """Weekly VRP and VVIX levels, two stacked panels sharing the time axis."""
    apply_plot_style()
    fig, axes = plt.subplots(2, 1, figsize=(12, 7.5), sharex=True, layout="constrained")
    rec = _monthly_usrec(usrec).loc[str(panel["date"].min().year):]
    for ax, col, label in ((axes[0], "vrp", LABELS["d_vrp"]), (axes[1], "vvix", LABELS["d_vvix"])):
        shade_recessions(ax, rec)
        ax.plot(panel["date"], panel[col], color=COLORS["series1"], lw=1.2)
        if col == "vrp":
            ax.axhline(0, color=COLORS["ink_secondary"], lw=0.8)
        ax.set_title(label, loc="left")
    axes[1].set_xlabel("Weekly values (VVIX from 2007). Shaded: NBER recessions.")
    fig.savefig(path)
    plt.close(fig)
    return path


def _lp_panel(ax, sub: pd.DataFrame, scale: float = 1.0) -> None:
    h = sub["h"].to_numpy()
    b = sub["per_sd_shock"].to_numpy() * scale
    se = sub["se_per_sd_shock"].to_numpy() * scale
    ax.fill_between(h, b - 1.96 * se, b + 1.96 * se, color=COLORS["series1"], alpha=BAND_ALPHA, lw=0)
    ax.plot(h, b, color=COLORS["series1"], marker="o", ms=6, mec=COLORS["surface"], mew=1.5)
    ax.axhline(0, color=COLORS["ink_secondary"], lw=0.8)
    ax.set_xticks(range(0, int(h.max()) + 1, 2))


def local_projection_figures(lps: pd.DataFrame, cfg: dict, fig_dir: Path) -> list[Path]:
    """Cumulative responses to a one-standard-deviation shock, one panel per measure, both directions."""
    apply_plot_style()
    w = cfg["weekly"]
    credit = w["credit_var"]
    cum = lps[lps["kind"] == "cumulative"]
    paths = []
    for forward, name, title in (
            (True, "weekly_lp_credit_to_downside",
             f"Response of each downside measure to a 1-sd weekly {credit} shock"),
            (False, "weekly_lp_downside_to_credit",
             "Response of the Baa − 10Y spread to a 1-sd weekly shock in each downside measure")):
        fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), layout="constrained")
        for ax, m in zip(axes.flat, w["downside_risk_vars"]):
            sub = cum[(cum["measure"] == m) & ((cum["shock"] == credit) == forward)].sort_values("h")
            response = m.removeprefix("d_") if forward else "baa10y"
            _lp_panel(ax, sub, SCALE.get(response, 1.0))
            if forward:
                ax.set_title(f"{LABELS[m]}\n{_sign_text(w['downside_risk_vars'][m])}", loc="left", fontsize=13)
            else:
                ax.set_title(f"shock: {LABELS[m]}\nresponse: {LABELS['baa10y']}", loc="left", fontsize=13)
            ax.set_xlabel("weeks after the shock (h)")
        fig.suptitle(f"{title}. Cumulative change from week t−1 to t+h; band: 95% (Newey-West).",
                     x=0.01, ha="left", fontsize=14)
        path = fig_dir / f"{name}.png"
        fig.savefig(path)
        plt.close(fig)
        paths.append(path)
    return paths


def rolling_figure(roll: pd.DataFrame, usrec: pd.Series, cfg: dict, path: Path) -> Path:
    """Rolling Model B credit coefficient with 95% band, one panel per measure."""
    apply_plot_style()
    w = cfg["weekly"]
    rec = _monthly_usrec(usrec).loc[str(roll["window_end"].min().year):]
    fig, axes = plt.subplots(len(w["downside_risk_vars"]), 1, figsize=(12, 11), sharex=True, layout="constrained")
    for ax, m in zip(np.atleast_1d(axes), w["downside_risk_vars"]):
        sub = roll[roll["dep"] == m]
        scale = SCALE.get(m.removeprefix("d_"), 1.0)
        shade_recessions(ax, rec)
        b, se = sub["coef"] * scale, sub["se"] * scale
        ax.fill_between(sub["window_end"], b - 1.96 * se, b + 1.96 * se, color=COLORS["series1"],
                        alpha=BAND_ALPHA, lw=0)
        ax.plot(sub["window_end"], b, color=COLORS["series1"], lw=1.6)
        ax.axhline(0, color=COLORS["ink_secondary"], lw=0.8)
        ax.set_title(f"{LABELS[m]}: coefficient on {w['credit_var']} "
                     f"({_sign_text(w['downside_risk_vars'][m]).replace('response', 'coefficient')})",
                     loc="left", fontsize=13)
    np.atleast_1d(axes)[-1].set_xlabel(
        f"End of a {w['rolling']['window_weeks']}-week window. Model B; band: 95% (Newey-West). "
        "Shaded: NBER recessions.")
    fig.savefig(path)
    plt.close(fig)
    return path
