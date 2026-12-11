"""Shared helpers: configuration, Newey-West OLS, and table output.

Every regression in the project goes through `ols_hac`, so the HAC settings
and the reported statistics are the same everywhere.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Configuration and paths
# ---------------------------------------------------------------------------

def load_config(path: str | Path | None = None) -> dict:
    """Read config.yaml (repository root by default)."""
    path = Path(path) if path is not None else REPO_ROOT / "config.yaml"
    with open(path) as f:
        return yaml.safe_load(f)


def repo_path(cfg: dict, key: str) -> Path:
    """Absolute path for an entry of cfg['paths'], created if missing."""
    p = REPO_ROOT / cfg["paths"][key]
    p.mkdir(parents=True, exist_ok=True)
    return p


# ---------------------------------------------------------------------------
# Newey-West OLS
# ---------------------------------------------------------------------------

def newey_west_lags(n_obs: int, setting="auto") -> int:
    """HAC lag length: floor(4 * (T/100)^(2/9)) unless an integer is configured."""
    if setting == "auto":
        return int(math.floor(4 * (n_obs / 100) ** (2 / 9)))
    return int(setting)


@dataclass
class RegResult:
    """One OLS regression with Newey-West standard errors."""

    dep: str
    regressors: list[str]
    table: pd.DataFrame      # index = term; columns coef, se, t, p, std_coef
    nobs: int
    r2: float
    hac_lags: int
    fit: object              # statsmodels RegressionResults (HAC covariance)


def ols_hac(data: pd.DataFrame, dep: str, regressors: list[str], lags_setting="auto") -> RegResult:
    """OLS of `dep` on a constant and `regressors`, with Newey-West (Bartlett) covariance.

    Rows with a missing value in any used column are dropped. The standardized
    coefficient for regressor x is coef * sd(x) / sd(dep) on the estimation
    sample, which equals the slope from a regression with every variable
    z-scored. The t-statistics and p-values do not change under z-scoring, so
    only the coefficient is reported in standardized form.
    """
    df = data[[dep] + regressors].dropna()
    if len(df) < len(regressors) + 2:
        raise ValueError(f"Too few observations ({len(df)}) for regression of {dep} on {regressors}")
    lags = newey_west_lags(len(df), lags_setting)
    X = sm.add_constant(df[regressors], has_constant="add")
    fit = sm.OLS(df[dep], X).fit(cov_type="HAC", cov_kwds={"maxlags": lags})

    sd_y = df[dep].std(ddof=1)
    std_coef = pd.Series(np.nan, index=fit.params.index)
    for x in regressors:
        std_coef[x] = fit.params[x] * df[x].std(ddof=1) / sd_y

    table = pd.DataFrame({
        "coef": fit.params,
        "se": fit.bse,
        "t": fit.tvalues,
        "p": fit.pvalues,
        "std_coef": std_coef,
    })
    table.index.name = "term"
    return RegResult(dep=dep, regressors=list(regressors), table=table,
                     nobs=int(fit.nobs), r2=float(fit.rsquared), hac_lags=lags, fit=fit)


def wald_test_zero(result: RegResult, terms: list[str]) -> dict:
    """Joint Wald test (chi-square, HAC covariance) that the coefficients on `terms` are all zero."""
    names = list(result.fit.params.index)
    R = np.zeros((len(terms), len(names)))
    for i, term in enumerate(terms):
        R[i, names.index(term)] = 1.0
    w = result.fit.wald_test(R, use_f=False, scalar=True)
    return {"wald_chi2": float(w.statistic), "df": len(terms), "p": float(w.pvalue)}


# ---------------------------------------------------------------------------
# Table output
# ---------------------------------------------------------------------------

def _format_cell(value, floatfmt: str) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    if isinstance(value, (float, np.floating)):
        return format(float(value), floatfmt)
    return str(value)


def to_markdown(df: pd.DataFrame, index: bool = True, floatfmt: str = ".4g") -> str:
    """Render a DataFrame as a GitHub-flavoured markdown table (no extra dependency)."""
    frame = df.reset_index() if index else df
    header = [str(c) for c in frame.columns]
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join("---" for _ in header) + "|"]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(_format_cell(v, floatfmt) for v in row) + " |")
    return "\n".join(lines) + "\n"


def save_table(df: pd.DataFrame, name: str, tables_dir: Path, index: bool = True,
               floatfmt: str = ".4g") -> None:
    """Write `name`.csv (full precision) and `name`.md (rounded for reading)."""
    df.to_csv(tables_dir / f"{name}.csv", index=index)
    (tables_dir / f"{name}.md").write_text(to_markdown(df, index=index, floatfmt=floatfmt))


def stars(p: float) -> str:
    """Conventional significance markers, used only in display tables."""
    if p < 0.01:
        return "***"
    if p < 0.05:
        return "**"
    if p < 0.10:
        return "*"
    return ""


# ---------------------------------------------------------------------------
# Plot style (shared by every figure)
# ---------------------------------------------------------------------------

# Light-mode values from a colourblind-validated categorical palette; the first
# three series colours are distinguishable from each other under common CVD types.
COLORS = {
    "series1": "#2a78d6",   # blue
    "series2": "#eb6834",   # orange
    "series3": "#1baf7a",   # aqua
    "surface": "#fcfcfb",
    "ink": "#0b0b0b",
    "ink_secondary": "#52514e",
    "muted": "#898781",
    "grid": "#e1e0d9",
    "axis": "#c3c2b7",
    "recession": "#d9d8d2",
    "diverging_neg": "#1c5cab",
    "diverging_mid": "#f0efec",
    "diverging_pos": "#e34948",
}


def apply_plot_style() -> None:
    """Matplotlib defaults sized for slides: large text, thin recessive axes and grid."""
    import matplotlib as mpl

    mpl.rcParams.update({
        "figure.facecolor": COLORS["surface"],
        "axes.facecolor": COLORS["surface"],
        "savefig.facecolor": COLORS["surface"],
        "font.size": 13,
        "axes.titlesize": 15,
        "axes.labelsize": 13,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
        "text.color": COLORS["ink"],
        "axes.labelcolor": COLORS["ink"],
        "axes.edgecolor": COLORS["axis"],
        "axes.linewidth": 0.8,
        "xtick.color": COLORS["ink_secondary"],
        "ytick.color": COLORS["ink_secondary"],
        "axes.grid": True,
        "grid.color": COLORS["grid"],
        "grid.linewidth": 0.8,
        "grid.linestyle": "-",
        "axes.spines.top": False,
        "lines.linewidth": 2.0,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "legend.frameon": False,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    })


def shade_recessions(ax, usrec: pd.Series) -> None:
    """Shade NBER recession months (usrec == 1) on an axis whose x values are timestamps."""
    in_rec = usrec.fillna(0).astype(int)
    starts = in_rec.index[(in_rec == 1) & (in_rec.shift(1, fill_value=0) == 0)]
    ends = in_rec.index[(in_rec == 1) & (in_rec.shift(-1, fill_value=0) == 0)]
    for s, e in zip(starts, ends):
        ax.axvspan(s.start_time, e.end_time, color=COLORS["recession"], alpha=0.8, lw=0, zorder=0)


def sample_label(index: pd.PeriodIndex) -> str:
    return f"{index.min().strftime('%Y-%m')} to {index.max().strftime('%Y-%m')}"
