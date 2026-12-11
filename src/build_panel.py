"""Daily -> monthly aggregation, variable transforms, and first differences.

Main panel: daily series are averaged within each calendar month, matching
BAA10YM (a monthly average of daily values). The end-of-month version
(last available daily value in each month) is kept as a robustness option.

The option-implied transforms (skew_std, var30, m3_proxy) are computed from
the daily values first and then aggregated.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data_sources import RawSeries

# Level variables that must be present in every month of the sample.
REQUIRED_LEVELS = ["baa10y", "vix", "skew_index", "skew_std", "var30", "m3_proxy",
                   "ret_sp", "term_spread", "usrec"]
OPTIONAL_LEVELS = ["gz_spread", "ebp"]
# Variables that get a first difference d_<var> (ret_sp is already a change).
DIFF_VARS = ["baa10y", "vix", "var30", "skew_std", "m3_proxy", "term_spread", "gz_spread", "ebp"]


# ---------------------------------------------------------------------------
# Transforms (applied to daily values)
# ---------------------------------------------------------------------------

def skew_to_std(skew):
    """Standardized risk-neutral skewness from Cboe SKEW: SKEW = 100 - 10 * S."""
    return (100.0 - skew) / 10.0


def vix_to_var30(vix):
    """30-day risk-neutral variance from VIX (annualized vol in percent)."""
    return (vix / 100.0) ** 2 * (30.0 / 365.0)


def third_moment_proxy(skew_std, var30):
    """Approximate unstandardized third moment: skew_std * var30^(3/2).

    An approximation only: SKEW and VIX use different strike ranges and
    methodology, so this product is not an exact risk-neutral third moment.
    """
    return skew_std * var30 ** 1.5


def daily_option_measures(vix: pd.Series, skew: pd.Series) -> pd.DataFrame:
    """Daily vix, skew_index, skew_std, var30, m3_proxy on the union of trading dates.

    m3_proxy is defined only on days where both VIX and SKEW are observed.
    """
    df = pd.concat([vix.rename("vix"), skew.rename("skew_index")], axis=1).sort_index()
    df["skew_std"] = skew_to_std(df["skew_index"])
    df["var30"] = vix_to_var30(df["vix"])
    df["m3_proxy"] = third_moment_proxy(df["skew_std"], df["var30"])
    return df


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def last_complete_month(daily: pd.Series) -> pd.Period:
    """Last calendar month fully covered by a daily series.

    The final month of the series counts as complete only if its last
    observation is on or after the last weekday (Mon-Fri) of that month.
    This is conservative: if the last weekday is an exchange holiday, the
    month is treated as partial until a later observation arrives.
    """
    last_date = daily.dropna().index.max()
    month = last_date.to_period("M")
    last_weekday = pd.bdate_range(month.start_time, month.end_time)[-1]
    return month if last_date >= last_weekday else month - 1


def daily_to_monthly(daily: pd.Series, method: str = "mean") -> pd.Series:
    """Aggregate a daily series to calendar months, dropping a partial final month.

    method = "mean": average of the available daily values in the month.
    method = "eom":  last available daily value in the month.
    """
    s = daily.dropna()
    groups = s.groupby(s.index.to_period("M"))
    if method == "mean":
        monthly = groups.mean()
    elif method == "eom":
        monthly = groups.last()
    else:
        raise ValueError(f"Unknown aggregation method: {method!r}")
    monthly.index.name = "month"
    return monthly[monthly.index <= last_complete_month(s)]


def monthly_series(series: pd.Series) -> pd.Series:
    """Re-index a monthly source series (dated the 1st of the month) by calendar month."""
    s = series.dropna()
    s.index = s.index.to_period("M")
    if s.index.duplicated().any():
        raise ValueError(f"{series.name}: duplicate months in monthly source data")
    s.index.name = "month"
    return s


def monthly_log_return(close: pd.Series) -> pd.Series:
    """Monthly log return from month-end closes: ln(P_t / P_{t-1})."""
    month_end = daily_to_monthly(close, method="eom")
    full_range = pd.period_range(month_end.index.min(), month_end.index.max(), freq="M")
    month_end = month_end.reindex(full_range)
    ret = np.log(month_end).diff()
    ret.index.name = "month"
    return ret.rename("ret_sp")


def add_differences(panel: pd.DataFrame) -> pd.DataFrame:
    """Add d_<var> = var_t - var_{t-1}. The panel must have one row per consecutive month."""
    expected = pd.period_range(panel.index.min(), panel.index.max(), freq="M")
    if not panel.index.equals(expected):
        raise ValueError("Panel index is not a contiguous monthly range; differences would be misaligned.")
    out = panel.copy()
    for var in DIFF_VARS:
        if var in out.columns:
            out[f"d_{var}"] = out[var].diff()
    return out


# ---------------------------------------------------------------------------
# Panel
# ---------------------------------------------------------------------------

def monthly_levels(raw: dict[str, RawSeries], method: str = "mean") -> pd.DataFrame:
    """All level variables by calendar month, over each series' full available history."""
    daily = daily_option_measures(raw["vix"].data, raw["skew_index"].data)
    cols = {"baa10y": monthly_series(raw["baa10y"].data)}
    for name in ["vix", "skew_index", "skew_std", "var30", "m3_proxy"]:
        cols[name] = daily_to_monthly(daily[name], method)
    cols["ret_sp"] = monthly_log_return(raw["sp500"].data)
    cols["term_spread"] = monthly_series(raw["gs10"].data) - monthly_series(raw["tb3ms"].data)
    cols["usrec"] = monthly_series(raw["usrec"].data)
    if "ebp" in raw:
        cols["gz_spread"] = monthly_series(raw["ebp"].data["gz_spread"].rename("gz_spread"))
        cols["ebp"] = monthly_series(raw["ebp"].data["ebp"].rename("ebp"))
    levels = pd.DataFrame(cols)
    levels.index.name = "month"
    return levels


def resolve_sample(levels: pd.DataFrame, cfg: dict) -> tuple[pd.Period, pd.Period]:
    """Sample start and end months; stops with an error if the data do not cover them."""
    first = {c: levels[c].first_valid_index() for c in REQUIRED_LEVELS}
    last = {c: levels[c].last_valid_index() for c in REQUIRED_LEVELS}
    data_start, data_end = max(first.values()), min(last.values())

    start = pd.Period(cfg["sample"]["start"], freq="M")
    if start < data_start:
        raise ValueError(f"Configured start {start} precedes the data: first month per series = {first}")

    end_setting = str(cfg["sample"]["end"])
    if end_setting == "auto":
        end = data_end
    else:
        end = pd.Period(end_setting, freq="M")
        if end > data_end:
            raise ValueError(f"Configured end {end} is later than the last complete month available "
                             f"across required series ({data_end}). Last month per series: {last}")
        if end < data_end:
            print(f"Note: data are complete through {data_end}; config.yaml sample.end = {end} is used.")
    return start, end


def build_monthly_panel(raw: dict[str, RawSeries], cfg: dict, method: str = "mean") -> pd.DataFrame:
    """One row per month from sample start to end, with levels and first differences."""
    levels = monthly_levels(raw, method)
    start, end = resolve_sample(levels, cfg)
    panel = levels.reindex(pd.period_range(start, end, freq="M"))
    panel.index.name = "month"

    gaps = panel[REQUIRED_LEVELS].isna()
    if gaps.any().any():
        missing = {c: [str(m) for m in panel.index[gaps[c]]] for c in REQUIRED_LEVELS if gaps[c].any()}
        raise ValueError(f"Required series have missing months inside the sample: {missing}")

    panel["usrec"] = panel["usrec"].astype(int)
    return add_differences(panel)


def save_panel(panel: pd.DataFrame, path: Path) -> None:
    out = panel.copy()
    out.index = out.index.strftime("%Y-%m")
    out.to_csv(path, index_label="month")


def load_panel(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.index = pd.PeriodIndex(df.pop("month"), freq="M", name="month")
    return df


# ---------------------------------------------------------------------------
# Data-quality tables
# ---------------------------------------------------------------------------

def data_quality_tables(raw: dict[str, RawSeries], cfg: dict, start: pd.Period,
                        end: pd.Period) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Coverage of each raw series, and alignment of VIX and SKEW trading dates.

    Gaps and short months are counted inside the sample window only.
    """
    min_obs = cfg["thresholds"]["min_daily_obs_per_month"]
    window = (start.start_time, end.end_time)
    daily_names = {"vix", "skew_index", "sp500"}

    rows = []
    for name, r in raw.items():
        data = r.data if isinstance(r.data, pd.DataFrame) else r.data.to_frame()
        for col in data.columns:
            s = data[col]
            in_sample = s[(s.index >= window[0]) & (s.index <= window[1])]
            row = {
                "variable": col, "source": r.source, "identifier": r.identifier,
                "raw_file": r.path.name, "download_date": r.download_date,
                "first_date": s.dropna().index.min().date(), "last_date": s.dropna().index.max().date(),
                "n_obs_in_sample": int(in_sample.notna().sum()),
                "n_missing_in_sample": int(in_sample.isna().sum()),
            }
            if name in daily_names:
                obs = in_sample.dropna()
                gaps = obs.index.to_series().diff().dt.days
                row["max_gap_days"] = int(gaps.max())
                row["max_gap_ends_on"] = gaps.idxmax().date()
                counts = obs.groupby(obs.index.to_period("M")).size()
                complete = counts[counts.index <= end]
                row[f"months_below_{min_obs}_obs"] = ", ".join(str(m) for m in complete.index[complete < min_obs])
            rows.append(row)
    coverage = pd.DataFrame(rows).set_index("variable")

    vix = raw["vix"].data.dropna()
    skew = raw["skew_index"].data.dropna()
    vix = vix[(vix.index >= window[0]) & (vix.index <= window[1])]
    skew = skew[(skew.index >= window[0]) & (skew.index <= window[1])]
    only_skew = skew.index.difference(vix.index)
    only_vix = vix.index.difference(skew.index)
    alignment = pd.DataFrame({
        "count": [len(vix.index.intersection(skew.index)), len(only_skew), len(only_vix)],
        "dates": ["", ", ".join(d.strftime("%Y-%m-%d") for d in only_skew),
                  ", ".join(d.strftime("%Y-%m-%d") for d in only_vix)],
    }, index=pd.Index(["both VIX and SKEW", "SKEW only (m3_proxy undefined)",
                       "VIX only (m3_proxy undefined)"], name="trading days"))
    return coverage, alignment
