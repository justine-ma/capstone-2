"""Daily -> weekly panel for the weekly analysis (scripts/run_weekly.py).

Every variable is sampled on the same day each week: the last day of the week on
which BAA10Y, VIX, SKEW and the S&P 500 are all observed (usually the week-ending
weekday). A weekly change is then the difference of two point-in-time values taken
on the same dates for every variable. Consecutive changes share no daily moves, unlike
changes in monthly averages (notes_for_review.md, item B1).

A week with no common day (e.g. the SKEW gap of 20-29 September 2000) is kept as a
row of missing values, so the weekly index stays contiguous and shifts stay aligned.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.build_panel import daily_option_measures
from src.data_sources import RawSeries

TRADING_DAYS_PER_YEAR = 252

# Daily series that must all be observed on a sample day.
CORE_DAILY = ["baa10y", "vix", "skew_index", "sp500"]
# Daily level variables carried into the weekly panel (values on the sample day).
LEVEL_VARS = ["baa10y", "vix", "skew_index", "skew_std", "var30", "m3_proxy", "rv", "vrp", "vvix", "sp500"]
# Levels that must be present in every week that has a sample day, and weekly flows that
# must be present whenever this week and the previous one both have a sample day.
REQUIRED_LEVELS = ["baa10y", "vix", "skew_index", "skew_std", "var30", "m3_proxy", "rv", "vrp", "sp500"]
REQUIRED_FLOWS = ["ret_sp", "rv_week"]
# Variables that get a weekly change d_<var>.
DIFF_VARS = ["baa10y", "vix", "var30", "skew_std", "m3_proxy", "vrp", "vvix"]


# ---------------------------------------------------------------------------
# Daily measures
# ---------------------------------------------------------------------------

def daily_log_returns(close: pd.Series) -> pd.Series:
    """Log return between consecutive trading days."""
    return np.log(close.dropna()).diff()


def realized_variance(close: pd.Series, window: int) -> pd.Series:
    """Annualized realized variance in percent squared over the trailing `window` trading days.

    rv(t) = (252 / window) * sum of r(s)^2 for the `window` daily log returns ending on day t,
    times 1e4, so it is on the same scale as VIX^2. Undefined until `window` returns exist.
    """
    r2 = daily_log_returns(close) ** 2
    return r2.rolling(window, min_periods=window).sum() * (TRADING_DAYS_PER_YEAR / window) * 1e4


def variance_risk_premium(vix: pd.Series, rv: pd.Series) -> pd.Series:
    """VIX^2 minus trailing realized variance, both annualized in percent squared.

    This is the Bollerslev-Tauchen-Zhou (2009) construction with daily rather than
    intraday returns. It is positive when options price more variance than has recently
    been realized.
    """
    return vix ** 2 - rv


def daily_frame(raw: dict[str, RawSeries], rv_window: int, vvix_start: pd.Timestamp) -> pd.DataFrame:
    """All daily inputs on the union of their dates.

    Columns: baa10y, vix, skew_index, skew_std, var30, m3_proxy, sp500, rv, vrp, vvix.
    VVIX before `vvix_start` is dropped (see config.yaml, weekly.vvix_start).
    """
    options = daily_option_measures(raw["vix"].data, raw["skew_index"].data)
    close = raw["sp500"].data.rename("sp500")
    vvix = raw["vvix"].data.rename("vvix")
    df = pd.concat([raw["baa10y"].data.rename("baa10y"), options, close,
                    realized_variance(close, rv_window).rename("rv"),
                    vvix[vvix.index >= vvix_start]], axis=1).sort_index()
    df["vrp"] = variance_risk_premium(df["vix"], df["rv"])
    df.index.name = "date"
    return df


# ---------------------------------------------------------------------------
# Weekly sampling
# ---------------------------------------------------------------------------

def week_freq(week_ending: str) -> str:
    return f"W-{week_ending.upper()}"


def contiguous(index: pd.PeriodIndex) -> bool:
    """True if a PeriodIndex runs over consecutive periods without gaps."""
    return index.equals(pd.period_range(index.min(), index.max(), freq=index.freq))


def weekly_sample_days(daily: pd.DataFrame, week_ending: str) -> pd.Series:
    """The sample day of every week: the last day on which all CORE_DAILY series are observed.

    Index: every week (Period W-<day>) from the first to the last; NaT for a week with no
    common day. A partial final week (its last common day before the week-ending weekday)
    is dropped. As in the monthly rule, a final week whose week-ending weekday is a holiday
    is treated as partial until a later observation arrives.
    """
    freq = week_freq(week_ending)
    days = daily.index[daily[CORE_DAILY].notna().all(axis=1)]
    last = pd.Series(days, index=days.to_period(freq)).groupby(level=0).max()
    out = last.reindex(pd.period_range(last.index.min(), last.index.max(), freq=freq))
    out.index.name = "week"
    if out.iloc[-1] < out.index[-1].end_time.normalize():
        out = out.iloc[:-1]
    return out.rename("date")


def weekly_levels(daily: pd.DataFrame, sample_days: pd.Series) -> pd.DataFrame:
    """Level variables on each week's sample day, plus the weekly S&P 500 return and realized variance.

    ret_sp(t)  = ln(P_t / P_{t-1}) between consecutive sample days.
    rv_week(t) = 1e4 * sum of squared daily log returns after the previous sample day up to and
                 including this one (not annualized). Both are missing if either week has no sample day.
    """
    valid = sample_days.notna()
    levels = pd.DataFrame(np.nan, index=sample_days.index, columns=LEVEL_VARS)
    levels.loc[valid, LEVEL_VARS] = daily.loc[sample_days[valid].to_numpy(), LEVEL_VARS].to_numpy()
    levels.insert(0, "date", sample_days)

    levels["ret_sp"] = np.log(levels["sp500"]).diff()
    cum_r2 = (daily_log_returns(daily["sp500"]) ** 2).fillna(0.0).cumsum()
    cum_at_day = pd.Series(np.nan, index=sample_days.index)
    cum_at_day[valid] = cum_r2.loc[sample_days[valid].to_numpy()].to_numpy()
    levels["rv_week"] = cum_at_day.diff() * 1e4
    return levels


def add_weekly_differences(panel: pd.DataFrame) -> pd.DataFrame:
    """Add d_<var> = var_t - var_{t-1}. The weekly index must be contiguous."""
    if not contiguous(panel.index):
        raise ValueError("Weekly panel index is not contiguous; differences would be misaligned.")
    out = panel.copy()
    for var in DIFF_VARS:
        out[f"d_{var}"] = out[var].diff()
    return out


def resolve_weekly_sample(sample_days: pd.Series, sample_cfg: dict, week_ending: str,
                          strict: bool = True) -> tuple[pd.Period, pd.Period]:
    """First and last week of the sample.

    With strict=True an explicit end later than the last complete week stops with an error.
    With strict=False (alternative week endings in the robustness checks) the end is clipped
    to the last complete week on or before the configured end date.
    """
    freq = week_freq(week_ending)
    data_start, data_end = sample_days.index.min(), sample_days.index.max()
    start = pd.Period(sample_cfg["start"], freq=freq)
    if start < data_start:
        raise ValueError(f"Configured weekly start {start} precedes the data ({data_start}).")
    if str(sample_cfg["end"]) == "auto":
        return start, data_end
    end = pd.Period(sample_cfg["end"], freq=freq)
    if end > data_end:
        if strict:
            raise ValueError(f"Configured weekly end {end} is later than the last complete week {data_end}.")
        # The week containing the configured end date runs past it; use the last complete week before it.
        end = min(data_end, end if end.end_time.normalize() <= pd.Timestamp(sample_cfg["end"]) else end - 1)
    return start, end


def build_weekly_panel(raw: dict[str, RawSeries], cfg: dict, week_ending: str | None = None,
                       strict: bool = True) -> pd.DataFrame:
    """One row per week from the configured start to end: sample date, levels, returns, changes."""
    w = cfg["weekly"]
    week_ending = week_ending or w["week_ending"]
    daily = daily_frame(raw, w["rv_window_days"], pd.Timestamp(w["vvix_start"]))
    days = weekly_sample_days(daily, week_ending)
    start, end = resolve_weekly_sample(days, w["sample"], week_ending, strict)

    levels = weekly_levels(daily, days)
    has_day = levels["date"].notna()
    both_days = has_day & has_day.shift(1, fill_value=False)
    levels = levels.loc[start:end]
    checks = [(c, has_day.loc[start:end]) for c in REQUIRED_LEVELS] + \
             [(c, both_days.loc[start:end]) for c in REQUIRED_FLOWS]
    missing = {c: [str(p.end_time.date()) for p in levels.index[mask & levels[c].isna()]]
               for c, mask in checks if (mask & levels[c].isna()).any()}
    if missing:
        raise ValueError(f"Required weekly variables are missing: {missing}")
    return add_weekly_differences(levels)


# ---------------------------------------------------------------------------
# Files and data quality
# ---------------------------------------------------------------------------

def save_weekly_panel(panel: pd.DataFrame, path: Path) -> None:
    out = panel.copy()
    out.index = [p.end_time.strftime("%Y-%m-%d") for p in out.index]
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    out.to_csv(path, index_label="week_ending")


def load_weekly_panel(path: Path, week_ending: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    df.index = pd.PeriodIndex(df.pop("week_ending"), freq=week_freq(week_ending), name="week")
    return df


def weekly_data_quality(panel: pd.DataFrame, daily: pd.DataFrame, week_ending: str) -> pd.DataFrame:
    """Counts of weeks without a sample day, sample days moved off the week-ending weekday,
    and missing VVIX on sample days after its start date."""
    has_day = panel["date"].notna()
    week_end_day = pd.Series([p.end_time.normalize() for p in panel.index], index=panel.index)
    shifted = has_day & (panel["date"] != week_end_day)
    vvix_live = has_day & (panel["date"] >= daily["vvix"].first_valid_index())
    vvix_missing = vvix_live & panel["vvix"].isna()
    in_window = daily.loc[panel["date"].min():panel["date"].max()]
    rows = [
        ("weeks in sample", int(len(panel)), ""),
        ("weeks without a common day (all variables missing)", int((~has_day).sum()),
         ", ".join(str(p.end_time.date()) for p in panel.index[~has_day])),
        (f"weeks sampled before their {week_ending} (holiday)", int(shifted.sum()), ""),
        ("weeks with VVIX missing on the sample day (after vvix_start)", int(vvix_missing.sum()),
         ", ".join(str(d.date()) for d in panel.loc[vvix_missing, "date"])),
        ("in-sample days with VIX but no BAA10Y (bond-market holidays)",
         int((in_window["vix"].notna() & in_window["baa10y"].isna()).sum()), ""),
    ]
    return pd.DataFrame(rows, columns=["check", "count", "weeks / dates"]).set_index("check")
