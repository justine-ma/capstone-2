"""Daily 30-day S&P 500 put skew from end-of-day SPX option files (config.yaml, phase1.put_skew).

Input: one CSV per year in phase1.put_skew.option_dir, end-of-day standard (monthly) SPX options
with SpiderRock's column names. Used columns: okey_date (expiration), okey_cp (Put/Call),
tradingDate, srVol (fitted implied volatility at the strike), de (delta), years (time to
expiration in years) and error (0 = no pricing error).

Construction, per trading day:
  1. puts with error 0, srVol > 0 and delta strictly between -1 and 0, in expirations at least
     min_days_to_expiry calendar days out;
  2. per expiration, srVol interpolated linearly in delta at put_delta (iv_put) and atm_delta (iv_atm),
     only if the observed deltas span both targets; an expiration with iv_put <= iv_atm is dropped
     as a failed surface fit;
  3. 30-day values by linear interpolation in total variance (iv^2 x years) between the two
     nearest eligible expirations, extrapolated when both lie beyond the target;
  4. put_skew = 100 x (iv_put - iv_atm), volatility points.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ["okey_date", "okey_cp", "tradingDate", "srVol", "de", "years", "error"]
DELTA_BOUNDS = (-0.99, -0.01)   # drops deep in-the-money puts (delta near -1) and zero-delta strikes


def eligible_puts(df: pd.DataFrame, min_days: int) -> pd.DataFrame:
    """Step 1: puts usable for the interpolation."""
    dte = (df["okey_date"] - df["tradingDate"]).dt.days
    keep = ((df["okey_cp"] == "Put") & (df["error"] == 0) & (df["srVol"] > 0) & (df["years"] > 0)
            & df["de"].between(*DELTA_BOUNDS) & (dte >= min_days))
    return df.loc[keep, ["tradingDate", "okey_date", "years", "de", "srVol"]]


def iv_at_delta(deltas: np.ndarray, vols: np.ndarray, target: float) -> float:
    """srVol interpolated linearly in delta at `target`; NaN unless the deltas span the target."""
    order = np.argsort(deltas)
    d, v = deltas[order], vols[order]
    if d[0] > target or d[-1] < target:
        return np.nan
    # Equal deltas (rounded to 4 decimals in the files): average their volatilities.
    d_u, inv = np.unique(d, return_inverse=True)
    v_u = np.bincount(inv, weights=v) / np.bincount(inv)
    return float(np.interp(target, d_u, v_u))


def expiry_ivs(puts: pd.DataFrame, put_delta: float, atm_delta: float) -> pd.DataFrame:
    """Step 2: one row per trading day and expiration with iv_put, iv_atm and years to expiration."""
    rows = []
    for (day, expiry), g in puts.groupby(["tradingDate", "okey_date"], sort=True):
        d, v = g["de"].to_numpy(), g["srVol"].to_numpy()
        rows.append({"date": day, "expiry": expiry, "years": float(g["years"].median()),
                     "iv_put": iv_at_delta(d, v, put_delta), "iv_atm": iv_at_delta(d, v, atm_delta)})
    out = pd.DataFrame(rows, columns=["date", "expiry", "years", "iv_put", "iv_atm"]).dropna(subset=["iv_put", "iv_atm"])
    # An S&P 500 put wing at or below the at-the-money volatility marks a failed surface fit
    # (one expiration-day in 2014-2026: 2021-08-04, September expiry).
    return out[out["iv_put"] > out["iv_atm"]]


def interpolate_total_variance(years: np.ndarray, vols: np.ndarray, target_years: float) -> float:
    """Implied volatility at `target_years` from two (years, vol) points, linear in total variance."""
    (t1, t2), (v1, v2) = years, vols
    w1, w2 = v1 ** 2 * t1, v2 ** 2 * t2
    w = w1 + (w2 - w1) * (target_years - t1) / (t2 - t1)
    return float(np.sqrt(w / target_years)) if w > 0 else np.nan


def constant_maturity(ivs: pd.DataFrame, target_days: int) -> pd.DataFrame:
    """Step 3: per day, iv_put and iv_atm at the target maturity from the two nearest expirations."""
    target = target_days / 365.0
    rows = []
    for day, g in ivs.groupby("date", sort=True):
        g = g.drop_duplicates("years")
        if len(g) < 2:
            continue
        below, above = g[g["years"] <= target], g[g["years"] > target]
        pair = pd.concat([below.nlargest(1, "years"), above.nsmallest(1, "years")]) \
            if len(below) and len(above) else g.nsmallest(2, "years")
        pair = pair.sort_values("years")
        t = pair["years"].to_numpy()
        rows.append({"date": day,
                     "iv_put": interpolate_total_variance(t, pair["iv_put"].to_numpy(), target),
                     "iv_atm": interpolate_total_variance(t, pair["iv_atm"].to_numpy(), target),
                     "near_days": round(t[0] * 365), "far_days": round(t[1] * 365)})
    columns = ["date", "iv_put", "iv_atm", "near_days", "far_days"]
    out = pd.DataFrame(rows, columns=columns).set_index("date")
    out["put_skew"] = 100.0 * (out["iv_put"] - out["iv_atm"])
    return out


def build_year(path: Path, ps: dict) -> pd.DataFrame:
    df = pd.read_csv(path, usecols=COLUMNS, parse_dates=["okey_date", "tradingDate"])
    puts = eligible_puts(df, int(ps["min_days_to_expiry"]))
    ivs = expiry_ivs(puts, float(ps["put_delta"]), float(ps["atm_delta"]))
    out = constant_maturity(ivs, int(ps["target_days"]))
    out["file"] = path.name
    out["trading_days_in_file"] = df["tradingDate"].nunique()
    return out


def build_put_skew(option_dir: Path, ps: dict) -> pd.DataFrame:
    files = sorted(option_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No option CSV files in {option_dir}")
    daily = pd.concat([build_year(f, ps) for f in files]).sort_index()
    if daily.index.duplicated().any():
        raise ValueError("The same trading day appears in more than one option file")
    daily.index.name = "date"
    return daily


def load_put_skew(root: Path, cfg: dict, refresh: bool = False) -> pd.DataFrame | None:
    """The daily put-skew frame, from the cache unless an option file or this module is newer, or
    refresh is set. None when the option folder does not exist."""
    ps = cfg["phase1"]["put_skew"]
    option_dir, cache = root / ps["option_dir"], root / ps["cache"]
    if not option_dir.is_dir():
        return None
    newest = max([f.stat().st_mtime for f in option_dir.glob("*.csv")] + [Path(__file__).stat().st_mtime])
    if not refresh and cache.exists() and cache.stat().st_mtime > newest:
        return pd.read_csv(cache, index_col="date", parse_dates=["date"])
    daily = build_put_skew(option_dir, ps)
    cache.parent.mkdir(parents=True, exist_ok=True)
    daily.to_csv(cache)
    return daily


def coverage_table(daily: pd.DataFrame) -> pd.DataFrame:
    """Per file: trading days, days with a put-skew value, and the distribution of put_skew."""
    g = daily.groupby("file")
    return pd.DataFrame({
        "trading_days_in_file": g["trading_days_in_file"].first(),
        "days_with_value": g["put_skew"].count(),
        "first_day": g.apply(lambda x: x.index.min().date(), include_groups=False),
        "last_day": g.apply(lambda x: x.index.max().date(), include_groups=False),
        "put_skew_mean": g["put_skew"].mean(),
        "put_skew_min": g["put_skew"].min(),
        "put_skew_max": g["put_skew"].max(),
        "iv_atm_mean": 100 * g["iv_atm"].mean(),
        "extrapolated_days": g.apply(lambda x: int((x["near_days"] > 30).sum()), include_groups=False),
    })
