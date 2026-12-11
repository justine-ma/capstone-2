"""Download functions, one per data source, with caching in data/raw/.

Each raw file is saved as downloaded, with the download date in its filename,
e.g. `fred_BAA10YM_2026-10-29.csv`. If a cached file exists, the most recent
one is used and nothing is downloaded, unless `refresh=True`.

Every function parses from the file on disk, so cached and fresh runs follow
the same code path. A failed download raises `DataDownloadError`; no data are
ever simulated or substituted, except the documented SKEW fallback to the same
index on Yahoo Finance.
"""

from __future__ import annotations

import datetime as dt
import re
import time
from dataclasses import dataclass
from io import StringIO
from pathlib import Path

import pandas as pd
import requests

HTTP_TIMEOUT_SECONDS = 60
YAHOO_ATTEMPTS = 3
YAHOO_RETRY_WAIT_SECONDS = 20


class DataDownloadError(RuntimeError):
    """A source could not be downloaded or did not have the expected format."""


@dataclass
class RawSeries:
    """A parsed raw series plus where it came from."""

    name: str                 # variable name used in this project
    data: pd.Series | pd.DataFrame
    source: str               # e.g. "FRED"
    identifier: str           # e.g. "BAA10YM"
    url: str
    path: Path
    download_date: str        # YYYY-MM-DD, taken from the cached filename


# ---------------------------------------------------------------------------
# Caching helpers
# ---------------------------------------------------------------------------

_DATE_SUFFIX = re.compile(r"_(\d{4}-\d{2}-\d{2})\.csv$")


def _latest_cached(raw_dir: Path, prefix: str) -> Path | None:
    """Most recent `prefix_YYYY-MM-DD.csv` in raw_dir, or None."""
    candidates = sorted(p for p in raw_dir.glob(f"{prefix}_*.csv") if _DATE_SUFFIX.search(p.name))
    return candidates[-1] if candidates else None


def _download_date(path: Path) -> str:
    return _DATE_SUFFIX.search(path.name).group(1)


def _new_cache_path(raw_dir: Path, prefix: str) -> Path:
    return raw_dir / f"{prefix}_{dt.date.today().isoformat()}.csv"


def _http_get_csv(url: str) -> str:
    """GET a CSV and check that the response is not an HTML error page."""
    # Uses the default requests User-Agent: on 2026-10-29 FRED left requests with a
    # custom User-Agent string unanswered (read timeout) while the default one worked.
    try:
        response = requests.get(url, timeout=HTTP_TIMEOUT_SECONDS)
        response.raise_for_status()
    except requests.RequestException as exc:
        raise DataDownloadError(f"Download failed for {url}: {exc}") from exc
    text = response.text
    if text.lstrip().lower().startswith(("<!doctype", "<html")):
        raise DataDownloadError(f"{url} returned HTML instead of CSV; the URL may have changed.")
    return text


# ---------------------------------------------------------------------------
# FRED
# ---------------------------------------------------------------------------

def fetch_fred(series_id: str, name: str, raw_dir: Path, url_template: str,
               refresh: bool = False) -> RawSeries:
    """One FRED series from the fredgraph CSV endpoint (no API key).

    FRED marks missing values either with '.' (older files) or with an empty
    field (current files); both are read as NaN.
    """
    prefix = f"fred_{series_id}"
    url = url_template.format(series_id=series_id)
    path = None if refresh else _latest_cached(raw_dir, prefix)
    if path is None:
        text = _http_get_csv(url)
        path = _new_cache_path(raw_dir, prefix)
        path.write_text(text)

    df = pd.read_csv(path, na_values=[".", ""])
    if series_id not in df.columns:
        raise DataDownloadError(f"{path.name}: expected a column '{series_id}', found {list(df.columns)}")
    date_col = df.columns[0]     # 'observation_date' (current) or 'DATE' (older files)
    series = pd.Series(pd.to_numeric(df[series_id], errors="raise").values,
                       index=pd.to_datetime(df[date_col]), name=name)
    series.index.name = "date"
    return RawSeries(name, series, "FRED", series_id, url, path, _download_date(path))


# ---------------------------------------------------------------------------
# Yahoo Finance
# ---------------------------------------------------------------------------

def _yahoo_history(ticker: str, start: str) -> pd.DataFrame:
    """Daily history from yfinance, retrying on empty results (rate limits)."""
    import yfinance as yf

    last_error = None
    for attempt in range(1, YAHOO_ATTEMPTS + 1):
        try:
            hist = yf.Ticker(ticker).history(start=start, auto_adjust=False, actions=False)
            if not hist.empty:
                return hist
            last_error = "empty result"
        except Exception as exc:  # yfinance raises several exception types
            last_error = repr(exc)
        if attempt < YAHOO_ATTEMPTS:
            time.sleep(YAHOO_RETRY_WAIT_SECONDS * attempt)
    raise DataDownloadError(f"Yahoo Finance download failed for {ticker} after "
                            f"{YAHOO_ATTEMPTS} attempts: {last_error}")


def fetch_yahoo_close(ticker: str, name: str, start: str, raw_dir: Path,
                      refresh: bool = False, column: str = "Close") -> RawSeries:
    """Daily closing values for a Yahoo Finance ticker (e.g. ^GSPC).

    `column="Adj Close"` gives closes adjusted for dividends and splits (total-return prices,
    needed for bond ETFs, whose monthly distributions would otherwise appear as price drops).
    """
    prefix = f"yahoo_{ticker.lstrip('^')}"
    path = None if refresh else _latest_cached(raw_dir, prefix)
    if path is None:
        hist = _yahoo_history(ticker, start)
        # yfinance returns a timezone-aware index (America/New_York, midnight);
        # dropping the timezone keeps the trading date.
        hist.index = hist.index.tz_localize(None).normalize()
        hist.index.name = "Date"
        path = _new_cache_path(raw_dir, prefix)
        hist.to_csv(path)

    df = pd.read_csv(path, parse_dates=["Date"])
    if column not in df.columns:
        raise DataDownloadError(f"{path.name}: no '{column}' column, found {list(df.columns)}")
    series = pd.Series(df[column].values, index=df["Date"], name=name).dropna()
    series.index.name = "date"
    url = f"https://finance.yahoo.com/quote/{ticker}"
    return RawSeries(name, series, "Yahoo Finance", ticker, url, path, _download_date(path))


# ---------------------------------------------------------------------------
# Cboe indices (SKEW, VVIX)
# ---------------------------------------------------------------------------

def fetch_cboe_daily(index_id: str, name: str, url: str, raw_dir: Path,
                     refresh: bool = False) -> RawSeries:
    """Daily history of a Cboe index from its CSV (columns DATE in MM/DD/YYYY, <index_id>)."""
    prefix = f"cboe_{index_id}"
    path = None if refresh else _latest_cached(raw_dir, prefix)
    if path is None:
        text = _http_get_csv(url)
        path = _new_cache_path(raw_dir, prefix)
        path.write_text(text)

    df = pd.read_csv(path)
    if list(df.columns[:2]) != ["DATE", index_id]:
        raise DataDownloadError(f"{path.name}: expected columns DATE, {index_id}; found {list(df.columns)}")
    series = pd.Series(pd.to_numeric(df[index_id], errors="raise").values,
                       index=pd.to_datetime(df["DATE"], format="%m/%d/%Y"), name=name)
    series.index.name = "date"
    return RawSeries(name, series, "Cboe", index_id, url, path, _download_date(path))


def fetch_cboe_skew(url: str, raw_dir: Path, refresh: bool = False) -> RawSeries:
    """Cboe SKEW index daily history (columns DATE in MM/DD/YYYY, SKEW)."""
    return fetch_cboe_daily("SKEW", "skew_index", url, raw_dir, refresh)


def fetch_skew(cfg: dict, raw_dir: Path, refresh: bool = False) -> RawSeries:
    """SKEW from Cboe; if Cboe fails, the same index from Yahoo Finance (^SKEW).

    The fallback is reported on the console and recorded as the source in the
    results summary.
    """
    cboe_url = cfg["sources"]["cboe_skew_csv"]
    fallback = cfg["sources"]["yahoo_skew_fallback"]
    start = pd.Period(cfg["sample"]["start"], freq="M").start_time.strftime("%Y-%m-%d")
    if not refresh and _latest_cached(raw_dir, "cboe_SKEW") is None \
            and _latest_cached(raw_dir, f"yahoo_{fallback.lstrip('^')}") is not None:
        # An earlier run already had to use the fallback; keep using that file.
        raw = fetch_yahoo_close(fallback, "skew_index", start, raw_dir, refresh=False)
    else:
        try:
            raw = fetch_cboe_skew(cboe_url, raw_dir, refresh)
        except DataDownloadError as exc:
            print(f"WARNING: Cboe SKEW download failed ({exc}). Falling back to Yahoo Finance {fallback}.")
            raw = fetch_yahoo_close(fallback, "skew_index", start, raw_dir, refresh=True)
    _check_skew_scale(raw)
    return raw


# Range of SKEW under the original methodology (SKEW = 100 - 10 * S); 1990-2026 values lie in
# roughly 101-184. Cboe decided in July 2025 to change the methodology and recalculate the
# history (effective date not yet announced as of 2026-10-29). A recalculated series on a
# different scale would make skew_std = (100 - SKEW)/10 invalid, so stop instead.
SKEW_PLAUSIBLE_RANGE = (80.0, 250.0)


def _check_skew_scale(raw: RawSeries) -> None:
    lo, hi = SKEW_PLAUSIBLE_RANGE
    s = raw.data.dropna()
    outside = s[(s < lo) | (s > hi)]
    if len(outside):
        raise DataDownloadError(
            f"{raw.path.name}: {len(outside)} SKEW values outside [{lo}, {hi}] "
            f"(e.g. {outside.index[0].date()}: {outside.iloc[0]}). Cboe may have changed the SKEW "
            "methodology; check before using the transform skew_std = (100 - SKEW) / 10.")


# ---------------------------------------------------------------------------
# Federal Reserve Board: GZ spread and excess bond premium
# ---------------------------------------------------------------------------

def fetch_ebp(url: str, raw_dir: Path, refresh: bool = False) -> RawSeries:
    """Monthly GZ credit spread and excess bond premium (columns date, gz_spread, ebp, est_prob)."""
    prefix = "frb_ebp"
    path = None if refresh else _latest_cached(raw_dir, prefix)
    if path is None:
        text = _http_get_csv(url)
        path = _new_cache_path(raw_dir, prefix)
        path.write_text(text)

    df = pd.read_csv(path)
    missing = {"date", "gz_spread", "ebp"} - set(df.columns)
    if missing:
        raise DataDownloadError(f"{path.name}: missing columns {sorted(missing)}; found {list(df.columns)}")
    frame = df.set_index(pd.to_datetime(df["date"]))[["gz_spread", "ebp"]].astype(float)
    frame.index.name = "date"
    return RawSeries("gz_spread, ebp", frame, "Federal Reserve Board", "GZ spread / EBP",
                     url, path, _download_date(path))


# ---------------------------------------------------------------------------
# Everything the panel needs
# ---------------------------------------------------------------------------

FRED_SERIES = {          # FRED id -> project variable name
    "BAA10YM": "baa10y",
    "VIXCLS": "vix",
    "GS10": "gs10",
    "TB3MS": "tb3ms",
    "USREC": "usrec",
}


def _sp500_start(cfg: dict) -> str:
    """One month before the monthly sample start, so the first monthly return can be computed."""
    first_month = pd.Period(cfg["sample"]["start"], freq="M")
    return (first_month - 1).start_time.strftime("%Y-%m-%d")


def fetch_all(cfg: dict, raw_dir: Path, refresh: bool = False) -> dict[str, RawSeries]:
    """Download (or load from cache) every source in the spec."""
    raw: dict[str, RawSeries] = {}
    for series_id, name in FRED_SERIES.items():
        raw[name] = fetch_fred(series_id, name, raw_dir, cfg["sources"]["fred_csv"], refresh)

    raw["skew_index"] = fetch_skew(cfg, raw_dir, refresh)
    raw["sp500"] = fetch_yahoo_close(cfg["sources"]["yahoo_sp500"], "sp500", _sp500_start(cfg), raw_dir, refresh)

    if cfg["ebp"]["enabled"]:
        raw["ebp"] = fetch_ebp(cfg["sources"]["ebp_csv"], raw_dir, refresh)
    return raw


def fetch_weekly_sources(cfg: dict, raw_dir: Path, refresh: bool = False) -> dict[str, RawSeries]:
    """Daily sources for the weekly panel: daily BAA10Y, VIX, SKEW, S&P 500, VVIX, plus USREC for plots.

    VIX, SKEW, the S&P 500 and USREC are the same cached files as the monthly pipeline uses.
    The S&P 500 history starts a month before the sample, which also covers the 21 trading
    days of returns needed for the first week's realized variance.
    """
    w = cfg["weekly"]
    fred_url = cfg["sources"]["fred_csv"]
    return {
        "baa10y": fetch_fred(w["sources"]["fred_baa10y_daily"], "baa10y", raw_dir, fred_url, refresh),
        "vix": fetch_fred("VIXCLS", "vix", raw_dir, fred_url, refresh),
        "skew_index": fetch_skew(cfg, raw_dir, refresh),
        "sp500": fetch_yahoo_close(cfg["sources"]["yahoo_sp500"], "sp500", _sp500_start(cfg), raw_dir, refresh),
        "vvix": fetch_cboe_daily("VVIX", "vvix", w["sources"]["cboe_vvix_csv"], raw_dir, refresh),
        "usrec": fetch_fred("USREC", "usrec", raw_dir, fred_url, refresh),
    }


def fetch_phase1_sources(cfg: dict, raw_dir: Path, refresh: bool = False) -> dict[str, RawSeries]:
    """Dividend-adjusted daily closes of the bond ETFs in phase1.high_yield.etfs, keyed by ticker."""
    out: dict[str, RawSeries] = {}
    for pair in cfg["phase1"]["high_yield"]["etfs"].values():
        for ticker in (pair["bond"], pair["treasury"]):
            if ticker not in out:
                out[ticker] = fetch_yahoo_close(ticker, ticker, _sp500_start(cfg), raw_dir, refresh,
                                                column="Adj Close")
    return out


def load_manual_series(path: Path, name: str, source: str, identifier: str) -> RawSeries | None:
    """A hand-exported daily series (e.g. from a Bloomberg terminal): two columns, date and value.

    Header rows, blank rows and non-numeric values (Bloomberg's "#N/A N/A") are dropped.
    Returns None if the file does not exist. The file is never modified.
    """
    if not path.exists():
        return None
    df = pd.read_csv(path, header=None, usecols=[0, 1], names=["date", "value"], dtype=str)
    dates = pd.to_datetime(df["date"], errors="coerce", format="mixed")
    values = pd.to_numeric(df["value"].str.replace(",", ""), errors="coerce")
    keep = dates.notna() & values.notna()
    if keep.sum() == 0:
        raise DataDownloadError(f"{path}: no rows with a date and a numeric value")
    series = pd.Series(values[keep].to_numpy(), index=pd.DatetimeIndex(dates[keep], name="date"),
                       name=name).sort_index()
    if series.index.duplicated().any():
        raise DataDownloadError(f"{path}: duplicate dates")
    stamp = dt.date.fromtimestamp(path.stat().st_mtime).isoformat()
    return RawSeries(name, series, source, identifier, "", path, stamp)
