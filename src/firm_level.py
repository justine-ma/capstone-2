"""Firm level: firm bond spreads and firm equity risk (config.yaml, section `firm_level`).

Data (WRDS, licensed, cached in data/raw/wrds/ and git-ignored):
  - WRDS Bond Returns: monthly spread over Treasuries for each corporate bond (from TRACE);
  - the WRDS bond-to-CRSP link table (bond CUSIP -> CRSP permno, with date ranges);
  - CRSP daily stock returns (crsp.dsf_v2) for the linked firms.

Steps: firm-month spreads from the bonds; volatility, skewness and the 12-month return from
each firm's daily returns; the panel regression of spreads on the equity measures with month
fixed effects and standard errors clustered by firm and month.
"""

from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

WRDS_HOST = "wrds-pgdata.wharton.upenn.edu"
LINK_TABLE = "wrdsapps_link_crsp_bond.bondcrsp_link"
COMMON_STOCK = ("sharetype = 'NS' and securitytype = 'EQTY' and securitysubtype = 'COM' "
                "and usincflg = 'Y'")
# `yield` is the yield to maturity (decimal). t_spread in this table is a bid-ask spread, not a
# credit spread, so it is not used.
BOND_COLUMNS = ["date", "cusip", "conv", "tmt", "amount_outstanding", "offering_amt",
                "rating_num", "rating_cat", "yield", "default_date"]


# ---------------------------------------------------------------------------
# WRDS download (cached)
# ---------------------------------------------------------------------------

def wrds_username() -> str:
    """WRDS username from ~/.pgpass (written by the wrds package at first login), else $WRDS_USERNAME."""
    pgpass = Path.home() / ".pgpass"
    if pgpass.exists():
        for line in pgpass.read_text().splitlines():
            parts = line.split(":")
            if len(parts) >= 5 and parts[0] == WRDS_HOST:
                return parts[3]
    if os.environ.get("WRDS_USERNAME"):
        return os.environ["WRDS_USERNAME"]
    raise RuntimeError("No WRDS login found. Run once in a terminal: "
                       "python -c \"import wrds; wrds.Connection()\" and save the .pgpass file.")


def _equity_start(cfg: dict) -> pd.Timestamp:
    """First daily date needed: the sample start minus enough days for the 12-month return window."""
    return pd.Timestamp(cfg["firm_level"]["sample"]["start"]) - pd.Timedelta(days=400)


def raw_files(root: Path, cfg: dict) -> dict[str, Path]:
    raw = root / cfg["firm_level"]["raw_dir"]
    return {"bonds": raw / "bondret.parquet", "link": raw / "bondcrsp_link.parquet",
            "crsp": raw / "crsp_daily", "info": raw / "pull_info.json"}


def pull_wrds(root: Path, cfg: dict, refresh: bool = False, log=print) -> dict[str, Path]:
    """Download the three WRDS extracts unless cached. CRSP daily is saved one file per year."""
    files = raw_files(root, cfg)
    s = cfg["firm_level"]["sample"]
    first_year, last_year = _equity_start(cfg).year, pd.Timestamp(s["end"]).year
    years = range(first_year, last_year + 1)
    crsp_paths = {y: files["crsp"] / f"{y}.parquet" for y in years}
    todo_bonds = refresh or not files["bonds"].exists()
    todo_link = refresh or not files["link"].exists()
    todo_years = [y for y, p in crsp_paths.items() if refresh or not p.exists()]
    if not (todo_bonds or todo_link or todo_years):
        return files

    import wrds  # only needed for a download
    files["crsp"].mkdir(parents=True, exist_ok=True)
    db = wrds.Connection(wrds_username=wrds_username())
    try:
        if todo_link:
            log("    WRDS bond-CRSP link table ...")
            link = db.raw_sql(f"select cusip, permno, permco, link_startdt, link_enddt from {LINK_TABLE}",
                              date_cols=["link_startdt", "link_enddt"])
            link.to_parquet(files["link"], index=False)
        if todo_bonds:
            log("    WRDS Bond Returns ...")
            bonds = db.raw_sql(
                f"select {', '.join(BOND_COLUMNS)} from wrdsapps_bondret.bondret "
                f"where date between '{s['start']}' and '{s['end']}' and yield is not null",
                date_cols=["date", "default_date"])
            bonds.to_parquet(files["bonds"], index=False)
        for y in todo_years:
            log(f"    CRSP daily {y} ...")
            d = db.raw_sql(
                "select permno, dlycaldt, dlyret, siccd from crsp.dsf_v2 "
                f"where dlycaldt between '{y}-01-01' and '{y}-12-31' and {COMMON_STOCK} "
                f"and permno in (select distinct permno from {LINK_TABLE})",
                date_cols=["dlycaldt"])
            d["permno"] = d["permno"].astype("int32")
            d["dlyret"] = d["dlyret"].astype("float64")
            d.to_parquet(crsp_paths[y], index=False)
    finally:
        db.close()
    info = {"downloaded": dt.date.today().isoformat(), "sample": s, "crsp_years": [first_year, last_year],
            "sources": ["wrdsapps_bondret.bondret", LINK_TABLE, "crsp.dsf_v2"]}
    files["info"].write_text(json.dumps(info, indent=2))
    return files


def pull_info(root: Path, cfg: dict) -> dict:
    """Download date and sources, written by pull_wrds."""
    path = raw_files(root, cfg)["info"]
    return json.loads(path.read_text()) if path.exists() else {}


def load_raw(root: Path, cfg: dict) -> dict[str, pd.DataFrame]:
    files = raw_files(root, cfg)
    crsp = pd.concat([pd.read_parquet(p) for p in sorted(files["crsp"].glob("*.parquet"))], ignore_index=True)
    return {"bonds": pd.read_parquet(files["bonds"]), "link": pd.read_parquet(files["link"]), "crsp": crsp}


# ---------------------------------------------------------------------------
# Firm-month bond spreads
# ---------------------------------------------------------------------------

def _wavg(df: pd.DataFrame, value: str, weight: str, by: list[str]) -> pd.Series:
    """Weighted mean of `value` by group, ignoring rows where the value is missing."""
    ok = df[value].notna()
    num = (df.loc[ok, value] * df.loc[ok, weight]).groupby([df.loc[ok, b] for b in by]).sum()
    den = df.loc[ok, weight].groupby([df.loc[ok, b] for b in by]).sum()
    return num / den


def treasury_curve(raw_dir: Path, cfg: dict, refresh: bool = False) -> pd.DataFrame:
    """Month-end Treasury constant-maturity yields (percent), one column per maturity in years."""
    from src.data_sources import fetch_fred
    cols = {}
    for years, sid in cfg["firm_level"]["bonds"]["treasury_series"].items():
        s = fetch_fred(sid, sid, raw_dir, cfg["sources"]["fred_csv"], refresh=refresh).data.dropna()
        cols[float(years)] = s.groupby(s.index.to_period("M")).last()
    return pd.DataFrame(cols).sort_index(axis=1)


def treasury_at(maturity: pd.Series, month: pd.Series, curve: pd.DataFrame) -> pd.Series:
    """Treasury yield (percent) at each bond's remaining maturity in its month: linear interpolation
    across the maturities observed that month, flat beyond the shortest and longest."""
    out = pd.Series(np.nan, index=maturity.index)
    for m, idx in maturity.groupby(month).groups.items():
        if m not in curve.index:
            continue
        row = curve.loc[m].dropna()
        out.loc[idx] = np.interp(maturity.loc[idx].to_numpy(), row.index.to_numpy(float), row.to_numpy())
    return out


def bond_firm_months(bonds: pd.DataFrame, link: pd.DataFrame, cfg: dict,
                     curve: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Filter bond-months, attach the CRSP permno and average to firm-months.

    Spread (bp) = 10,000 x (yield - Treasury yield at the same remaining maturity / 100).
    Returns the firm-month frame (permno, month, spread, maturity, rating, n_bonds) and the row counts
    after each step, for the sample-construction table."""
    lo, hi = cfg["firm_level"]["bonds"]["maturity_years"]
    b = bonds.copy()
    b["date"] = pd.to_datetime(b["date"])
    steps = [{"step": "bond-months with a yield (WRDS Bond Returns)", "rows": len(b)}]
    b = b[b["conv"].fillna(0) != 1]
    steps.append({"step": "not convertible", "rows": len(b)})
    b = b[b["tmt"].between(lo, hi)]
    steps.append({"step": f"{lo} to {hi} years to maturity", "rows": len(b)})
    b = b[~(b["default_date"].notna() & (b["date"] >= b["default_date"]))]
    steps.append({"step": "before any default", "rows": len(b)})

    m = b.merge(link[["cusip", "permno", "link_startdt", "link_enddt"]], on="cusip", how="inner")
    m = m[(m["date"] >= m["link_startdt"]) & (m["date"] <= m["link_enddt"])]
    # a bond-month matched to more than one firm is ambiguous: dropped
    m = m[~m.duplicated(["cusip", "date"], keep=False)]
    steps.append({"step": "matched to one CRSP firm on that date", "rows": len(m)})

    m["weight"] = m["amount_outstanding"].where(m["amount_outstanding"] > 0, m["offering_amt"])
    m = m[m["weight"] > 0].copy()
    steps.append({"step": "with an amount outstanding (weight)", "rows": len(m)})
    m["month"] = m["date"].dt.to_period("M")
    m["spread"] = 1e4 * (m["yield"] - treasury_at(m["tmt"], m["month"], curve) / 100)
    m = m[m["spread"].notna()]
    m["rating_num"] = m["rating_num"].where(m["rating_num"] > 0)
    by = ["permno", "month"]
    out = pd.DataFrame({"spread": _wavg(m, "spread", "weight", by),
                        "maturity": _wavg(m, "tmt", "weight", by),
                        "rating_avg": _wavg(m, "rating_num", "weight", by),
                        "n_bonds": m.groupby(by).size()})
    out = out.reset_index()
    out["rating"] = out["rating_avg"].round().astype("Int64").astype(str).replace("<NA>", "NR")
    return out, steps


# ---------------------------------------------------------------------------
# Firm-month equity measures from daily returns
# ---------------------------------------------------------------------------

def equity_measures(daily: pd.DataFrame, eq: dict) -> pd.DataFrame:
    """Volatility, skewness and 12-month return on each firm's last trading day of the month.

    `daily`: permno, dlycaldt, dlyret (decimal), siccd. Windows count trading-day rows of the firm;
    missing returns count toward the window but not toward the minimum number of observations."""
    d = daily.sort_values(["permno", "dlycaldt"]).reset_index(drop=True)
    g = d.groupby("permno", sort=False)["dlyret"]
    roll = g.rolling(eq["window_days"], min_periods=eq["min_obs"])
    d["vol"] = roll.std().reset_index(level=0, drop=True) * np.sqrt(252) * 100
    d["skew"] = roll.skew().reset_index(level=0, drop=True)
    d["n_obs"] = roll.count().reset_index(level=0, drop=True)
    logret = np.log1p(d["dlyret"].clip(lower=-1.0))
    ret_sum = logret.groupby(d["permno"], sort=False).rolling(eq["ret12_days"], min_periods=eq["ret12_min_obs"]).sum()
    d["ret12"] = np.expm1(ret_sum.reset_index(level=0, drop=True)) * 100
    d["month"] = d["dlycaldt"].dt.to_period("M")
    last = d.groupby(["permno", "month"], sort=False).tail(1)
    return last[["permno", "month", "dlycaldt", "vol", "skew", "ret12", "n_obs", "siccd"]].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Panel
# ---------------------------------------------------------------------------

PANEL_VARS = ["spread", "vol", "skew", "ret12", "maturity"]


def build_panel(raw: dict[str, pd.DataFrame], cfg: dict,
                curve: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Firm-month panel (before winsorizing) and the sample-construction table."""
    fl = cfg["firm_level"]
    bonds, steps = bond_firm_months(raw["bonds"], raw["link"], cfg, curve)
    steps.append({"step": "firm-months (bond-months averaged by firm)", "rows": len(bonds)})
    eq = equity_measures(raw["crsp"], fl["equity"])
    p = bonds.merge(eq, on=["permno", "month"], how="inner")
    steps.append({"step": "firm-months with CRSP common stock that month", "rows": len(p)})
    sic = p["siccd"]
    drop = np.zeros(len(p), dtype=bool)
    for lo, hi in fl["exclude_sic"]:
        drop |= sic.between(lo, hi).to_numpy()
    p = p[~drop & sic.notna().to_numpy()]
    steps.append({"step": "not financial or utility (SIC)", "rows": len(p)})
    start, end = (pd.Period(pd.Timestamp(fl["sample"][k]), "M") for k in ("start", "end"))
    p = p[(p["month"] >= start) & (p["month"] <= end)]
    p = p.dropna(subset=PANEL_VARS).reset_index(drop=True)
    steps.append({"step": "all regression variables observed (regression sample)", "rows": len(p)})
    construction = pd.DataFrame(steps)
    return p, construction


def winsorize(panel: pd.DataFrame, cols: list[str], q: tuple[float, float]) -> pd.DataFrame:
    """Clip each column at the given quantiles of the frame passed in (pooled)."""
    out = panel.copy()
    for c in cols:
        lo, hi = out[c].quantile(q[0]), out[c].quantile(q[1])
        out[c] = out[c].clip(lo, hi)
    return out


def regression_sample(panel: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    return winsorize(panel, ["spread", "vol", "skew", "ret12"], tuple(cfg["firm_level"]["winsorize"]))


# ---------------------------------------------------------------------------
# Fixed-effects OLS with two-way clustered standard errors
# ---------------------------------------------------------------------------

def demean(X: np.ndarray, groups: list[np.ndarray], tol: float = 1e-10, max_iter: int = 1000) -> np.ndarray:
    """Remove fixed effects by alternating projections (exact in one pass for a single set of groups).
    `groups`: integer codes 0..G-1, one array per set of fixed effects."""
    X = np.array(X, dtype=float, copy=True)
    counts = [np.bincount(g) for g in groups]
    for _ in range(max_iter):
        prev = X.copy()
        for g, n in zip(groups, counts):
            for j in range(X.shape[1]):
                X[:, j] -= (np.bincount(g, weights=X[:, j], minlength=len(n)) / n)[g]
        if len(groups) == 1 or np.max(np.abs(X - prev)) < tol:
            return X
    raise RuntimeError("fixed effects did not converge")


def cluster_cov(X: np.ndarray, u: np.ndarray, clusters: list[np.ndarray]) -> tuple[np.ndarray, int]:
    """Cluster-robust covariance; with two cluster dimensions, V_A + V_B - V_AB (Cameron, Gelbach &
    Miller 2011), each with the small-sample factor G/(G-1) x (N-1)/(N-K). Returns V and min G."""
    n, k = X.shape
    bread = np.linalg.inv(X.T @ X)
    scores = X * u[:, None]

    def one(codes: np.ndarray) -> tuple[np.ndarray, int]:
        codes = pd.factorize(codes)[0] if codes.dtype.kind not in "iu" else codes
        G = int(codes.max()) + 1
        S = np.zeros((G, k))
        np.add.at(S, codes, scores)
        c = G / (G - 1) * (n - 1) / (n - k)
        return c * bread @ (S.T @ S) @ bread, G

    if len(clusters) == 1:
        return one(clusters[0])
    (va, ga), (vb, gb) = one(clusters[0]), one(clusters[1])
    inter = pd.factorize(pd.MultiIndex.from_arrays(clusters))[0]
    vab, _ = one(inter)
    return va + vb - vab, min(ga, gb)


def fe_regression(df: pd.DataFrame, y: str, xs: list[str], categorical: str | None = None,
                  fe: tuple[str, ...] = ("month",), cluster: tuple[str, ...] = ("permno", "month")) -> dict:
    """OLS of y on xs (+ dummies of `categorical`) with fixed effects `fe` absorbed and clustered SEs.

    With firm fixed effects, firms observed in one month only are dropped (they carry no information).
    Standardized coefficient = coefficient x sd(x) / sd(y) on the estimation sample."""
    d = df.dropna(subset=[y] + xs).copy()
    if "permno" in fe:
        d = d[d.groupby("permno")["permno"].transform("size") > 1]
    X = d[xs].astype(float)
    if categorical:
        X = pd.concat([X, pd.get_dummies(d[categorical], prefix=categorical, drop_first=True, dtype=float)], axis=1)
    codes = [pd.factorize(d[f])[0] for f in fe]
    Z = demean(np.column_stack([d[y].to_numpy(float), X.to_numpy()]), codes)
    yt, Xt = Z[:, 0], Z[:, 1:]
    keep = Xt.std(axis=0) > 1e-9          # columns absorbed by the fixed effects
    names = [c for c, k in zip(X.columns, keep) if k]
    Xt = Xt[:, keep]
    beta = np.linalg.solve(Xt.T @ Xt, Xt.T @ yt)
    u = yt - Xt @ beta
    V, g_min = cluster_cov(Xt, u, [pd.factorize(d[c])[0] for c in cluster])
    se = np.sqrt(np.diag(V))
    t = beta / se
    p = 2 * stats.t.sf(np.abs(t), df=g_min - 1)
    coefs = pd.DataFrame({"term": names, "coef": beta, "se": se, "t": t, "p": p}).set_index("term")
    sd_y = d[y].std()
    for c in xs:
        if c in coefs.index:
            coefs.loc[c, "std_coef"] = coefs.loc[c, "coef"] * d[c].std() / sd_y
            coefs.loc[c, "se_std_coef"] = coefs.loc[c, "se"] * d[c].std() / sd_y
            coefs.loc[c, "bp_per_sd"] = coefs.loc[c, "coef"] * d[c].std()
    return {"coefs": coefs, "n": len(d), "n_firms": d["permno"].nunique(), "n_months": d["month"].nunique(),
            "r2_within": 1 - (u @ u) / (yt @ yt), "min_clusters": g_min}


# ---------------------------------------------------------------------------
# Claims F1, F2 and secondary specifications
# ---------------------------------------------------------------------------

XS = ["vol", "skew", "ret12", "maturity"]


def run_firm_level(panel: pd.DataFrame, cfg: dict) -> dict:
    """Main model (claims F1, F2 with Holm) and the secondary specifications (no verdicts)."""
    from statsmodels.stats.multitest import multipletests
    fl, alpha = cfg["firm_level"], cfg["thresholds"]["significance"]
    reg = regression_sample(panel, cfg)
    ig_max = fl["investment_grade_max_rating"]
    rated = pd.to_numeric(reg["rating"], errors="coerce")
    specs = {
        "main": (reg, ("month",)),
        "firm FE": (reg, ("month", "permno")),
        "investment grade": (reg[rated <= ig_max], ("month",)),
        "high yield": (reg[rated > ig_max], ("month",)),
    }
    fits = {name: fe_regression(d, "spread", XS, categorical="rating", fe=fe) for name, (d, fe) in specs.items()}

    rows = []
    for name, f in fits.items():
        for x in ("vol", "skew", "ret12", "maturity"):
            c = f["coefs"].loc[x]
            rows.append({"spec": name, "term": x, "coef": c["coef"], "se": c["se"], "t": c["t"], "p": c["p"],
                         "std_coef": c["std_coef"], "se_std_coef": c["se_std_coef"], "bp_per_sd": c["bp_per_sd"],
                         "N": f["n"], "firms": f["n_firms"], "months": f["n_months"],
                         "r2_within": f["r2_within"]})
    table = pd.DataFrame(rows)

    main = fits["main"]["coefs"]
    claims = []
    for claim, x in (("F1", "vol"), ("F2", "skew")):
        c = main.loc[x]
        claims.append({"claim": claim, "term": x, "expected_sign": fl["expected_signs"][x], "coef": c["coef"],
                       "t": c["t"], "p": c["p"], "std_coef": c["std_coef"], "bp_per_sd": c["bp_per_sd"]})
    claims = pd.DataFrame(claims)
    claims["p_holm"] = multipletests(claims["p"], method="holm")[1]
    claims["sign_as_expected"] = np.sign(claims["coef"]) == claims["expected_sign"]
    claims["verified"] = claims["sign_as_expected"] & (claims["p_holm"] < alpha)
    return {"claims": claims, "table": table, "fits": fits, "sample": reg}


def describe(reg: pd.DataFrame) -> pd.DataFrame:
    """Summary statistics of the regression sample (after winsorizing)."""
    q = reg[PANEL_VARS + ["n_bonds"]].describe(percentiles=[0.01, 0.5, 0.99]).T
    return q[["mean", "std", "1%", "50%", "99%"]].rename(columns={"std": "sd", "50%": "median"})


def monthly_medians(reg: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional medians and firm counts by month, for the time-series figure."""
    g = reg.groupby("month")
    out = g[["spread", "vol", "skew"]].median()
    out["firms"] = g.size()
    return out
