"""Phase 1, Strand A: does the weekly pipeline find the equity-credit link for high-yield credit,
where the literature finds it? (scripts/run_phase1.py)

The weekly panel is extended with alternative credit measures, sampled on the same days:

  ig_loss, hy_loss   -100 * ln(bond ETF / Treasury ETF), dividend-adjusted. The weekly change
                     d_*_loss is minus the bond ETF's log return in excess of the Treasury ETF, in
                     percent: positive = weaker credit, as for a wider spread.
  ig_oas, hy_oas     Bloomberg index option-adjusted spreads, converted from basis points to
                     percentage points (the unit of baa10y). Only when the export files exist.

Every weekly test is then rerun with each credit measure in place of d_baa10y, by changing
`weekly.credit_var` in a copy of the config, so the tests are exactly those of the weekly analysis.
The claims checked (A1-A3) are defined in config.yaml, section phase1.
"""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from src import weekly_analysis as wa
from src.data_sources import RawSeries
from src.utils import ols_hac
from src.weekly_panel import contiguous

BP_PER_PP = 100.0
LABELS = {
    "d_baa10y": "Baa − 10Y (Moody's, FRED)",
    "d_ig_loss": "IG ETF loss (LQD − IEF)",
    "d_hy_loss": "HY ETF loss (HYG − IEI)",
    "d_ig_oas": "IG OAS (Bloomberg)",
    "d_hy_oas": "HY OAS (Bloomberg)",
}
# Pairs compared in claim A3: (investment grade, high yield) built the same way.
A3_PAIRS = [("d_ig_loss", "d_hy_loss"), ("d_ig_oas", "d_hy_oas"), ("d_baa10y", "d_hy_loss")]


# ---------------------------------------------------------------------------
# Credit measures
# ---------------------------------------------------------------------------

def credit_loss_level(bond: pd.Series, treasury: pd.Series) -> pd.Series:
    """-100 * ln(bond / treasury) on the days both closes are observed.

    Its change between two days is -100 * (log return of the bond ETF - log return of the
    Treasury ETF): the percentage loss of a long-corporate, short-Treasury position.
    """
    both = pd.concat([bond.rename("bond"), treasury.rename("treasury")], axis=1, join="inner").dropna()
    return (-100.0 * np.log(both["bond"] / both["treasury"])).rename(None)


def credit_levels(etf_raw: dict[str, RawSeries], oas_raw: dict[str, RawSeries | None], cfg: dict
                  ) -> dict[str, pd.Series]:
    """Daily level series of every available alternative credit measure, keyed by level name."""
    levels = {}
    for name, pair in cfg["phase1"]["high_yield"]["etfs"].items():
        levels[name] = credit_loss_level(etf_raw[pair["bond"]].data, etf_raw[pair["treasury"]].data)
    for name, raw in oas_raw.items():
        if raw is not None:
            levels[name] = raw.data / BP_PER_PP
    return levels


def add_credit_measures(panel: pd.DataFrame, levels: dict[str, pd.Series]) -> pd.DataFrame:
    """Add each level on the weekly sample day and its weekly change d_<name>.

    A week whose sample day has no value of a measure gets NaN for its level, and NaN for the
    change into and out of that week.
    """
    if not contiguous(panel.index):
        raise ValueError("add_credit_measures needs a contiguous weekly panel")
    out = panel.copy()
    days = out["date"]
    for name, series in levels.items():
        values = series.reindex(days.dropna().to_numpy())
        out[name] = np.nan
        out.loc[days.notna(), name] = values.to_numpy()
        out[f"d_{name}"] = out[name].diff()
    return out


def available_measures(panel: pd.DataFrame, cfg: dict) -> list[str]:
    """Credit measures of phase1.high_yield that have data, in the configured order."""
    hy = cfg["phase1"]["high_yield"]
    wanted = list(hy["credit_measures"]) + list(hy["bloomberg_measures"])
    return [c for c in wanted if c in panel.columns and panel[c].notna().any()]


def common_start(panel: pd.DataFrame, credits: list[str]) -> pd.Period:
    """First week in which every credit change in `credits` is observed."""
    observed = panel[credits].notna().all(axis=1)
    if not observed.any():
        raise ValueError(f"No week in which all of {credits} are observed")
    return observed.idxmax()


def measure_span(panel: pd.DataFrame, credit: str) -> tuple[pd.Timestamp, pd.Timestamp, int]:
    obs = panel.loc[panel[credit].notna(), "date"]
    return obs.min(), obs.max(), int(len(obs))


# ---------------------------------------------------------------------------
# Tests for one credit measure
# ---------------------------------------------------------------------------

def with_credit(cfg: dict, credit: str) -> dict:
    """A copy of the config with `weekly.credit_var` replaced."""
    out = copy.deepcopy(cfg)
    out["weekly"]["credit_var"] = credit
    return out


def run_credit_measure(panel: pd.DataFrame, cfg: dict, credit: str) -> dict[str, pd.DataFrame]:
    """The weekly tests with `credit` as the credit variable.

    lead:    claim A1, credit(t+1) on ret_sp(t) and credit(t) (weekly return_lead_check)
    core:    Models A and B for every downside measure (claim A2 uses Model B)
    primary: the three pre-specified weekly families (contemporaneous, both lead directions)
    """
    c = with_credit(cfg, credit)
    lead = wa.return_lead_check(panel, c)
    core = wa.weekly_core(panel, c)
    lps = wa.run_local_projections(panel, c)
    return {"lead": lead, "core": core, "primary": wa.primary_tests(core, lps, c)}


# ---------------------------------------------------------------------------
# Claims A1-A3
# ---------------------------------------------------------------------------

def claim_rows(results: dict[str, dict[str, pd.DataFrame]], cfg: dict, sample: str) -> pd.DataFrame:
    """Claims A1 and A2 for every credit measure in one sample, with the verdict."""
    alpha = cfg["thresholds"]["significance"]
    lead_sign = int(cfg["phase1"]["high_yield"]["lead_expected_sign"])
    holm = bool(cfg["phase1"]["holm_within_family"])
    rows = []
    for credit, res in results.items():
        r = res["lead"].loc["ret_sp"]
        rows.append({"sample": sample, "credit": credit, "claim": "A1", "measure": "ret_sp(t) -> credit(t+1)",
                     "coef": r["coef"], "std_coef": r["std_coef"], "t": r["t"], "p": r["p"], "p_used": r["p"],
                     "expected_sign": lead_sign, "N": int(r["N"])})
        b = res["core"][(res["core"]["model"] == "B") & (res["core"]["term"] == credit)]
        p_used = multipletests(b["p"], method="holm")[1] if holm else b["p"].to_numpy()
        for (_, row), pu in zip(b.iterrows(), p_used):
            rows.append({"sample": sample, "credit": credit, "claim": "A2", "measure": row["dep"],
                         "coef": row["coef"], "std_coef": row["std_coef"], "t": row["t_hac"], "p": row["p"],
                         "p_used": pu, "expected_sign": int(row["expected_sign"]), "N": int(row["N"])})
    out = pd.DataFrame(rows)
    out["sign_as_expected"] = np.sign(out["coef"]) == out["expected_sign"]
    out["verified"] = out["sign_as_expected"] & (out["p_used"] < alpha)
    out["se_std_coef"] = (out["std_coef"] / out["t"]).abs()
    return out


def a3_comparison(claims: pd.DataFrame) -> pd.DataFrame:
    """Claim A3 in the common sample: is the effect larger (in the expected direction) for high yield?

    'Larger' compares expected_sign * standardized coefficient of the high-yield measure with
    that of the investment-grade measure built the same way. Descriptive; no test.
    """
    common = claims[claims["sample"] == "common"]
    rows = []
    for ig, hy in A3_PAIRS:
        if not {ig, hy} <= set(common["credit"]):
            continue
        for (claim, measure), sub in common.groupby(["claim", "measure"], sort=False):
            a, b = sub[sub["credit"] == ig].iloc[0], sub[sub["credit"] == hy].iloc[0]
            s = a["expected_sign"]
            rows.append({"pair": f"{ig} vs {hy}", "claim": claim, "measure": measure,
                         "std_coef_ig": a["std_coef"], "std_coef_hy": b["std_coef"],
                         "hy_larger_in_expected_direction": bool(s * b["std_coef"] > s * a["std_coef"])})
    return pd.DataFrame(rows)


def primary_by_credit(results: dict[str, dict[str, pd.DataFrame]], sample: str) -> pd.DataFrame:
    parts = []
    for credit, res in results.items():
        p = res["primary"].copy()
        p.insert(0, "credit", credit)
        p.insert(0, "sample", sample)
        parts.append(p)
    return pd.concat(parts, ignore_index=True)


def run_strand_a(panel: pd.DataFrame, cfg: dict) -> dict[str, pd.DataFrame]:
    """Every available credit measure, on its own sample and on the common sample."""
    credits = available_measures(panel, cfg)
    start = cfg["phase1"]["high_yield"]["common_sample_start"]
    first = common_start(panel, credits) if str(start) == "auto" else pd.Period(start, freq=panel.index.freq)
    samples = {"own": panel, "common": panel.loc[first:]}

    claims, primary = [], []
    for label, data in samples.items():
        results = {c: run_credit_measure(data, cfg, c) for c in credits}
        claims.append(claim_rows(results, cfg, label))
        primary.append(primary_by_credit(results, label))
    claims = pd.concat(claims, ignore_index=True)

    spans = []
    for label, data in samples.items():
        for c in credits:
            lo, hi, n = measure_span(data, c)
            spans.append({"sample": label, "credit": c, "first_week": lo.date(), "last_week": hi.date(),
                          "weeks_observed": n})
    return {"credits": credits, "common_start": first, "spans": pd.DataFrame(spans), "claims": claims,
            "a3": a3_comparison(claims), "primary": pd.concat(primary, ignore_index=True)}


# ---------------------------------------------------------------------------
# Strand B: spread levels, monthly
# ---------------------------------------------------------------------------

def monthly_means(daily: pd.Series) -> pd.Series:
    """Calendar-month mean of the observed daily values."""
    s = daily.dropna()
    return s.groupby(s.index.to_period("M")).mean()


def levels_panel(monthly: pd.DataFrame, daily: pd.DataFrame, extra_daily: dict[str, pd.Series]) -> pd.DataFrame:
    """The monthly panel plus monthly means of daily vrp and vvix (weekly_panel.daily_frame) and of
    any extra daily series (Bloomberg OAS in pp)."""
    out = monthly.copy()
    for name in ("vrp", "vvix"):
        out[name] = monthly_means(daily[name]).reindex(out.index)
    for name, series in extra_daily.items():
        out[name] = monthly_means(series).reindex(out.index)
    return out


def levels_frame(panel: pd.DataFrame, columns: list[str], how: str) -> pd.DataFrame:
    """`columns` as 12-month changes (how='d12') or levels (how='level'), plus ret12, the
    12-month S&P 500 log return (sum of the monthly log returns ending in month t)."""
    expected = pd.period_range(panel.index.min(), panel.index.max(), freq="M")
    if not panel.index.equals(expected):
        raise ValueError("levels_frame needs a contiguous monthly panel")
    if how not in ("d12", "level"):
        raise ValueError(f"unknown transform {how!r}")
    frame = pd.DataFrame({c: panel[c] - panel[c].shift(12) if how == "d12" else panel[c] for c in columns},
                         index=panel.index)
    frame["ret12"] = panel["ret_sp"].rolling(12, min_periods=12).sum()
    return frame


def _level_row(res, frame, credit, how, claim, term, sign) -> dict:
    r = res.table.loc[term]
    used = frame[[credit] + res.regressors].dropna()
    return {"transform": how, "credit": credit, "claim": claim, "measure": term, "coef": r["coef"],
            "std_coef": r["std_coef"], "t": r["t"], "p": r["p"], "expected_sign": sign, "N": res.nobs,
            "first_month": str(used.index.min()), "last_month": str(used.index.max()),
            "R2": res.r2, "hac_lags": res.hac_lags}


def strand_b(panel: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Claims B1 and B2 for every available credit level and both transforms."""
    lv = cfg["phase1"]["levels"]
    alpha, lags = cfg["thresholds"]["significance"], lv["hac_lags"]
    credits = list(lv["credit_levels"]) + [c for c in lv["bloomberg_levels"]
                                           if c in panel.columns and panel[c].notna().any()]
    xs = [wa.level_of(m) for m in wa.measures(cfg)]
    rows = []
    for how in lv["transforms"]:
        frame = levels_frame(panel, credits + ["var30"] + xs, how)
        for c in credits:
            res = ols_hac(frame, c, ["var30", "ret12"], lags)
            row = _level_row(res, frame, c, how, "B1", "var30", int(lv["variance_expected_sign"]))
            row["p_used"] = row["p"]
            rows.append(row)
            b2 = []
            for m, x in zip(wa.measures(cfg), xs):
                res = ols_hac(frame, c, [x, "var30", "ret12"], lags)
                b2.append(_level_row(res, frame, c, how, "B2", x, wa.expected_sign(cfg, m)))
            p_used = multipletests([r["p"] for r in b2], method="holm")[1] \
                if cfg["phase1"]["holm_within_family"] else [r["p"] for r in b2]
            for r, pu in zip(b2, p_used):
                r["p_used"] = pu
            rows.extend(b2)
    out = pd.DataFrame(rows)
    out["sign_as_expected"] = np.sign(out["coef"]) == out["expected_sign"]
    out["verified"] = out["sign_as_expected"] & (out["p_used"] < alpha)
    return out


# ---------------------------------------------------------------------------
# S&P 500 put skew in place of SKEW (claims P1, P2)
# ---------------------------------------------------------------------------

def with_measures(cfg: dict, measures: dict[str, int]) -> dict:
    """A copy of the config with `weekly.downside_risk_vars` replaced."""
    out = copy.deepcopy(cfg)
    out["weekly"]["downside_risk_vars"] = dict(measures)
    return out


def put_skew_configs(cfg: dict) -> dict[str, dict]:
    """Config copies with put skew alone (the claim) and the comparison measure alone, so that
    neither is Holm-corrected against the other."""
    ps = cfg["phase1"]["put_skew"]
    cmp = ps["comparison_measure"]
    return {"put_skew": with_measures(cfg, {"d_put_skew": int(ps["expected_sign"])}),
            "comparison": with_measures(cfg, {cmp: wa.expected_sign(cfg, cmp)})}


def put_skew_sample(panel: pd.DataFrame, cfg: dict, level: bool) -> pd.DataFrame:
    """Rows from the first observation of put skew. The comparison measure is set to NaN wherever
    put skew is missing, so both are estimated on the same weeks or months."""
    cmp = cfg["phase1"]["put_skew"]["comparison_measure"]
    pairs = [("put_skew", wa.level_of(cmp))] + ([] if level else [("d_put_skew", cmp)])
    out = panel.loc[panel["put_skew"].first_valid_index():].copy()
    for ps_col, cmp_col in pairs:
        out.loc[out[ps_col].isna(), cmp_col] = np.nan
    return out


def _verdicts(out: pd.DataFrame, alpha: float) -> pd.DataFrame:
    """Verdicts without Holm correction (one measure per claim)."""
    out["p_used"] = out["p"]
    out["sign_as_expected"] = np.sign(out["coef"]) == out["expected_sign"]
    out["verified"] = (out["sign_as_expected"] & (out["p"] < alpha)).astype(object)
    out.loc[out["role"] == "comparison", "verified"] = None    # comparison only, no verdict
    return out


def run_put_skew_weekly(panel: pd.DataFrame, cfg: dict) -> dict[str, pd.DataFrame]:
    """Claim P1 for every credit measure, with the comparison measure on the same weeks.

    claims:  credit coefficient in weekly Model B (dependent: d_put_skew, or the comparison measure)
    primary: the three weekly primary families for each, as in the weekly analysis
    """
    sample = put_skew_sample(panel, cfg, level=False)
    credits = available_measures(sample, cfg)
    rows, primary = [], []
    for role, c in put_skew_configs(cfg).items():
        for credit in credits:
            res = run_credit_measure(sample, c, credit)
            b = res["core"][(res["core"]["model"] == "B") & (res["core"]["term"] == credit)].iloc[0]
            rows.append({"role": role, "claim": "P1" if role == "put_skew" else "comparison", "credit": credit,
                         "measure": b["dep"], "coef": b["coef"], "std_coef": b["std_coef"], "t": b["t_hac"],
                         "p": b["p"], "expected_sign": int(b["expected_sign"]), "N": int(b["N"])})
            p = res["primary"].copy()
            p.insert(0, "credit", credit)
            p.insert(0, "role", role)
            primary.append(p)
    claims = _verdicts(pd.DataFrame(rows), cfg["thresholds"]["significance"])
    claims["se_std_coef"] = (claims["std_coef"] / claims["t"]).abs()
    first, last = sample.loc[sample["d_put_skew"].notna(), "date"].agg(["min", "max"])
    return {"claims": claims, "primary": pd.concat(primary, ignore_index=True), "credits": credits,
            "first_week": first, "last_week": last}


def put_skew_levels(panel: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Claim P2 for every credit level and transform, with B1 and the comparison measure on the
    same months. `panel` is the levels panel (levels_panel) with a monthly put_skew column."""
    sample = put_skew_sample(panel, cfg, level=True)
    parts = []
    for role, c in put_skew_configs(cfg).items():
        res = strand_b(sample, c).drop(columns=["sign_as_expected", "verified", "p_used"])
        if role == "comparison":                      # its B1 rows repeat those of the put-skew run
            res = res[res["claim"] == "B2"].assign(role="comparison", claim="comparison")
        else:
            is_b1 = res["claim"] == "B1"
            res = res.assign(role=np.where(is_b1, "B1", "put_skew"), claim=np.where(is_b1, "B1", "P2"))
        parts.append(res)
    return _verdicts(pd.concat(parts, ignore_index=True), cfg["thresholds"]["significance"])


# Post-hoc robustness (config.yaml, phase1.put_skew): is the put-skew result a volatility effect?
ROBUST_WEEKLY = {"d_put_skew": "put skew (vol points)", "d_rel_skew": "relative skew (put skew / ATM vol)",
                 "d_vix": "VIX"}


def put_skew_robustness_weekly(panel: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Contemporaneous Model B (family 1) and credit -> measure at h = 4 (family 2) for put skew,
    relative skew and VIX, on the put-skew weeks. Model B is not reported for VIX, which is nearly
    collinear with the d_var30 control."""
    sample = put_skew_sample(panel, cfg, level=False).assign(d_vix=lambda d: d["vix"].diff())
    rows = []
    for m, label in ROBUST_WEEKLY.items():
        for credit in available_measures(sample, cfg):
            pr = run_credit_measure(sample, with_measures(cfg, {m: 1}), credit)["primary"]
            f1, f2 = (pr[pr["family"].str.startswith(k)].iloc[0] for k in ("1.", "2."))
            rows.append({"measure": label, "credit": credit,
                         "model_B_t": np.nan if m == "d_vix" else f1["t"],
                         "model_B_p": np.nan if m == "d_vix" else f1["p"],
                         "credit_to_measure_h4_t": f2["t"], "credit_to_measure_h4_p": f2["p"]})
    return pd.DataFrame(rows)


def put_skew_robustness_monthly(panel: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """P2 as specified, with relative skew in place of put skew, and with implied volatility
    (sqrt var30) as an extra control. `panel` is the levels panel with put_skew and rel_skew."""
    lv = cfg["phase1"]["levels"]
    sample = put_skew_sample(panel, cfg, level=True).assign(vol30=lambda d: np.sqrt(d["var30"]))
    credits = list(lv["credit_levels"]) + [c for c in lv["bloomberg_levels"]
                                           if c in sample.columns and sample[c].notna().any()]
    specs = {"P2 as specified": ("put_skew", []), "relative skew": ("rel_skew", []),
             "put skew + implied vol control": ("put_skew", ["vol30"])}
    rows = []
    for how in lv["transforms"]:
        frame = levels_frame(sample, credits + ["var30", "vol30", "put_skew", "rel_skew"], how)
        for c in credits:
            for label, (x, extra) in specs.items():
                r = ols_hac(frame, c, [x, "var30", *extra, "ret12"], lv["hac_lags"]).table.loc[x]
                rows.append({"transform": how, "credit": c, "spec": label, "std_coef": r["std_coef"],
                             "t": r["t"], "p": r["p"]})
    return pd.DataFrame(rows)
