# credit-skew-topdown

Central research question:

> Is weaker aggregate credit associated with higher priced downside risk in the S&P 500,
> beyond what volatility explains, and does one market lead the other?

The code downloads public data (FRED, Cboe, Yahoo Finance, Federal Reserve Board) and builds a
monthly panel. It then runs descriptive, contemporaneous, lead-lag, VAR/Granger, stress-episode and
robustness analyses, and writes tables, figures and an auto-generated results summary.

A second, weekly analysis (`scripts/run_weekly.py`) samples every variable on the same day each
week and adds two downside-risk measures (variance risk premium, VVIX), local projections and an
out-of-sample forecast comparison. See "Weekly analysis" below.

- Results: [reports/results_summary.md](reports/results_summary.md) (monthly) and
  [reports/results_summary_weekly.md](reports/results_summary_weekly.md) (weekly), both auto-generated
- Flags, data issues and open questions: [reports/notes_for_review.md](reports/notes_for_review.md)
- Step-by-step walkthrough of the whole analysis: [notebooks/credit_skew_notebook.ipynb](notebooks/credit_skew_notebook.ipynb)

## Setup and run

Python 3.11+.

```
pip install -r requirements.txt
python scripts/run_all.py            # downloads (cached), builds the panel, writes every output
python scripts/run_all.py --refresh  # downloads every source again
python scripts/run_weekly.py         # weekly analysis (about 1 minute; --skip-forecasts skips step 4)
python scripts/run_phase1.py         # Phase 1: high yield, spread levels, put skew (about 45 s; +20 s to rebuild put skew)
python scripts/run_firm_level.py     # firm level: bond spreads vs stock risk (WRDS login needed; ~4 min first download, then ~30 s)
python scripts/make_writeup_figures.py  # figures for reports/final_writeup_draft.md (after the runs above; ~15 s)
pytest
```

Raw downloads are cached in `data/raw/` with the download date in the filename
(`fred_BAA10YM_2026-10-29.csv`, ...). A re-run uses the newest cached file for each source and
downloads nothing unless `--refresh` is passed. Downloads that fail stop the run with an error;
no data are simulated or substituted. The one exception is the spec's documented fallback: Yahoo
`^SKEW` is used if the Cboe SKEW CSV is unavailable.

`pytest` runs unit tests on hand-built series (transforms, aggregation, differencing, lead-lag
timing). It also checks the built panel; those panel tests are skipped until `run_all.py` has run.

### Step-by-step notebook

`notebooks/credit_skew_notebook.ipynb` redoes the data processing and every analysis one step at a
time. Each step is written out in pandas/statsmodels, with its intermediate output and short
commentary. Section 5 also reproduces the Newey-West standard errors by hand. The notebook:

- reads the same `config.yaml` and cached raw files as `run_all.py`, and writes no files;
- ends most sections with a check that its results equal those of the `src/` modules;
- is saved with its outputs. To rerun it, open it in Jupyter or VS Code with a kernel that has
  `requirements.txt` installed and run all cells, or run:

```
jupyter nbconvert --to notebook --execute --inplace notebooks/credit_skew_notebook.ipynb
```

## Data sources (verified 2026-10-29)

| Variable | Source | Identifier | URL / ticker | Check on 2026-10-29 |
|---|---|---|---|---|
| Baa - 10Y Treasury spread | FRED | `BAA10YM` | `https://fred.stlouisfed.org/graph/fredgraph.csv?id=BAA10YM` | OK, monthly, 1953-04 to 2026-09 |
| VIX | FRED | `VIXCLS` | same endpoint, `id=VIXCLS` | OK, daily, 1990-01-02 to 2026-10-28 |
| 10Y Treasury yield | FRED | `GS10` | same endpoint, `id=GS10` | OK, monthly, to 2026-09 |
| 3M T-bill | FRED | `TB3MS` | same endpoint, `id=TB3MS` | OK, monthly, to 2026-09 |
| NBER recessions | FRED | `USREC` | same endpoint, `id=USREC` | OK, monthly, to 2026-09 |
| Cboe SKEW | Cboe | SKEW | `https://cdn.cboe.com/api/global/us_indices/daily_prices/SKEW_History.csv` | **Verified**: OK, daily, 1990-01-02 to 2026-10-28 (columns `DATE` MM/DD/YYYY, `SKEW`) |
| SKEW fallback | Yahoo Finance | `^SKEW` | yfinance | OK (not used: Cboe worked) |
| S&P 500 price index | Yahoo Finance | `^GSPC` | yfinance | OK, daily from 1989-12-01. The first request was rate-limited; the code retries |
| Baa - 10Y spread, daily (weekly analysis) | FRED | `BAA10Y` | same endpoint, `id=BAA10Y` | OK on 2026-11-23, daily, 1986-01-02 to 2026-11-19 |
| VVIX (weekly analysis) | Cboe | VVIX | `https://cdn.cboe.com/api/global/us_indices/daily_prices/VVIX_History.csv` (redirects to `cdn-api.cboe.com`) | OK on 2026-11-23, daily, 2006-03-06 to 2026-11-20; used from 2007-01 (notes F2) |
| Bond ETFs (Phase 1) | Yahoo Finance | `LQD`, `IEF`, `HYG`, `IEI` | yfinance, `Adj Close` (dividend-adjusted) | OK on 2026-11-24; LQD/IEF from 2002-07-30, HYG from 2007-04-11, IEI from 2007-01-11 |
| HY / IG index OAS (Phase 1, optional) | Bloomberg terminal, manual export | `LF98TRUU`, `LUACTRUU` | see "Phase 1" below | daily from 2002-09-17; FRED's ICE BofA spreads start 2023-11-21 only |
| Corporate bond yields, bond-CRSP link, CRSP daily stock returns (firm level) | WRDS (`wrdsapps_bondret.bondret`, `wrdsapps_link_crsp_bond.bondcrsp_link`, `crsp.dsf_v2`) | see "Firm level" below | `wrds` Python package, login from `~/.pgpass` | bonds 2002-07 to 2025-12; CRSP daily to 2025-12; licensed, git-ignored (`data/raw/wrds/`) |
| Treasury constant-maturity yields (firm level) | FRED | `DGS1` ... `DGS30` | fredgraph CSV | month-end values; 30-year missing 2002-02 to 2006-02 |
| SPX option closes (Phase 1, optional) | end-of-day files supplied by the supervisor (SpiderRock format) | SPX standard monthly options, 0-93 days | `data/raw/manual/spx_options/YYYY.csv` | 2014-01-02 to 2026-11-13; licensed, git-ignored |
| GZ spread, EBP (optional) | Federal Reserve Board | EBP CSV | `https://www.federalreserve.gov/econres/notes/feds-notes/ebp_csv.csv` | **Verified**: OK, monthly, 1973-01 to 2026-09 (columns `date, gz_spread, ebp, est_prob`) |

Notes on the endpoints:

- FRED's CSV endpoint needs no API key. Current files leave missing values blank; older files used
  `.`. Both are read as missing.
- FRED did not answer requests that sent a custom `User-Agent` header (read timeout), and answered
  at once with the `requests` default. The code therefore sends no custom header.
- FRED `SP500` is not used (only about 10 years of history).

## Sample

- Start: **1990-01** (first month of VIX and SKEW; both daily histories start on 1990-01-02).
- End: **2026-09**, the last complete calendar month across all required series as of the
  2026-10-29 download. Daily data run to 2026-10-28, so October 2026 is partial and dropped.
- Both dates are in `config.yaml`. `sample.end: auto` uses the latest complete month in the data.
  An explicit end later than the data allow stops the run with an error.

## Sign conventions

- **Weaker credit** means `d_baa10y > 0`.
- **More downside skew** means `d_skew_std < 0` and `d_m3_proxy < 0`.

## Variables (`data/processed/monthly_panel.csv`)

Daily series are aggregated by **monthly averaging**, to match BAA10YM, which is itself a monthly
average of daily values. An end-of-month version (`monthly_panel_eom.csv`) is built for the
robustness check. The option-implied transforms are computed from **daily** values and then
aggregated.

| Column | Definition |
|---|---|
| `baa10y` | BAA10YM, percentage points |
| `vix` | monthly mean of daily VIXCLS |
| `skew_index` | monthly mean of daily Cboe SKEW |
| `skew_std` | `(100 - SKEW) / 10`, standardized risk-neutral skewness (typically negative) |
| `var30` | `(VIX/100)^2 * 30/365`, 30-day risk-neutral variance |
| `m3_proxy` | `skew_std * var30^(3/2)`, an **approximation** to the unstandardized third moment. SKEW and VIX use different strike ranges and methodology, so the product is not an exact third moment. Defined only on days with both VIX and SKEW. |
| `ret_sp` | monthly log return of `^GSPC` from month-end closes (price index, no dividends) |
| `term_spread` | `GS10 - TB3MS` |
| `usrec` | NBER recession indicator (plot shading only) |
| `gz_spread`, `ebp` | optional, Federal Reserve Board (config `ebp.enabled`) |
| `d_<var>` | first difference, `var_t - var_{t-1}`, for baa10y, vix, var30, skew_std, m3_proxy, term_spread, gz_spread, ebp |

A month counts as complete for a daily series when the series reaches the last weekday of that
month. If that weekday is an exchange holiday, the rule is conservative: the month is treated as
partial until a later observation arrives.

## Analyses

All regressions use Newey-West (Bartlett kernel) standard errors from statsmodels, with no
small-sample correction and normal p-values. Lag = `floor(4*(T/100)^(2/9))` with T the number of
observations in each regression (5 for the full sample). An integer in `config.yaml` overrides
the rule. Tables report the coefficient, HAC t, p-value, N, R², and the standardized coefficient
(all variables z-scored, computed as `coef * sd(x)/sd(y)` on the estimation sample).

| Module | Contents |
|---|---|
| `src/data_sources.py` | one function per source, with caching |
| `src/build_panel.py` | daily -> monthly, transforms, differences, data-quality tables |
| `src/descriptives.py` | time-series plots, summary statistics, correlations, persistence (AR(1), ADF), standardization check |
| `src/regressions.py` | Models A/B/C, lead-lag regressions with HAC Wald tests, robustness runs |
| `src/var_analysis.py` | VAR lag selection (BIC, max 6; AIC reported), pairwise Granger tests (VAR F-test and HAC Wald) |
| `src/episodes.py` | stress-episode table and figure |
| `src/report.py` | writes `reports/results_summary.md` |
| `src/utils.py` | config, HAC OLS helper, table output, plot style (not in the original spec layout; shared helpers) |

### Adding a new downside-risk measure

The analysis modules read the credit variable, the volatility control and the downside-risk
variables from `config.yaml` (`credit_var`, `volatility_control`, `downside_risk_vars`,
`episodes.variables`). To add a series such as OptionMetrics BKM skewness:

1. add its level and `d_` columns to the monthly panel in `build_panel.py`;
2. list `d_<name>` under `downside_risk_vars` (and the level under `episodes.variables` if wanted).

The core regressions, lead-lag tests, VAR/Granger tests, standardization check, correlations,
persistence table, robustness runs and the summary then include it without code changes. Only the
three named time-series plots (a)-(c) are specific to `skew_std` and `m3_proxy`.

## Weekly analysis

`python scripts/run_weekly.py` reads the `weekly` section of `config.yaml`. That section, including the
primary tests, was written before any weekly result was computed.

1. **Weekly panel** (`src/weekly_panel.py`, `data/processed/weekly_panel.csv`). Weeks end on Wednesday.
   Every variable is sampled on the last day of the week on which daily `BAA10Y`, VIX, SKEW and the
   S&P 500 are all observed, so weekly changes are differences of point-in-time values on the same
   dates (no overlap between weeks, unlike changes in monthly averages; notes B1). Sample 1990-01-03 to
   2026-10-28, 1,922 weeks.
2. **Downside-risk measures**: `skew_std` and `m3_proxy` as before, plus the variance risk premium
   `vrp = VIX² - rv` (`rv` = annualized realized variance of daily S&P 500 log returns over the trailing
   21 trading days, %²) and `vvix` (Cboe VVIX, from 2007). The config records the credit-coefficient
   sign each measure's hypothesis predicts.
3. **Inference** (`src/weekly_analysis.py`): Models A/B; three pre-specified families of primary tests
   with a Holm correction across measures; local projections (h = 0..12 weeks, both directions);
   state dependence (high-VIX weeks); a 1990-2007 vs 2009-end break test; rolling 5-year
   coefficients; robustness (Friday weeks, common 2007+ sample).
4. **Out-of-sample forecasts** (`src/forecasting.py`): next-week changes, benchmark vs. benchmark plus
   the other market's lags, linear regression and gradient-boosted trees (scikit-learn), expanding
   window; Clark-West and Diebold-Mariano tests.

Outputs: `reports/results_summary_weekly.md`, `reports/tables/weekly_*`, `reports/figures/weekly_*`.
Implementation choices and flags: `reports/notes_for_review.md`, section F.

## Phase 1: verifying the literature

`python scripts/run_phase1.py` reads the `phase1` section of `config.yaml`. The claims, their expected
signs and the rule for "verified" (expected sign and p < 0.05, Holm-corrected within a family) were
written there before any Phase 1 data were downloaded.

- **Strand A, high yield (weekly)** (`src/phase1.py`): reruns the weekly tests with other credit
  measures in place of `d_baa10y`: bond-ETF credit losses (minus the weekly log return of LQD over
  IEF, and of HYG over IEI, in percent) and, when the export files exist, Bloomberg index OAS. Claims:
  A1 equity returns lead credit; A2 weaker credit goes with more priced downside risk (weekly Model B);
  A3 both larger for high yield. Each measure runs on its own sample and on the common 2007-04+ sample.
- **Strand B, spread levels (monthly)**: Baa - 10Y, GZ spread and EBP (and Bloomberg OAS, if present)
  on implied variance (B1) and on each downside measure beyond implied variance (B2), in 12-month
  changes and in levels.
- **S&P 500 put skew (weekly and monthly, 2014+)** (`src/spx_options.py`): when
  `data/raw/manual/spx_options/` exists, a daily 30-day put skew (25-delta put minus at-the-money implied
  volatility) is built from the option files and replaces SKEW in A2 (claim P1) and B2 (claim P2), with
  SKEW on the same weeks and months for comparison. The daily series is cached in
  `data/processed/spx_put_skew_daily.csv` (rebuilt when an option file or the module changes).

Outputs: `reports/results_phase1.md`, `reports/tables/phase1_*`, `reports/figures/phase1_*.png`,
`data/processed/phase1_weekly_panel.csv`. Notes: `reports/notes_for_review.md`, section G. The weekly
panel and the put-skew cache contain licensed data and are git-ignored.

### Bloomberg export (optional)

The index spreads are licensed and not public before 2023, so they come from a terminal. They are
read from `data/raw/manual/`, which git ignores; do not commit or publish them.

1. On a Bloomberg terminal, open Excel with the Bloomberg add-in.
2. In cell A1 of an empty sheet enter `=BDH("LF98TRUU Index","INDEX_OAS_TSY_BP","1/1/1990","")`
   (Bloomberg US Corporate High Yield: dates in column A, option-adjusted spread in basis points in column B).
3. Save the sheet as CSV to `data/raw/manual/bloomberg_LF98TRUU_oas.csv`.
4. Repeat with `LUACTRUU Index` (Bloomberg US Corporate, investment grade) and save it to
   `data/raw/manual/bloomberg_LUACTRUU_oas.csv`.
5. If the formula returns `#N/A`, load `LF98TRUU Index` on the terminal, type `FLDS`, search for "OAS",
   and use the option-adjusted spread to Treasuries field instead.

Header rows, blank rows and `#N/A` values are ignored. Then rerun `python scripts/run_phase1.py`.

## Firm level: bond spreads and stock risk

`python scripts/run_firm_level.py` reads the `firm_level` section of `config.yaml`, written on
2026-12-11 before any firm-level data were downloaded (`src/firm_level.py`). OptionMetrics was not
available, so the firm's stock risk is measured from past daily returns, not option prices.

- **Data:** WRDS Bond Returns (month-end yields of corporate bonds, from TRACE), matched to CRSP firms
  with the WRDS link table. Spread = yield minus the Treasury yield at the same remaining maturity (FRED
  constant-maturity curve). The table's `t_spread` column is a bid-ask spread and is not used.
- **Panel:** one row per firm and month, 2002-07 to 2025-12; spreads averaged over the firm's bonds by
  amount outstanding; financials and utilities excluded. Volatility and skewness from the past 126
  trading days of the firm's daily returns.
- **Claims:** F1, spreads rise with stock volatility; F2, beyond volatility, more negative skewness goes
  with wider spreads. Month and rating fixed effects; standard errors clustered by firm and by month.

The first run downloads about 75 MB from WRDS (about 4 minutes) and needs a saved WRDS login: run
`python -c "import wrds; wrds.Connection()"` once in a terminal and let it create `~/.pgpass`. The
download and the firm panel are licensed and git-ignored; do not commit or publish them.

Outputs: `reports/results_firm_level.md`, `reports/tables/firm_level_*`,
`reports/figures/firm_level_*.png`. Notes: `reports/notes_for_review.md`, section G6.

## Outputs

- `reports/figures/*.png`: time series (a)-(c), correlations, standardization check, episodes.
- `reports/tables/*.csv` plus a `.md` copy of each.
- `reports/results_summary.md`: auto-generated; do not edit by hand.
- `reports/notes_for_review.md`: written by the implementer.

## Planned next stage (not implemented)

Replace or supplement `skew_std` and `m3_proxy` with series estimated from OptionMetrics SPX options:

- 30-day BKM (Bakshi-Kapadia-Madan) risk-neutral skewness;
- risk-neutral tail probability P(S_T < 0.9 S_0), from the slope of put prices in strike.

They will enter the monthly panel as new columns and reuse every analysis module unchanged (see
"Adding a new downside-risk measure").
