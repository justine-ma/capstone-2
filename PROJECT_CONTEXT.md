# Project context: credit spreads and S&P 500 option-implied downside risk

Handover for an AI agent picking up this capstone project. State as of **2026-12-11**. The repository
is the source of truth for code and numbers; this file explains how the project got here, what the
results mean, and how to work with the user.

---

## 1. The project in brief

**Original question:** is weaker aggregate credit (wider Baa − Treasury spread) associated with more
priced downside risk in S&P 500 options, beyond what volatility explains, and does one market lead the
other?

**Answer so far:**
- **Market level:** there is no robust skew link with the Cboe SKEW index; the few significant results
  have the opposite sign.
- **Replications:** they work where the literature is strong. Stock returns lead credit, and spreads
  move with implied volatility.
- **Put skew (better measure, 2014+):** spreads track the *price* of downside protection at 12-month
  horizons, but not the scale-free *shape* of the skew.
- **Firm level (2002–2025, stock-return measures; no firm option data):** firms with more volatile
  stocks have much wider bond spreads (t = 20.7), but stock-return skewness adds nothing beyond
  volatility. Same pattern as the market level: the credit link runs through volatility, not the
  shape of the tail. Option-implied firm skew, where Cremers, Driessen, Maenhout & Weinbaum (2008)
  find an effect, remains untested.

---

## 2. Status and timeline

- **Deadline:** as of 2026-11-24 the user said "less than four weeks left", so it falls around late
  December 2026. The exact date is not recorded; ask the user.
- **Done:**
  - monthly analysis;
  - weekly analysis;
  - Phase 1 Strand A (high yield, weekly);
  - Phase 1 Strand B (spread levels, monthly);
  - S&P 500 put-skew tests (claims P1/P2 plus robustness checks);
  - firm-level strand with WRDS bond spreads and CRSP stock-return measures (claims F1/F2, 2026-12-11).
- **Not done:**
  - the write-up. Recommended: start now; the existing results are final.
- **Git:**
  - the repository has **no commits**; everything is untracked;
  - do not commit unless the user asks.

---

## 3. Working with this user

1. **Priorities.** Simplicity and significance over breadth; the user said "prioritize simplicity
   and significance". Recommend one option rather than surveying many.
2. **Pre-specify tests.**
   - Every claim, expected sign and the rule for "verified" goes into `config.yaml` *before* the
     regression is run. Each section carries a dated comment saying so.
   - Analyses added after seeing results must be labelled **post-hoc**, in config comments and in
     the report.
   - Keep this discipline.
3. **Report honestly.**
   - Null and wrong-sign results are reported as such.
   - Don't overclaim. An earlier framing by the assistant called the high-yield and spread-level
     skew links "established" in the literature; they are extensions, not replications (see §6).
4. **Writing style.** Plain language. Emails to the professor should sound like the user: simple,
   natural sentences; phrases like "test out" and "backtrack to our original idea" are theirs.
5. **Licensed data never goes into git or onto the web.**
   - It covers Bloomberg exports, the SPX option files, and anything derived from them.
   - It also covers WRDS downloads (bond yields, CRSP returns) and the firm panel built from them.
   - Git-ignored paths: `data/raw/manual/`, `data/raw/wrds/`, `data/processed/phase1_weekly_panel.csv`,
     `data/processed/spx_put_skew_daily.csv`, `data/processed/firm_level_panel.parquet`.
   - Tables of regression coefficients and figures are fine.
6. **Privacy.** Do not put the user's personal details (name, email) into documents or requests to
   outside services; use placeholders such as `[Your name]`.
7. **Environment.**
   - Use `/Users/justine/.conda/envs/capstone/bin/python`.
   - Run scripts **from the repository root**.
   - A different repository (`../capstone`) is also importable as `src`. A script run from another
     directory silently imports the wrong code; use `PYTHONPATH=<repo root>` if needed.
   - Tests: `python -m pytest -q` (48 pass).
8. **Professor and data.**
   - The supervisor does not pull data himself; another person pulls OptionMetrics-type data for
     him.
   - The user has NYU WRDS access (CRSP, Compustat, TRACE, WRDS Bond Returns, Markit) but **no
     OptionMetrics**. The login is saved in `~/.pgpass`; `src/firm_level.py` reads the username from
     there, so no credentials go in the repository.

---

## 4. How the project evolved

1. **Monthly analysis** (`scripts/run_all.py`, results in `reports/results_summary.md`).
   - Sample: 1990-01 to 2026-09, monthly averages of daily data.
   - Credit: `d_baa10y`.
   - Measures:
     - `skew_std = (100 − SKEW)/10` (more negative = more left skew);
     - `var30 = (VIX/100)² × 30/365`;
     - `m3_proxy = skew_std × var30^1.5` (an approximation of the third moment).
   - Analyses:
     - Models A (credit + S&P 500 return), B (adds `d_var30`) and C (adds the term spread);
     - lead-lag regressions;
     - VAR/Granger tests;
     - stress episodes;
     - robustness checks;
     - Newey-West standard errors.
2. **Weekly analysis** (`scripts/run_weekly.py`, results in `reports/results_summary_weekly.md`).
   - Sample: weeks ending Wednesday, 1990-01-03 to 2026-10-28 (1,922 weeks).
   - Point-in-time sampling on the last day each week on which all series are observed.
   - Adds two measures:
     - VRP = VIX² − 21-day realized variance;
     - VVIX.
   - Adds local projections, state dependence, a structural break test, rolling coefficients and
     out-of-sample forecasts.
   - Three pre-specified primary families, each Holm-corrected:
     1. contemporaneous Model B;
     2. credit → measure at h = 4 weeks;
     3. measure → credit at h = 4 weeks.
3. **Literature review and pivot.** No market-level result, so the project moved to reproducing
   established relationships in three strands: **high yield**, **spread levels** and **individual
   firms**. The last is the original idea agreed with the professor and needs firm-level option
   data.
4. **Phase 1** (`scripts/run_phase1.py`, results in `reports/results_phase1.md`; config section
   `phase1`).
   - **Strand A (high yield, weekly).**
     - Reruns the weekly tests with five credit measures:
       - Baa − 10Y;
       - investment-grade ETF loss (LQD − IEF) and high-yield ETF loss (HYG − IEI);
       - Bloomberg investment-grade and high-yield index OAS.
     - Claims:
       - A1: equity returns lead credit;
       - A2: credit goes with priced downside risk in Model B (Holm across the 4 measures);
       - A3: both larger for high yield (descriptive).
     - Each measure runs on its own sample and on the common sample from 2007-04-18.
   - **Strand B (spread levels, monthly).**
     - Credit levels: Baa, GZ spread, excess bond premium (EBP), and both Bloomberg OAS.
     - Claims:
       - B1: `credit ~ var30 + ret12`;
       - B2: `credit ~ X + var30 + ret12` for each downside measure X.
     - Transforms: 12-month changes (primary) and levels (robustness); HAC with 24 lags.
   - **Put skew (2014+).**
     - Measure: 30-day 25-delta put minus at-the-money implied volatility, from the SPX option files
       (`src/spx_options.py`). It replaces SKEW.
     - Claims:
       - P1: weekly Model B;
       - P2: monthly `credit ~ put_skew + var30 + ret12`.
     - SKEW is run on the same weeks and months for comparison.
     - Post-hoc robustness: relative skew (put skew / at-the-money volatility), an extra implied
       volatility control, and VIX as a response.
5. **Firm level** (`scripts/run_firm_level.py`, results in `reports/results_firm_level.md`; config
   section `firm_level`, written 2026-12-11 before any firm data were downloaded).
   - OptionMetrics was unavailable, so firm stock risk comes from past daily returns (CRSP), not
     options. The Minneapolis Fed route was checked first and ruled out (§9).
   - Panel: firm-months 2002-07 to 2025-12. Spread = bond yield minus the Treasury yield at the same
     maturity (FRED curve), averaged over the firm's bonds by amount outstanding (WRDS Bond Returns,
     matched to CRSP). Volatility and skewness from the past 126 trading days. Financials and
     utilities excluded.
   - Model: spread on volatility, skewness, 12-month return and maturity; month and rating fixed
     effects; standard errors clustered by firm and month.
   - Claims: F1, volatility coefficient > 0; F2, skewness coefficient < 0; Holm across the two.
     Secondary, no verdicts: firm fixed effects, investment-grade and high-yield subsamples.
   - **Correction made before any regression:** WRDS Bond Returns' `t_spread` is a *bid-ask* spread,
     not a credit spread. The spec first named it; it was replaced by yield minus Treasury and
     documented in `config.yaml`.

---

## 5. Results (key numbers; full tables in `reports/tables/`)

**Monthly (1990–2026)**
- **Credit and skew:**
  - When spreads widen, `skew_std` *rises*, i.e. less left skew: Model B coefficient +0.34,
    t = 2.61. This is the wrong sign.
  - `m3_proxy` is negative in Model A (t = −2.72) but turns positive once `d_var30` is controlled
    (t = 2.82).
- **Standardization check:** `skew_std` rises with VIX (t = 2.67), i.e. **SKEW falls when VIX
  rises**. This mechanically produces the wrong-sign results.
- **Lead-lag:** `d_baa10y` leads `d_skew_std` by one month (p = 0.010); the reverse is not
  significant (p = 0.61).

**Weekly (1990–2026)**
- **Family 1 (contemporaneous):** only VRP is significant, with the wrong sign (Holm p = 0.034).
- **Family 2 (credit → measure):** nothing significant.
- **Family 3 (measure → credit):** VVIX → narrower spreads (Holm p = 0.003); hard to interpret.
- **Stock returns lead Baa:** t = −4.67.
- **Out-of-sample forecasts:** gains are tiny. Credit → `skew_std` raises out-of-sample R² by 0.15%
  (linear model).

**Strand A (weekly, high yield)**
- **A1 (stock returns lead credit):**
  - verified for Baa (t = −4.67), the investment-grade ETF (−2.14) and investment-grade OAS (−2.30);
  - not verified for the high-yield ETF (−1.41) or high-yield OAS (−1.56); right sign, not
    significant.
  - The high-yield failure is *not* an ETF artefact. The studies behind A1 use individual bonds, and
    the lead may not survive index aggregation.
- **A2:** nothing verified for any credit measure. VRP is significant with the wrong sign
  (investment-grade OAS t = −3.9, high-yield OAS −3.3).
- **A3 (stronger for high yield):** not supported.

**Strand B (monthly, spread levels)**
- **B1:** verified for all five spreads.
  - 12-month changes: t = 4.0–6.5.
  - Levels: t = 4.6–5.4.
  - R² 0.5–0.8.
- **B2:**
  - VRP is verified only for the two Bloomberg OAS in 12-month changes (Holm p = 0.043 and 0.009).
    It is tiny (ΔR² < 0.005) and absent in levels and for Baa/GZ/EBP.
  - VVIX is significant with the wrong sign in levels for all five spreads.

**Put skew (2014–2026; about 650 weeks and 141 months)**
- **P1 (weekly):** not verified for any credit measure. The investment-grade ETF has the wrong sign
  (t = −2.78).
- **P2 (12-month changes):**
  - verified for Baa (t = 4.19), GZ (2.21) and high-yield OAS (2.38);
  - not verified for investment-grade OAS (1.62) or EBP (−0.34);
  - SKEW on the same months: nothing.
- **Post-hoc robustness:**
  - Put skew moves with VIX (weekly correlation 0.84).
  - Weekly credit → put skew at h = 4 is significant for all five spreads (t = 2.1–3.2). It
    **vanishes** for relative skew, and VIX itself shows the same response: a volatility effect.
  - Monthly:
    - relative skew is not significant in 12-month changes;
    - put skew survives an extra implied-volatility control for Baa, GZ and high-yield OAS
      (t = 5.20, 2.09, 2.53).

**Firm level (2002-07 to 2025-12; 147,336 firm-months, 1,344 firms)**
- **F1 (volatility): verified.** +7.8 bp of spread per volatility point (t = 20.7), +175 bp per
  standard deviation (standardized 0.45). Holds with firm fixed effects (t = 19.8), for
  investment-grade (+2.1 bp per point, t = 11.4) and high-yield firms (+7.4, t = 18.1).
- **F2 (skewness): not verified.** Wrong sign, not significant (+2.2 bp per unit, t = 1.53);
  standardized +0.007 with 95% interval −0.002 to +0.015, against 0.45 for volatility. Near zero in
  every secondary specification.

---

## 6. Interpretation and caveats (for the write-up)

- **Where the link runs.** In aggregate data, the credit–options link runs through volatility (and
  the price of downside protection in volatility points), not through the shape of the left tail.
- **Why the SKEW index misleads.** It divides the tail by volatility cubed, so it falls in stress.
- **Why the variance risk premium has the wrong sign weekly.** In a crash, realized variance jumps
  faster than implied, so VRP drops while spreads widen. Over 12 months its sign turns positive,
  which is consistent with the literature.
- **Indexes average away firm-specific default risk.** That is why the firm-level test matters.
- **The firm level repeats the market pattern.** Volatility explains a large share of the cross-section
  of spreads (as in Campbell & Taksler 2003); realized skewness adds nothing, and the null is tight
  (it excludes effects above about 1/30 of the volatility effect). Caveat for the write-up: this is
  *realized* skewness from 126 daily returns, which is noisy and backward-looking; Cremers, Driessen,
  Maenhout & Weinbaum (2008) find an effect for *option-implied* firm skew, so the null does not
  contradict them. The regressions are contemporaneous (co-movement, not lead).
- **Framing correction.** The literature supports:
  - high yield being more equity-like (Kwan 1996; Downing, Underwood & Xing 2009);
  - index crash-risk premia explaining the *average* level of spreads in a structural model
    (Cremers, Driessen & Maenhout 2008, RFS);
  - firm-level skew explaining firm spreads (Cremers, Driessen, Maenhout & Weinbaum 2008).

  So the high-yield and spread-level *skew* tests are **extensions motivated by the literature**,
  not replications. The email already sent to the professor used the stronger wording; the user may
  correct it at their meeting.
- **Informative nulls.** Example: the high-yield skew coefficient is 0.016, with a 95% interval of
  about −0.06 to 0.09 standard deviations. This rules out sizeable market-level effects.
- **Put-skew results are suggestive only.** The sample has one big episode (2020) and two moderate
  ones (2015–16, 2022), and the 12-month changes overlap.

---

## 7. Data

| Data | Where | Coverage | Notes |
|---|---|---|---|
| FRED: BAA10YM, BAA10Y (daily), VIXCLS, GS10, TB3MS, USREC | `data/raw/fred_*` | 1990 → 2026-10/11 | cached; filename = download date |
| Cboe SKEW, VVIX | `data/raw/cboe_*` | SKEW 1990+; VVIX used from 2007 | VVIX before 2007 sparse |
| S&P 500 (Yahoo ^GSPC) | `data/raw/yahoo_GSPC_*` | 1990+ | |
| GZ spread, EBP (Federal Reserve Board) | `data/raw/frb_ebp_*` | 1973+ | |
| Bond ETFs LQD, IEF, HYG, IEI (Yahoo, adjusted closes) | `data/raw/yahoo_*` | LQD/IEF 2002-07; HYG 2007-04 | stale/dislocated prices in 2008 |
| Bloomberg OAS: `LF98TRUU` (high yield), `LUACTRUU` (investment grade) | `data/raw/manual/bloomberg_*_oas.csv` | 2002-09-17 → 2026-12-07, daily, bp | **licensed**; exported by the user via BDH, field `INDEX_OAS_TSY_BP` |
| WRDS Bond Returns (`wrdsapps_bondret.bondret`: month-end bond yields from TRACE), bond-CRSP link, CRSP daily (`crsp.dsf_v2`) | `data/raw/wrds/` (parquet; CRSP one file per year) | bonds 2002-07 → 2025-12; CRSP daily 2001 → 2025-12 | **licensed**; ~75 MB; pulled with `src/firm_level.py:pull_wrds`. `t_spread` in Bond Returns is a **bid-ask** spread, not a credit spread |
| FRED Treasury constant-maturity yields DGS1–DGS30 | `data/raw/fred_DGS*` | month-end values | firm-level spreads; 30-year missing 2002-02 → 2006-02 |
| SPX option closes (supervisor; SpiderRock column names) | `data/raw/manual/spx_options/YYYY.csv` | 2014-01-02 → 2026-11-13; standard monthly SPX options, 0–93 days | **licensed**, ~2.5 GB; uses `srVol` (fitted volatility) and `de` (delta) |

**Gaps in the SPX option files:**
- 30 days from 2019-01-02 to 2019-03-18 have error flags and no volatilities, so they get no value.
- 2014-07-30, 2014-10-23 and 2015-10-08 are absent from the files.
- On 2021-08-04 one maturity had a broken fitted smile; it is dropped by the rule
  `iv_put <= iv_atm`.

**Data request history:**
- `reports/optionmetrics_data_request.docx` (one page, edited by the user) asked for the OptionMetrics
  volatility surface (`vsurfd`) as one extract:
  - Part A: SPX daily, 1996+;
  - Part B: all common stocks at month ends, 30/91 days, 4 deltas;
  - columns: plus CUSIP and ticker;
  - size: about 9M rows / 200 MB, with the fallback "limit Part B to energy stocks".
- **Received:** only a partial Part A in a different format (raw SPX option closes, 2014–2026).
- **Part B:** not received and uncertain. The user's WRDS account has no OptionMetrics, so firm option
  data cannot be self-served; the firm-level strand uses stock returns instead.

---

## 8. Code map

| File | Role |
|---|---|
| `config.yaml` | all settings and **pre-specified claims** (sections: monthly top level, `weekly`, `phase1.high_yield`, `phase1.levels`, `phase1.put_skew`, `firm_level`) |
| `src/data_sources.py` | downloads and caches public data; `load_manual_series` reads Bloomberg-style two-column CSVs |
| `src/build_panel.py`, `src/weekly_panel.py` | monthly and weekly panels (`daily_frame`, `build_weekly_panel`) |
| `src/regressions.py`, `src/var_analysis.py`, `src/episodes.py`, `src/descriptives.py`, `src/forecasting.py` | monthly analyses and forecasts |
| `src/weekly_analysis.py` | weekly Models A/B, local projections, `primary_tests`; measures read from config |
| `src/phase1.py` | Strand A (`run_strand_a`), Strand B (`strand_b`), put skew (`run_put_skew_weekly`, `put_skew_levels`, `put_skew_robustness_*`) |
| `src/spx_options.py` | builds the daily put skew from the option files; cached in `data/processed/spx_put_skew_daily.csv` and rebuilt when the files or module change |
| `src/firm_level.py` | WRDS download (`pull_wrds`), Treasury curve, firm-month spreads (`bond_firm_months`), stock volatility/skewness (`equity_measures`), fixed-effects OLS with two-way clustered errors (`fe_regression`), claims F1/F2 (`run_firm_level`) |
| `src/report*.py`, `src/weekly_figures.py` | auto-generated markdown reports and figures (do not edit the reports by hand) |
| `src/utils.py` | `ols_hac` (Newey-West), config loading, plot style |
| `tests/` | 48 tests (`pytest -q`) |
| `reports/notes_for_review.md` | analyst's notes: design choices, data issues, results to read with care, open questions (sections A–G; G4 = put skew, G6 = firm level) |
| `notebooks/credit_skew_notebook.ipynb` | step-by-step walkthrough of the monthly/weekly analysis |

**Run:**
- `python scripts/run_all.py` (monthly);
- `python scripts/run_weekly.py` (weekly);
- `python scripts/run_phase1.py` (Phase 1, about 45 s; uses cached raw files; `--refresh` re-downloads);
- `python scripts/run_firm_level.py` (firm level, about 30 s from cache; first WRDS download about 4 min;
  the firm panel is cached in `data/processed/firm_level_panel.parquet`).

**Sign conventions:**
- Positive credit change = weaker credit.
- Expected credit coefficient: `d_skew_std` −, `d_m3_proxy` −, `d_vrp` +, `d_vvix` +, `d_put_skew` +.
- "Verified" = expected sign and p < 0.05, Holm-corrected within a family where there is more than
  one measure.

---

## 9. Open items, in priority order

1. **Write-up.** Start now; every strand's results are final. Suggested framing: "the link runs
   through volatility, not the shape of the tail", now shown at both the index and the firm level;
   option-implied firm skew as the untested next step.
2. **Firm-level strand: done with stock-return measures (2026-12-11, §4.5, §5).** Possible additions,
   only if time allows:
   - **Already ruled out (checked 2026-12-10):** the Minneapolis Fed market-based probabilities. The
     public file (and an archived July 2023 copy) has only Bank of America and Citigroup, not the 31
     banks listed in its dictionary, so a firm panel can't be built. The user chose to skip this route.
   - **Option-implied firm skew, option 1 (self-serve):** Bloomberg implied volatility by moneyness for
     firms already in the panel (`data/processed/firm_level_panel.parquet` gives the firm list).
     Fields are probably `30DAY_IMPVOL_90.0%MNY_DF` and `30DAY_IMPVOL_100.0%MNY_DF`; this is
     **unverified**, so check FLDS → "IMPVOL" on the terminal. Skew = 90% − 100% moneyness. Caveats:
     survivorship with current tickers, and academic download limits.
   - **Option-implied firm skew, option 2 (minimal request to the professor):** a fixed ticker list, same file
     format as Part A, month ends 2014–2026, puts only, the expiration closest to 30 days (about 1M
     rows).
   - **Specification:** write it into `config.yaml` *before* the data arrives. Reuse
     `fe_regression` with implied volatility and put skew in place of `vol` and `skew` (Cremers,
     Driessen, Maenhout & Weinbaum 2008). Leverage controls need Compustat (available on WRDS);
     optional.
3. **Optional:** the same SPX option files for 2002–2013 would add 2008 and double the put-skew
   sample. The pipeline is ready: drop the files in `data/raw/manual/spx_options/` and rerun. The
   assistant judged this less important than firm data: it adds power, not a new finding.

---

## 10. Communications already drafted

- **Email to the professor** (drafted in conversation; may have been sent):
  - asks him to forward the data request;
  - summarizes the market-level null;
  - explains the pivot to three strands and the return to the firm-level idea;
  - asks to meet that week or after Thanksgiving.
- **Data request:** `reports/optionmetrics_data_request.docx` (see §7). The user edited it directly in
  Word. If you change it, check first that Word is not holding it open (lock file
  `reports/~$tionmetrics_data_request.docx`).
