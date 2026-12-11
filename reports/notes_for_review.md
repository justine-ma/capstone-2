# Notes for review

Implementer's flags, data issues and open questions for the starter run. Data were downloaded on
2026-10-29; the sample is 1990-01 to 2026-09. Numbers quoted here come from that run (see
[results_summary.md](results_summary.md)). Nothing below has changed the design in the spec,
except where a section says so explicitly.

## A. Data issues

1. **Cboe SKEW methodology change pending.** In a consultation (20 May 2025), Cboe proposed to
   replace the current SKEW definition (`SKEW = 100 - 10*S`, S = risk-neutral skewness) with a
   25-delta put/call differential or ratio. Cboe said the full history would be recalculated under
   the new methodology. The consultation results (17 July 2025) state that "modifications to the
   SKEW Index methodology are appropriate", with the effective date to be announced. As of
   2026-10-29 I found no announcement of an effective date. The downloaded file is still on the
   original scale (about 101-184 over 1990-2026; 148.74 on 2026-10-28).
   - If the change happens, a `--refresh` download would replace the whole history, and
     `skew_std = (100 - SKEW)/10` would no longer be valid.
   - **Added safeguard** (data validation only, not an analysis change): `data_sources.py` stops
     with an error if any SKEW value falls outside [80, 250].
   - The dated raw file `data/raw/cboe_SKEW_2026-10-29.csv` preserves the current vintage. Keep it.
   - Sources: [consultation](https://cdn.cboe.com/resources/release_notes/2025/Consultation-Regarding-Proposed-Changes-to-the-Cboe-SKEW-Index.pdf),
     [results](https://cdn.cboe.com/resources/release_notes/2025/Consultation-Results-Regarding-Proposed-Changes-to-the-Cboe-SKEW-Index-SKEW-.pdf).
2. **SKEW history before launch is back-calculated.** Cboe's disclaimer says values before an
   index's launch date are "calculated using a theoretical approach involving back-testing".
   I believe SKEW launched in 2011; the
   [SKEW white paper](https://cdn.cboe.com/resources/indices/documents/SKEWwhitepaperjan2011.pdf)
   is dated January 2011 by its filename. I could not read the PDF here, so the launch date is
   unconfirmed. If it is 2011, the whole 1990-2007 subsample is back-calculated.
3. **SKEW has a downward-trending standardized level.** The five-year mean of `skew_std` is about
   -1.5 to -1.6 in 1990-2004, -1.87 in 2005-09, -2.34 in 2010-14, -2.91 in 2015-19, -3.72 in
   2020-24 and -4.60 in 2025-26 (figure b). Its level ADF p-value is 0.33. Open
   question: does the trend reflect markets, or changes in option-market structure (strike
   coverage, listing of short-dated expiries) feeding the index? The main tests use changes, so
   this affects levels, correlations and the episode comparisons more than the regressions.
4. **SKEW gap in September 2000.** There are no SKEW values from 2000-09-20 to 2000-09-29 (8
   trading days); September 2000 has 12 daily observations. VIX is present on those days. Full
   list: [tables/vix_skew_alignment.md](tables/vix_skew_alignment.md).
5. **VIX on days without US equity trading.** FRED `VIXCLS` has values on 34 in-sample days on
   which `^GSPC` did not trade; 33 of them are since 2022 (e.g. 2022-05-30, 2023-07-04,
   2024-07-04, 2025-07-04, 2026-09-07). These are distinct values, not repeats of the previous
   close, possibly from Cboe's extended-hours SPX options session (not verified). Effects:
   - They enter the monthly means of `vix` and `var30`.
   - They do not enter `skew_std` or `m3_proxy` (no SKEW that day).
   - Open question: restrict VIX to SKEW trading days so all option measures use the same days?
6. **Day mismatch between VIX and SKEW.** 9,235 in-sample days have both series, 3 have SKEW
   only, and 50 have VIX only (the September 2000 gap, the holidays above, and a few scattered
   days). `m3_proxy` is averaged over days with both.
7. **FRED format and access.**
   - Current FRED CSVs leave missing values blank instead of using `.`. The 302 blank in-sample
     rows in VIXCLS are weekday market holidays. Both encodings are handled.
   - FRED did not answer requests with a custom `User-Agent` header, so the code sends the
     `requests` default.
8. **Yahoo Finance.** The first `^GSPC` request was rate-limited. `data_sources.py` retries
   3 times with waits, then stops with an error.
9. **EBP vintage.** The Federal Reserve Board file covers 1973-01 to 2026-09. I have not checked
   whether past values are revised between releases; the dated raw file preserves this vintage.

## B. Timing and aggregation (important for the lead-lag and Granger results)

1. **Averaged changes overlap across adjacent months.** For a monthly average,
   `d_x(t+1) = avg_{t+1} - avg_t` loads on daily moves throughout months t and t+1. Daily moves in
   the second half of month t therefore enter both `d_x(t)` and `d_x(t+1)`. When two daily series
   co-move on the same day, a regression of `y(t+1)` on `x(t)` can pick up part of that same-day
   co-movement as an apparent "lead", in either direction.
   - Working (1960) shows that averaging a random walk gives first-order autocorrelation of about
     0.25 in the differences. `d_baa10y` has AR(1) = 0.37.
   - The clearest sign in this run: in the VAR, `ret_sp` -> `d_baa10y` has F = 62.5
     (p < 0.001). `ret_sp` is measured month-end to month-end, so it covers the second half of
     month t, which also enters `d_baa10y(t+1)`.
   - Implication: the significant `d_baa10y -> d_skew_std` lead at p = 1 (HAC Wald p = 0.010) may
     partly reflect this overlap.
   - Options, none implemented:
     - Skip a month (regress `y(t+2)` on `x(t)`).
     - Build credit from FRED's **daily** `BAA10Y`. It exists, 1986-01-02 to 2026-10-28, checked
       2026-10-29. All variables could then be sampled at the same dates.
2. **The end-of-month robustness check is not clean.** BAA10YM exists only as a monthly average,
   so in the EOM panel the option variables are end-of-month values but `d_baa10y` is still an
   averaged change.
   - The contemporaneous correlation of `d_baa10y` and `d_skew_std` is 0.175 with monthly
     averages and 0.014 with EOM values.
   - Under EOM the `d_skew_std` credit coefficient is negative and insignificant (Model A
     t = -1.05).
   - Under EOM the reverse lead `d_skew_std -> d_baa10y` becomes significant (p = 0.017 at p = 1).
     That fits the timing in B1: an EOM change covers all of month t, which overlaps the averaged
     `d_baa10y(t+1)`.
   - Using daily `BAA10Y` would make the EOM check consistent.
3. **Aggregation also changes the autocorrelation of the option changes.** AR(1) under
   monthly-average vs EOM aggregation: `d_skew_std` -0.05 vs -0.32, `d_m3_proxy` -0.07 vs -0.23,
   `d_vix` 0.01 vs -0.13.

## C. Results that look surprising or need care

1. **Sign of the credit coefficient for `d_skew_std`.** It is positive in Models A, B and C
   (e.g. Model B: 0.34, t = 2.61). Months with wider Baa spreads therefore have *less negative*
   `skew_std`: less left skew by this measure. That is the opposite of the "more downside skew"
   direction in the sign conventions. Under the same conventions, the standardization check also
   shows `skew_std` becoming less negative when VIX rises (slope 0.020, t = 2.67). The positive
   coefficient comes from 2009-2026: the 1990-2007 subsample coefficient is about 0 (t = -0.01),
   and 2009-end gives 0.78 (t = 4.61).
2. **`d_m3_proxy` is mechanically tied to `d_var30`.** `m3_proxy = skew_std * var30^1.5`, so
   Model B regresses it partly on its own component: R² rises from 0.33 (A) to 0.92 (B), and the
   standardized `d_var30` coefficient is -1.05. The credit coefficient changes sign from A
   (-0.0018, t = -2.72) to B (+0.00044, t = 2.82). Model B for `m3_proxy` should be read with
   this construction in mind.
3. **Collinearity.** corr(`d_baa10y`, `d_var30`) = 0.57 (N = 440).
4. **Alternative credit measures.** With `d_gz_spread` or `d_ebp` in place of `d_baa10y`, the
   `d_skew_std` coefficients are insignificant in Models A and B. The `d_m3_proxy` Model A
   coefficients are negative and significant. Model B p-values are 0.050 and 0.064.
5. **Granger tests: homoskedastic F vs HAC Wald disagree at 5% for two main pairs.**
   - `d_baa10y -> d_skew_std`: F p = 0.076, HAC p = 0.016.
   - `d_m3_proxy -> d_baa10y`: F p = 0.027, HAC p = 0.052.
   The spec says "HAC everywhere", but statsmodels' VAR Granger test has no HAC option. I report
   both. The HAC version re-estimates the caused equation by OLS, and the code checks that its
   coefficients equal the VAR's. Note that statsmodels' F-test counts denominator degrees of
   freedom over the whole system (e.g. F(1, 1736)).
6. **VAR lag choice.** BIC chooses 1 lag (`d_skew_std` system) and 2 lags (`d_m3_proxy` system);
   AIC chooses 6 (the maximum) in both. The code uses `max(BIC, 1)` so that Granger tests are
   defined; that floor did not bind here.
7. **Sign of the one-lag credit lead.** In the significant lead-lag regression `d_baa10y` ->
   `d_skew_std` (p = 1), the coefficient on `d_baa10y(t)` is negative (-0.28, HAC t = -2.59). A wider
   spread this month is followed by a more negative `skew_std` next month: the hypothesised
   direction, opposite to the positive same-month coefficient in C1. The VAR equation gives the same
   sign (-0.25). The summary reports only the Wald test, so the sign is easy to miss.

## D. Choices the spec left open (made here; easy to change)

1. **Peak-stress month** = month of maximum monthly-average VIX inside each window
   (`episodes.peak_variable` in config). In the 2022 rate-shock window the VIX peak is the last
   month (2022-10), so "to peak" and "to end" coincide.
2. **Robustness scope.**
   - Subsamples and EOM aggregation rerun the core Models A/B/C and the lead-lag Wald tests.
   - The EBP variants rerun Models A/B only, as specified.
   - The VAR/Granger tests are not rerun under robustness variants.
   - In subsamples, leads and lags are built inside each subsample, so no observation crosses the
     boundary.
   - 2008 is in neither subsample (the spec says 1990-2007 vs 2009-end).
3. **Standardized coefficients** use `coef * sd(x) / sd(y)` on each regression's estimation
   sample. This equals the slope with all variables z-scored, and the t-statistics are unchanged.
4. **`skew_index` in the episode figure.** It is left out of the figure because with monthly
   averaging it is an exact linear function of `skew_std`. It stays in the episode table.
5. **Partial-month rule.** The final month of a daily series is complete only if the series
   reaches that month's last weekday (see README).
6. **Twin axes in figures (a) and (b)** follow the spec. On a dual-axis chart, how closely the
   two lines appear to move together depends on the axis ranges chosen. For slides, z-scored
   lines on one axis, or two stacked panels, would avoid that.
7. **Impulse responses** are not produced, per the spec. With the Cholesky ordering
   (`d_baa10y`, `d_var30`, downside measure, `ret_sp`), a credit shock is allowed to move every
   other variable in the same month while the reverse is ruled out. Responses would depend on
   this ordering.
8. **Added files outside the spec layout:**
   - `src/utils.py`: shared HAC OLS helper, table writer, plot style.
   - `pytest.ini`: lets tests import `src`.
   - `data/processed/monthly_panel_eom.csv`: EOM robustness panel.
   - Data-quality tables: `tables/data_quality.*`, `tables/vix_skew_alignment.*`.
   - `notebooks/credit_skew_notebook.ipynb`: the same analysis written out step by step. It
     writes no files and checks its results against the `src/` modules.

## E. Open questions

1. Should the lead-lag and Granger tests skip a month, or use daily `BAA10Y` sampled at month
   end, to remove the overlap described in B1?
2. Should VIX be restricted to SKEW trading days (A5)?
3. Should 2008 be added to one of the subsamples, or should a third split be used?
4. Is a market-implied measure without the SKEW methodology risk (A1) needed before the
   OptionMetrics stage? The planned BKM skewness from OptionMetrics would replace SKEW anyway.

## F. Weekly analysis (`scripts/run_weekly.py`, added 2026-11-23)

Numbers below come from the run of 2026-11-23. `BAA10Y` and VVIX were downloaded that day; VIX,
SKEW, the S&P 500 and USREC are the 2026-10-29 files used by the monthly pipeline. Sample: weeks
ending Wednesday, 1990-01-03 to 2026-10-28 (1,922 weeks). Results:
[results_summary_weekly.md](results_summary_weekly.md).

### F1. Design choices

1. **Sampling.** The sample day of each week is the last day on which daily `BAA10Y`, VIX, SKEW and
   the S&P 500 are all observed. 29 weeks are sampled a day early (holiday). The week ending
   2000-09-27 has no common day (the SKEW gap, A4); it is kept as a missing row, so the next week's
   changes are missing too.
2. **VVIX starts in 2007-01.** The 2006 history is sparse (3-16 values in several months) and has
   implausible prints (15.71 on 2006-03-15, 36.14 on 2006-11-13). From 2007 every month has at least
   19 values. VVIX is not part of the sampling rule; it is present on every sample day from 2007.
3. **Variance risk premium.** `vrp = VIX² - rv`, with `rv` from the trailing 21 trading days of
   daily S&P 500 log returns. Bollerslev, Tauchen and Zhou (2009) use intraday returns.
4. **Model C is not run weekly.** It needs a daily term spread, and the term spread was
   insignificant in every monthly model.
5. **Local projections** control for `ret_sp`, `rv_week` and `d_var30` in week t, plus 4 lags of the
   credit change, the measure change, `ret_sp`, `d_var30` and `rv_week`. Newey-West lags are
   max(rule, h + 1).
6. **Primary vs. secondary.** Only the three families in `weekly.primary` are Holm-corrected. The
   other horizons, state dependence, break test, rolling windows, robustness and forecasts are
   secondary and uncorrected.
7. **State dependence** interacts only the credit coefficient with `stress`. The VIX threshold is the
   80% quantile over the regression sample: fine for in-sample inference, not usable for forecasting.
8. **Break test.** Pre and post periods are stacked, so Newey-West treats the last week of 2007 and
   the first week of 2009 as adjacent (minor).
9. **Forecasts.** Switched from `GradientBoostingRegressor` (subsample 0.8) to
   `HistGradientBoostingRegressor` for run time (about 1 hour vs. under 1 minute), before any
   forecast was computed. Hyperparameters are fixed in config, not tuned. Refitted every 13 weeks.
   Features and target are standardized with training-window statistics only. Clark-West is the
   appropriate test for the nested linear comparison; Diebold-Mariano is conservative for nested models.
10. **Not done.** The excess bond premium cannot enter the weekly design (monthly only), and
    OptionMetrics measures are still the planned next stage.

### F2. Data observations

1. **Daily `BAA10Y` changes are autocorrelated after 2009** (0.15-0.17 at lags 1-3; about 0 before
   2008). Weekly `d_baa10y` has AR(1) = 0.24 even without averaging. This is a property of the
   series (slow adjustment or stale quotes in corporate yields), not of aggregation. The local
   projections control for 4 lags.
2. **Point-sampled option measures are negatively autocorrelated week to week**: `d_skew_std` -0.28,
   `d_vvix` -0.30, `d_vix` -0.18 (monthly averages: -0.05, n/a, 0.01). This is day-to-day noise that
   averaging removed. Noise in a shock variable attenuates the "measure -> credit" coefficients.
3. **`d_vrp` is very fat-tailed.** The 10 largest weekly |changes| are in 1998-09, 2008 Q4 and
   March-April 2020.
4. **Equity leads credit even with point sampling.** `d_baa10y(t+1)` on `ret_sp(t)`: -0.74, t = -4.67.
   The monthly F = 62.5 (B1) was therefore not only an averaging artifact.

### F3. Results that need care

1. **`skew_std`.** The monthly same-month coefficient (Model B 0.34, t = 2.61) is gone at weekly
   frequency: 0.01 (t = 0.07), and -0.15 (t = -0.83) with Friday weeks. This fits B1/B2 (an effect of
   averaging). One week after a credit shock, `skew_std` rises (post-impact h = 1: 0.040 per sd,
   t = 2.99), i.e. *less* left skew, which is opposite to the hypothesis; it fades by h = 4. A
   post-hoc check finds VIX rising the week after a credit shock (0.21 points per sd, t = 1.89), so
   this may run through volatility (C1: `skew_std` rises with VIX).
2. **VRP (the only Holm-significant contemporaneous result) has the sign opposite to the
   hypothesis**: Model B -913 (t = -2.63, Holm p = 0.034).
   - Mechanically, Model B for `d_vrp` equals minus the credit coefficient for `d_rv` given `d_var30`.
     In Model A, a 1-point spread widening goes with `d_rv` +1,043 (t = 2.47) but `d_VIX²` only +295
     (t = 1.89). In credit-widening weeks, realized variance overshoots implied variance. That does
     not show options pricing *less* risk.
   - Post-hoc influence checks: dropping the 10 largest |d_vrp| weeks gives -371 (t = -5.08);
     winsorizing at 1%/99% gives -425 (t = -3.72); dropping 2008 gives -790 (t = -2.03); dropping
     Feb-May 2020 gives -474 (t = -3.21). The sign is robust; the magnitude depends on crises.
   - It is larger in high-VIX weeks (difference p = 0.044) and after 2009 (p = 0.043). The rolling
     coefficient jumps when 2008 or 2020 enters the window.
3. **VVIX -> credit (the only Holm-significant lead) is negative and crisis-driven.** At h = 4,
   -0.0028 pp per VVIX point (t = -3.39, Holm p = 0.003): a VVIX rise is followed by *narrower*
   spreads. Post-hoc: blanking out Sep 2008-Jun 2009 gives t = -2.27; Feb-Jun 2020 gives t = -3.16;
   both gives t = -1.49; 2010 onward gives t = -1.93. VVIX tends to peak near the height of stress,
   after which spreads retrace. This is not the hypothesized channel.
4. **VVIX state dependence (secondary, uncorrected).** In calm weeks, wider spreads go with higher
   VVIX (17.0, t = 2.35, the hypothesized sign); in stress weeks the sign flips (-13.1, t = -1.90);
   difference p < 0.001.
5. **Credit -> VVIX.** The cumulative response is positive at h = 8 and 12 (t of about 2.4), but the
   primary h = 4 post-impact test is not significant (t = 1.14).
6. **Forecasts: 16 comparisons, uncorrected.** Two results agree across models and with the local
   projections:
   - `d_baa10y` helps forecast `d_skew_std` (gradient boosting: OOS R² 1.3%, DM p = 0.002; linear:
     CW p = 0.004 but OOS R² only 0.15%);
   - `d_vvix` helps forecast `d_baa10y` (linear: OOS R² 2.8%, CW p = 0.004; boosting: CW p = 0.021).

   Both gains are small. The other comparisons are mixed or negative.

### F4. Open questions

1. Should the VRP use a forward-looking variance forecast (e.g. a HAR model) instead of trailing
   realized variance? That would separate the premium from the realized overshoot in F3.2.
2. Should the VVIX -> credit lead be examined as an event study around 2008-09 and 2020, given F3.3?
3. A weekly credit-supply measure (the EBP is monthly) would need another series; none is included.
4. OptionMetrics BKM skewness and tail probability remain the planned replacement for SKEW.

## G. Phase 1 (`scripts/run_phase1.py`, added 2026-11-24)

### G1. Design choices

1. **Pre-specification.** The `phase1` section of `config.yaml` (claims A1-A3, B1-B2, expected signs,
   the "verified" rule, ETF pairs, transforms, HAC lags) was written before any Phase 1 data were
   downloaded. Strand B's subsection was added after Strand A's results were seen, but before any
   Strand B result was computed.
2. **ETF credit losses, not spreads.** `d_hy_loss = -100 * (Δln HYG - Δln IEI)`, and likewise LQD - IEF.
   An excess return is roughly minus duration times the spread change, so this is a duration-scaled
   spread change; no duration is assumed. Standardized coefficients compare it with `d_baa10y`.
   Treasury ETFs were chosen to roughly match duration (HYG ~4 years vs IEI 3-7y; LQD ~8 vs IEF 7-10y).
3. **Claim A2 reuses weekly Model B** (downside measure on credit, `ret_sp`, `d_var30`), so Phase 1 and the
   weekly results differ only in the credit variable. Claim B has credit as the dependent variable,
   as in the levels literature.
4. **Strand B uses a fixed 24-lag HAC window** for both 12-month changes (overlap of 11 months) and
   levels (persistent residuals). Level regressions of persistent series remain prone to spurious
   significance; the 12-month changes are primary for that reason.
5. **Firm-level strand: run with stock returns instead of options (G6).** Firm-level option data
   (OptionMetrics, Part B of `reports/optionmetrics_data_request.docx`) were not received, and the
   user's WRDS account has no OptionMetrics.

### G2. Data observations

1. **ETF prices in 2008.** In the Lehman week (to 2008-09-17), LQD fell 12% while IEF rose 2% (weekly IG
   loss 15.4%), a larger fall than the underlying bonds' value; ETFs traded at deep discounts. HYG's
   Yahoo close is 92.00 on three consecutive days (2008-09-10 to 09-12), which suggests stale prints in
   its first year. Both affect Strand A in 2007-2009.
2. In the common sample (2007-04-18 to 2026-10-28, 1,020 weeks), the weekly correlation of `d_baa10y`
   with `d_ig_loss` is 0.61 and with `d_hy_loss` 0.55; `d_ig_loss` with `d_hy_loss` 0.72.
3. **Bloomberg exports** (added 2026-12-10): daily OAS for LUACTRUU and LF98TRUU from 2002-09-17 to
   2026-12-07, 6,096 values each. The history starts in 2002, not the 1990s as expected, so their own
   weekly samples start 2002-09-25 and their monthly samples 2002-09. The common weekly sample is
   unchanged (from 2007-04-18, set by HYG).

### G3. Results to read with care

1. **What was verified.** A1 (equity returns lead credit) for Baa - 10Y, the IG ETF and the IG OAS
   (t = -2.30), not the HY ETF (t = -1.41) or the HY OAS (t = -1.56). B1 (spreads rise with implied
   variance) for all five spreads, in 12-month changes (t = 4.0 to 6.5) and in levels.
2. **B2, VRP for the Bloomberg OAS.** The only downside-risk claim verified: in 12-month changes, VRP
   adds to var30 for the IG OAS (Holm p = 0.043) and the HY OAS (Holm p = 0.009). It is small
   (standardized coefficient 0.08 to 0.09; R² rises by less than 0.005) and does not hold in levels or
   for Baa - 10Y, GZ and EBP on their longer 1991-2026 sample. Read it as weak.
3. **What was not.** Nothing else in A2 and B2 is verified for any credit measure, sample or transform.
   Several coefficients are significant with the opposite sign: VRP in Model B for Baa - 10Y (common
   sample) and for both OAS (t = -3.9 IG, -3.3 HY), m3_proxy for the IG ETF and in B2 for the HY OAS,
   VVIX for the HY ETF; VVIX in levels for all five spreads. m3_proxy is close to collinear with var30
   in B2, so its sign is hard to read.
4. **A1 for high yield.** The quote-based Bloomberg HY OAS fails A1 as the HY ETF did, with the right
   sign, so ETF timing does not explain it. The studies behind A1 (Kwan 1996; Downing, Underwood & Xing
   2009) use individual bonds; the lead may not survive aggregation into an index.

### G4. S&P 500 put skew (added 2026-12-10)

1. **Data.** End-of-day SPX standard monthly options, 2014-01-02 to 2026-11-13, one file per year, from
   the supervisor (column names match SpiderRock's, not OptionMetrics'). The fitted volatility `srVol` and
   delta `de` give the 25-delta put and at-the-money volatilities directly.
2. **Pre-specification.** Construction, claims P1/P2 and signs were written to `config.yaml` after a
   construction check on the 2014 file (levels, correlation with VIX and SKEW) and before any
   regression. Two data-quality rules were added after building the series, also before any regression.
3. **Gaps.** 2019-01-02 to 2019-03-18: 30 days on which every row has an error flag and no volatility
   (prices only). 2014-07-30, 2014-10-23 and 2015-10-08 are absent from the files. One expiration-day
   (2021-08-04, September expiry) had a broken fitted smile (at-the-money above the 25-delta put) and is
   dropped; the day's value then comes from the 16- and 72-day expirations.
4. **Results.** P1 (weekly, contemporaneous): not verified for any credit measure; wrong sign for the IG
   ETF (t = -2.78). P2 (monthly, 12-month changes): verified for Baa (t = 4.19), GZ (2.21) and HY OAS
   (2.38); not for IG OAS (1.62) or EBP. SKEW on the same weeks and months: nothing in changes.
5. **Volatility scaling (post-hoc checks, labelled as such in the report).** Put skew in vol points
   moves with volatility (weekly correlation with VIX 0.84). The weekly credit -> put skew response at
   h = 4 (significant for all five credit measures) disappears for relative skew (put skew / ATM vol)
   and is matched by VIX itself: it is a volatility response. In P2, relative skew is not significant
   in 12-month changes, but put skew stays significant for Baa, GZ and HY OAS with implied volatility
   as an extra control (t = 5.20, 2.09, 2.53). Reading: spreads co-move with the price of downside
   protection in volatility points beyond VIX at business-cycle frequency, not with the scale-free
   shape of the skew. In levels, relative skew is significant for four spreads; levels are the
   robustness transform and prone to spurious results over 12 years.
6. **Power.** 141 months of 12-month changes (overlapping, HAC 24 lags) and about 650 weeks; one large
   episode (2020) and two moderate ones (2015-16, 2022).

### G5. Open questions

1. Bloomberg HY / IG OAS: resolved, exports added 2026-12-10 (G2.3, G3).
2. SPX put skew: done from the supervisor's option files for 2014 onward (G4). Earlier years
   (2002-2013, including 2008) would need the same files for those years.
3. Firm-level options (Part B of the data request): not received. The firm-level strand was run with
   stock-return measures instead (G6); option-implied firm skew remains untested.

### G6. Firm level: bond spreads and stock risk (`scripts/run_firm_level.py`, added 2026-12-11)

1. **Design.** One row per firm and month, 2002-07 to 2025-12. Spread = yield to maturity minus the
   Treasury yield at the same remaining maturity, averaged over the firm's bonds by amount outstanding
   (WRDS Bond Returns, matched to CRSP with the WRDS link table). Stock volatility and skewness from the
   past 126 trading days of daily CRSP returns. Month and rating fixed effects; standard errors
   clustered by firm and by month. Financials and utilities excluded.
2. **Pre-specification and one correction.** `config.yaml` section `firm_level` was written before any
   firm-level data were downloaded. After the first download, before any regression, the spread
   definition was corrected: WRDS Bond Returns' `t_spread` is the average bid-ask spread (WRDS label
   "Avg Bid/Ask Spread"; median 0.27% of price, falling from 0.74% in 2002 to 0.13% in 2025, 7% of rows
   exactly zero), not a yield spread. The first pull had also kept only bond-months with a `t_spread`
   (2.36 million rows instead of 4.53 million with a yield). The bonds were downloaded again with `yield`.
3. **Spread checks.** Median spread by rating: AAA-AA 59 bp, A 85, BBB 143, BB 323, B 486, CCC-D 923.
   The median across firms peaks at 829 bp in December 2008 and 401 bp in March 2020. Raw tails are extreme
   (0.1th percentile -44 bp, 99.9th 8,381 bp), mostly distressed or stale prices; spread, volatility,
   skewness and the 12-month return are winsorized at 1% and 99% as pre-specified.
4. **Sample.** 147,336 firm-months, 1,344 firms, 358 to 633 firms a month (median 537). The largest
   losses are bonds not matched to a listed firm (private issuers, some subsidiaries) and the financial
   and utility exclusion (about 30% of matched firm-months).
5. **Results.** F1 verified: +7.8 bp of spread per percentage point of volatility (t = 20.7), +175 bp per
   standard deviation (standardized 0.45). It holds with firm fixed effects (t = 19.8), for
   investment-grade firms (+2.1 bp per point, t = 11.4) and for high-yield firms (+7.4, t = 18.1).
   F2 not verified: the skewness coefficient has the wrong sign and is not significant (+2.2 bp per unit,
   t = 1.53). Standardized +0.007, 95% interval -0.002 to +0.015, against 0.45 for volatility; near zero
   in every secondary specification (|t| < 0.6).
6. **Reading.** The firm level repeats the market-level pattern: credit moves with volatility, not with
   the shape of the left tail. The skewness null is tight: the interval excludes effects larger than
   about 1/30 of the volatility effect.
7. **Caveats.** (i) Skewness here is realized from past returns, not option-implied. Cremers, Driessen,
   Maenhout & Weinbaum (2008) find that option-implied firm skew does help explain spreads, so this null
   does not contradict them: options price forward-looking crash risk that 126 daily returns rarely
   show, and realized skewness is noisy (measurement error pulls its coefficient toward zero).
   (ii) The regressions are contemporaneous: they show co-movement, not which leads. (iii) Month fixed
   effects remove market-wide moves, so the estimates come from differences across firms and, with firm
   fixed effects, from changes within a firm.
