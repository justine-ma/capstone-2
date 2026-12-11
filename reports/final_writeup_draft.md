# Credit spreads and downside risk in S&P 500 options

*Master’s capstone draft · December 2026*

## Abstract

When investors demand a higher yield to hold corporate bonds, do they also pay more to protect against a sharp fall in the S&P 500? From 1990 to 2026, wider credit spreads consistently accompany higher option-implied variance. The evidence for a change in the shape of downside risk is weaker. The Cboe SKEW index shows little relationship with credit at weekly frequency, even for high-yield debt. Direct estimates from S&P 500 puts give a more specific result. From 2014 onward, the gap in implied volatility between a downside put and an at-the-money put widens alongside three of five credit measures in 12-month changes. None of the five shows a significant relationship when that gap is expressed as a share of at-the-money volatility. The distinction matters because downside protection can become more expensive in volatility points even as its cost relative to overall volatility does not rise. The company-level results point the same way. Across 1,344 U.S. companies from 2002 to 2025, bond spreads rise strongly with the volatility of each company’s own stock, while the skewness of its past returns adds nothing measurable.

## 1. Research question

A downturn can make it harder for companies to repay their bonds. It can also make an S&P 500 put more valuable because the put protects its holder when the index falls below a specified price. We ask whether wider credit spreads coincide with a higher price for protection against *large* declines after accounting for overall market volatility. We also ask whether either market moves first.

Prior research gives us two benchmarks. Kwan (1996) finds that stock returns help predict subsequent yield changes in bonds issued by the same company. Campbell and Taksler (2003) find that companies with more volatile equity tend to pay higher bond yields. A separate result motivates the downside-risk question. Cremers, Driessen and Maenhout (2008) show that pricing the risk of sudden losses brings a model’s predicted credit spreads closer to observed average spreads. Whether changes in an index-level skew measure track changes in credit spreads over time is an extension of that work.

## 2. Data

Our main credit measure is the difference between Moody’s Baa corporate bond yield and the 10-year U.S. Treasury yield, taken from FRED. A wider spread means investors require more yield to hold corporate debt. The monthly sample runs from January 1990 through September 2026, with 441 months in levels and 440 monthly changes. We average daily option measures within each month to match the published Baa series. For the timing tests, we also build a panel of 1,922 weeks ending on Wednesdays from January 1990 through October 2026. Within each week, we sample all series on the last day with data for the Baa spread, VIX, SKEW and the S&P 500.

We use two Cboe indexes to distinguish the size of expected market moves from their direction. VIX measures the volatility implied by S&P 500 options over the next 30 days. We convert it to 30-day variance as `(VIX / 100)² × 30 / 365`. SKEW describes asymmetry in the distribution of returns implied by option prices. For the index history used here, standardized skewness equals `(100 − SKEW) / 10`. A more negative value means the distribution leans further toward large losses. These are measures of how the market prices risk. They do not directly estimate how often a crash will occur.

## 3. Methodology

### Measuring the credit–skew relationship

A simple correlation tells us whether spreads and skew move together. A market sell-off, however, can move both at once. We use a linear regression because it lets us estimate the average change in skew associated with a wider spread while holding the stock return constant. We work with changes because our question concerns what happens *when credit weakens*. Two series can stay high for years without moving together from one month to the next.

In Model A, $Y_t$ is an option measure, such as standardized skewness, $C_t$ is the Baa spread in percentage points, and $R_t$ is the S&P 500 log return. The subscript $t$ denotes a month or a week, depending on the sample. The symbol $\Delta$ means the change since the previous period, so $\Delta C_t=C_t-C_{t-1}$. We estimate a separate regression for each option measure using ordinary least squares, which chooses the coefficients that minimize the sum of squared differences between observed and fitted changes.

$$
\Delta Y_t = \alpha_A + \beta_A \Delta C_t + \gamma_A R_t + \varepsilon_{A,t}.
$$

Here $\alpha_A$ is the intercept and $\varepsilon_{A,t}$ is the part of the change the model leaves unexplained. To interpret $\beta_A$, consider two months with the same stock return. If the Baa spread widens by one percentage point more in one month, the fitted change in $Y$ differs by $\beta_A$. For standardized skewness, we expect a negative coefficient because a more negative value means greater downside asymmetry.

Two months with the same stock return can still differ in how volatile investors expect the market to be. Model B therefore adds the change in 30-day implied variance, $V_t$, computed from VIX.

$$
\Delta Y_t = \alpha_B + \beta_B \Delta C_t + \gamma_B R_t + \delta_B \Delta V_t + \varepsilon_{B,t}.
$$

Comparing $\beta_A$ with $\beta_B$ shows whether accounting for variance changes the size or sign of the credit relationship. For example, the monthly estimate of $\beta_B$ for standardized skewness is 0.34. For two months with the same stock return and variance change, a spread that widens by half a percentage point more in one month corresponds to a fitted skewness change that is 0.17 units higher. Both markets can still react to the same news, so we interpret this slope as an association. A further monthly check adds the change in the gap between 10-year and 3-month Treasury yields to account for shifts in the yield curve.

### Timing, annual changes and company comparisons

To test which market moves first, we move the outcome forward in time. The monthly regressions ask whether past changes in one market help explain the next change in the other after accounting for the outcome’s own recent changes and the current change in implied variance. The main weekly timing test asks whether this week’s spread change predicts the change in the option measure *over the following four weeks*, $Y_{t+4}-Y_t$. It controls for this week’s stock return, realized variance and change in implied variance, plus four weeks of past values of those controls and past changes in credit and the option measure. We repeat the test with credit as the outcome. Starting the four-week window at the end of week $t$ excludes the move that already occurred that week.

For the longer-horizon tests, the outcome is the change in a credit spread over the past 12 months. We first fit the model with the annual change in implied variance and the annual S&P 500 log return, $R_{12,t}$. We then add one downside measure at a time. With $\Delta_{12}X_t=X_t-X_{t-12}$, the full model is

$$
\Delta_{12} C_t = a + b\,\Delta_{12} V_t + c\,R_{12,t} + d\,\Delta_{12} Y_t + u_t.
$$

The coefficient $d$ measures how much more the spread widened over the same year for a one-unit increase in the change in the downside measure, holding the other variables fixed. When $Y$ is put skew, that unit is one volatility point. At the company level, we use one observation per company per month and model the spread in basis points. Separate month and rating fixed effects allow the average spread to differ by calendar month and credit rating. This lets us ask whether stock volatility or skewness helps explain differences in borrowing costs after accounting for rating, common market conditions, the company’s 12-month stock return and its bonds’ average remaining maturity.

### Uncertainty and hypothesis tests

Market movements cluster in time. A regression can have larger errors during a crisis, and an unusually large error this month can be followed by another next month. We use Newey–West standard errors for the market regressions to account for both patterns when calculating confidence intervals and p-values. The baseline uses a lag window based on sample size (five months for the full monthly regression). For the annual-change and monthly-level models, we allow 24 monthly lags because adjacent annual changes share eleven months of data and spread levels are persistent. The company panel has two sources of dependence, so we cluster its standard errors by company and by month. This allows repeated observations on one borrower to be related over time and different borrowers to be affected by the same monthly shock.

For the main weekly and strand-specific tests, we specified the hypotheses before estimating the models. We test whether the coefficient differs from zero using a two-sided p-value. A directional claim requires both the predicted sign and a p-value below 0.05. Testing several related measures increases the chance that at least one appears significant by chance. We therefore use Holm-adjusted p-values within each prespecified group. For example, the four same-week option measures form one group, and the four measures in each direction of the weekly timing test form separate groups. The two company-level hypotheses form another group. The direct put-skew test uses one option measure per credit series, with no adjustment across the five credit series.

## 4. What the market indexes show

Two crises illustrate the measurement problem. Between August and November 2008, the Baa spread rose from 3.26 to 5.68 percentage points, and VIX rose from 20.7 to 62.7. Standardized skewness became more negative, moving from −1.16 to −1.88. Between January and March 2020, the Baa spread again widened, from 2.01 to 3.42 points, and VIX rose from 13.9 to 57.7. This time skewness became *less* negative, moving from −3.15 to −2.06. Both episodes show a sharp increase in the size of priced risks. They give different answers about asymmetry.

**Figure 1. The Baa spread, VIX and standardized skewness around the 2008 and 2020 crises**

![Baa spread, VIX and standardized skewness in 2008 and 2020](figures/writeup_fig1_crises.png)

Monthly averages. Dots mark the months compared in the text. Both crises raised the spread and VIX, but skewness became more negative in 2008 and less negative in 2020.

Across the full monthly sample, a one-percentage-point widening in the Baa spread is associated with a **0.34 increase** in standardized skewness after controlling for stock returns and implied variance (p = 0.009). We expected a decrease. Standardized skewness also tends to rise when VIX rises (p = 0.008). One explanation is that skewness scales the third moment, which captures asymmetry, by volatility cubed. As volatility rises, a larger downside move can be less extreme relative to the rest of the distribution. We also approximate the unscaled third moment by multiplying standardized skewness by 30-day variance raised to the power of 1.5. Its credit coefficient is negative before we control for variance (t = −2.72) and positive afterward (t = 2.82). Variance enters the construction of this measure directly.

The monthly timing tests give one result in the expected direction. Wider spreads precede more negative skewness one month later (p = 0.010), while skewness has little predictive value for next month’s spread change (p = 0.61). Monthly averages blur the timing because a daily move late in one month contributes to two successive changes in averages. The weekly tests provide a cleaner check.

In the same-week regression, the Baa coefficient for standardized skewness is close to zero (t = 0.07). We also consider the variance risk premium, measured here as VIX squared minus realized variance over the previous 21 trading days, and VVIX, the option-implied volatility of VIX itself. Of the four same-week measures, only the variance premium is significant after adjustment, and it *falls* as credit weakens (adjusted p = 0.034). Realized variance can jump quickly during a sell-off, reducing this difference. None of the four measures shows significant predictability from Baa spread changes over the following four weeks. In the reverse direction, only VVIX is significant. A rise precedes *narrower* spreads (adjusted p = 0.003). Forecast gains for skew are modest. Adding credit history reduces squared error for next week’s standardized skewness by 0.15% in a linear model and 1.31% using boosted trees.

## 5. Strand 1 · Does high-yield credit have a stronger link?

High-yield borrowers are more exposed to default, so their debt is a natural place to look for a stronger link with downside risk. We compare the Baa spread with two investment-grade and two high-yield measures. For each rating group, one measure is a Bloomberg option-adjusted spread, which accounts for options embedded in bonds. The other is the loss on a corporate bond exchange-traded fund (ETF) relative to a Treasury ETF of similar duration. A positive value means corporate bonds underperformed Treasuries. We use each series’ full history and compare them over a common period starting in April 2007.

As a benchmark, we test whether a weak S&P 500 return is followed by weaker credit the next week, controlling for the current week’s credit change. The relationship holds for Baa (t = −4.67), the investment-grade ETF (−2.14) and the investment-grade index spread (−2.30). Both high-yield estimates have the expected sign but are too imprecise to establish a lead (ETF t = −1.41, index spread t = −1.56). The same split appears on the common dates. The agreement across the two high-yield measures makes ETF pricing an unlikely explanation on its own.

None of the five credit measures has a significant same-week relationship in the expected direction with any of the four option measures after controlling for returns and variance and adjusting for multiple tests. For example, on common dates a one-standard-deviation widening in the high-yield index spread is associated with a 0.016 standard-deviation increase in standardized skewness. Its approximate 95% interval runs from −0.06 to +0.09. This leaves room for a small weekly effect but makes a large average response unlikely in this model. Comparing the investment-grade and high-yield coefficients on common dates gives no consistent high-yield advantage. That comparison is descriptive.

**Figure 2. Weekly results by credit measure, on common dates from April 2007**

![Lead of stock returns over credit, and same-week skewness response, by credit measure](figures/writeup_fig2_strand1.png)

Left: the coefficient on this week’s S&P 500 return when explaining next week’s credit change. A negative value means a weak return is followed by weaker credit. Right: the same-week credit coefficient for standardized skewness, controlling for the stock return and the change in variance. Both are measured in standard deviations. Filled markers are significant in the expected direction; the skewness tests use the Holm adjustment across the four option measures.

## 6. Strand 2 · What explains spreads over a year?

Weekly changes might miss a relationship that develops slowly. We therefore compare each month with the same month a year earlier. Credit is now the outcome. We test whether the 12-month change in a spread is related to the 12-month change in implied variance, controlling for the S&P 500 return over those 12 months. Alongside Baa and the two Bloomberg spreads, we use the Federal Reserve’s Gilchrist–Zakrajšek (GZ) corporate spread and its excess bond premium, the part of the GZ spread left after accounting for estimated default risk. We also fit the models to levels as a check. Both specifications use 24 monthly lags for the standard errors because annual changes overlap and spread levels are persistent.

**Implied variance has a positive relationship with all five credit measures.** A one-standard-deviation increase in the annual change in variance is associated with a 0.53 to 0.70 standard-deviation increase in the annual spread change, holding stock returns constant (t = 4.03 to 6.51). All five relationships are also positive and significant in levels.

**Figure 3. Twelve-month changes in the Baa spread and in implied variance**

![Twelve-month changes in the Baa spread and implied variance, 1991 to 2026](figures/writeup_fig3_annual_changes.png)

Each series is divided by its own standard deviation so both fit on one scale. Shaded areas are recessions. The two rise together in each of the larger stress periods, including 2001, 2008 and 2020. Unlike the regressions, the figure does not control for stock returns.

Of the four additional option measures, only the variance premium meets the directional test. Its coefficient is positive for investment-grade and high-yield spreads in annual changes (adjusted p = 0.043 and 0.009). It adds less than half a percentage point to the variation explained in either model. The result falls short of significance for Baa, the GZ spread and the excess bond premium, and for all five measures in levels. Standardized skewness never meets the directional test. In levels, higher VVIX is associated with narrower spreads for all five measures, the opposite of the proposed relationship.

## 7. Strand 3 · What do S&P 500 puts add?

Using daily S&P 500 index option quotes available from 2014, we compare two puts with the same 30-day maturity. A 25-delta put protects against a deeper decline than a 50-delta put, which we use as the at-the-money benchmark. We use fitted end-of-day volatilities, interpolating across deltas and using nearby expirations to estimate a common 30-day maturity. **Put skew** is the difference between the two implied volatilities, measured in volatility points. For example, if the downside put trades at 24% implied volatility and the at-the-money put at 20%, put skew is 4 points. The gap expresses the extra cost of downside protection in volatility units.

Across 658 weekly observations, none of the five credit measures shows a significant positive same-week relationship with put skew after the controls. The investment-grade ETF estimate is significant in the opposite direction (t = −2.78). The annual changes give a different result.

**Table 1. Change in credit spreads per volatility point of put skew, measured over 12 months**

| Credit measure | Estimated difference (basis points) | p-value |
|:---|---:|---:|
| Baa minus 10-year Treasury | +17.5 | <0.001 |
| GZ spread | +9.3 | 0.027 |
| Excess bond premium | −1.5 | 0.736 |
| Investment-grade index spread | +4.1 | 0.105 |
| High-yield index spread | +30.8 | 0.018 |

All rows use 141 monthly observations from January 2015 through September 2026 and control for the annual change in implied variance and the annual stock return. One basis point equals 0.01 percentage point. The prespecified p-values are unadjusted across credit measures.

For Baa, a put-skew increase of one volatility point over the year is associated with about 17.5 basis points more spread widening, holding the controls fixed. The GZ and high-yield spreads also show significant increases. The evidence is weaker for the investment-grade spread and absent for the excess bond premium. Replacing put skew with Cboe standardized skewness on exactly the same months gives no significant relationship for any of the five. The difference between measures therefore persists when the sample dates are held fixed.

### Does the gap widen relative to overall volatility?

We added the following checks after seeing the main results. Put skew in volatility points has a weekly correlation of 0.84 with VIX. A volatility gap of 4 points on an at-the-money volatility of 20% and a gap of 8 points on 40% both represent the same 20% markup. Dividing each day’s gap by its at-the-money volatility lets us test whether that proportional markup changes with credit.

**Figure 4. VIX, put skew in volatility points, and put skew relative to at-the-money volatility**

![VIX, put skew in points and put skew as a share of at-the-money volatility, 2014 to 2026](figures/writeup_fig4_put_skew.png)

Weekly, 2014–2026. In the six weeks to 18 March 2020, VIX rose from 15 to 76 and the put-skew gap from 3.3 to 12.7 points, while the gap as a share of at-the-money volatility fell from 27% to 18%. Across all weeks, the gap in points has a correlation of 0.84 with VIX and the proportional markup a correlation of −0.15. The break in early 2019 reflects missing volatilities in the source files.

Over the four weeks following weaker credit, put skew in points rises significantly for all five credit measures. VIX shows the same pattern. The four-week relationship disappears for all five when we use the proportional markup. In 12-month changes, the markup also has no significant association with any credit measure. Yet the gap in points remains significant for Baa, GZ and high-yield spreads even after we add implied volatility itself alongside implied variance. In levels, the markup is significant for four of the five measures. Levels can move together for long periods in this short sample, so we give more weight to the prespecified annual changes.

**Figure 5. Annual changes in the Baa spread against put skew in points and as a share of at-the-money volatility**

![Scatter of 12-month changes in the Baa spread against 12-month changes in put skew, in volatility points and as a share of at-the-money volatility](figures/writeup_fig5_put_skew_changes.png)

Each dot is one month from January 2015 through September 2026, holding the annual change in implied variance and the annual stock return fixed. The left panel is the prespecified test in the first row of Table 1. The right panel replaces the gap in points with the proportional markup, a check added after seeing the results. Neighbouring months share 11 of their 12 months, so the dots are not independent; the p-values allow for this overlap. The upward slope on the left flattens on the right (+0.4 basis points per percentage point, p = 0.52).

## 8. Strand 4 · Does a company’s own stock risk explain its spread?

Index spreads average across many borrowers, so a link with downside risk could be diluted at the market level. Company data let us compare each borrower’s bond spread with the risk in its own stock. Ideally we would measure that risk from each company’s options, as Cremers, Driessen, Maenhout and Weinbaum (2008) do. Option data for individual companies were not available for this project, so we measure stock risk from past daily returns instead.

Bond yields come from WRDS Bond Returns, which reports end-of-month prices and yields for U.S. corporate bonds based on TRACE, the system through which dealers report bond trades. For each bond and month, the spread is its yield minus the Treasury yield with the same remaining maturity, interpolated from FRED’s constant-maturity Treasury yields. We exclude convertible bonds, bonds with less than one or more than 30 years to maturity, and bonds after a default. We match bonds to listed companies in CRSP and average each company’s spreads, weighting each bond by the amount outstanding. As is common in this literature, we leave out financial companies and utilities, whose capital structures are shaped by regulation. The panel runs from July 2002 through December 2025 and contains 147,336 company-months for 1,344 companies, between 358 and 633 in any month. The spreads behave as expected. The median is 143 basis points for BBB-rated companies and 486 for B-rated companies, and the median across companies peaked at 829 basis points in December 2008.

From each company’s daily stock returns over the previous six months (126 trading days), we compute two measures. **Volatility** is the standard deviation of daily returns, expressed as an annual percentage. **Skewness** describes the asymmetry of those returns. As with the index measure, a more negative value means the distribution leans further toward large losses.

The regression compares companies with the same credit rating in the same month. It relates each company’s spread to its volatility and skewness, controlling for its 12-month stock return and the average remaining maturity of its bonds. The standard errors allow for correlation across months for the same company and across companies in the same month. To limit the influence of distressed bonds and extreme returns, we cap the spread, volatility, skewness and stock return at their 1st and 99th percentiles. We set two directional tests before downloading the data. Spreads should rise with volatility, and at a given volatility, spreads should be wider when skewness is more negative. We apply the Holm adjustment across the two tests.

**Volatility has a strong positive relationship with spreads.** Among companies with the same rating in the same month, a one-point increase in annualized volatility is associated with a spread 7.8 basis points wider (t = 20.67). One standard deviation of volatility, 22.5 points, corresponds to about 175 basis points. The relationship also holds within each company over time. When a company’s own stock becomes more volatile, its spread tends to widen by a similar amount (7.2 basis points per point, t = 19.85). This repeats the finding of Campbell and Taksler (2003) in a later sample.

**Skewness adds nothing once volatility is accounted for.** The estimate has the opposite sign to the hypothesis and is not significant (p = 0.13). A one-standard-deviation difference in skewness corresponds to 2.5 basis points, with an approximate 95% interval from −0.7 to +5.7 basis points. With almost 150,000 observations, the estimate is precise. The interval rules out an effect larger than about one-thirtieth of the volatility effect. Skewness also stays close to zero within companies over time and in each rating group.

**Figure 6. Company bond spreads against stock volatility and skewness**

![Binned scatter of company bond spreads against stock volatility and skewness](figures/writeup_fig6_firm.png)

Each dot averages one-twentieth of the 147,336 company-months, sorted by volatility (left) or skewness (right). Both panels compare companies with the same rating in the same month and hold the other measures fixed. Lines show the regression slopes in the first row of Table 2. The slice with the most negative skewness has a slightly lower average spread than the middle slices, not a higher one.

**Table 2. Difference in company bond spreads per unit of stock risk**

| Sample and comparison | Volatility, per point (basis points) | p-value | Skewness, per unit (basis points) | p-value |
|:---|---:|---:|---:|---:|
| All companies, same month and rating | +7.8 | <0.001 | +2.2 | 0.126 |
| Same company over time | +7.2 | <0.001 | +0.4 | 0.727 |
| Investment-grade companies | +2.1 | <0.001 | +0.1 | 0.841 |
| High-yield companies | +7.4 | <0.001 | +1.4 | 0.569 |

Volatility is annualized and measured in percentage points. One standard deviation is 22.5 points for volatility and 1.15 for skewness. All rows control for the 12-month stock return, remaining maturity, rating and month. The second row also compares each company only with itself over time. Investment grade means a rating of BBB− or better. The rows use 147,336, 147,326, 76,904 and 53,930 company-months. The first row holds the prespecified tests; their Holm-adjusted p-values are <0.001 and 0.126.

The volatility relationship is about three and a half times as large in basis points for high-yield companies as for investment-grade companies. Strand 1 found no consistent high-yield advantage in the index measures. Here the difference is clear for volatility, but skewness stays near zero in both groups. That comparison is descriptive.

These stock measures look backward. Six months of daily returns rarely include the kind of crash that options are priced to cover. Skewness estimated from 126 returns is also noisy, which pulls its estimated relationship toward zero. Cremers, Driessen, Maenhout and Weinbaum (2008) find that the level and slope of implied volatility from individual stock options help explain company spreads, and that option-implied volatility improves on historical volatility. Our results therefore do not contradict theirs. They show that any skew link at the company level is not visible in past stock returns. The regressions also describe movement in the same month and do not show which market moves first.

## 9. Discussion and conclusion

Corporate spreads rise with implied variance across all five credit measures. A more specific question is whether wider spreads signal that investors attach extra weight to large stock market losses. Neither the long history of Cboe SKEW nor the weekly high-yield tests show that relationship consistently.

The put data identify where an additional link does appear. Wider Baa, GZ and high-yield spreads accompany a larger gap in volatility points over the same year. Evidence that the gap widens *relative to at-the-money volatility* is much weaker. The option sample starts after the 2008 financial crisis and includes one major shock in 2020 and smaller stress periods in 2015–16 and 2022. Adjacent annual changes share eleven months of data, so 141 observations contain far fewer independent episodes. The most defensible reading is that credit conditions and the price of downside protection move together at this horizon. Both can respond to the same economic news, and the estimates cannot establish which market drives the other.

The company-level panel gives the same answer with far more observations. Companies whose stocks are more volatile pay wider spreads, and a company’s spread tends to widen when its own stock becomes more volatile. At a given volatility, the skewness of past returns adds nothing, and the estimate is precise enough to rule out more than a small effect. Across index and company data, credit spreads track the size of equity risk rather than the shape of its downside. The one setting this project could not test is option-implied skew for individual companies, where Cremers, Driessen, Maenhout and Weinbaum (2008) report a relationship. Company-level option data would be the natural next step.

## References

Campbell, J. Y., and G. B. Taksler (2003). Equity volatility and corporate bond yields. *Journal of Finance*, 58(6), 2321–2350. [Article](https://onlinelibrary.wiley.com/doi/10.1046/j.1540-6261.2003.00607.x)

Cremers, M., J. Driessen, and P. Maenhout (2008). Explaining the level of credit spreads: Option-implied jump risk premia in a firm value model. *Review of Financial Studies*, 21(5), 2209–2242. [Article](https://academic.oup.com/rfs/article-abstract/21/5/2209/1565190)

Cremers, M., J. Driessen, P. Maenhout, and D. Weinbaum (2008). Individual stock-option prices and credit spreads. *Journal of Banking & Finance*, 32(12), 2706–2715. [Article](https://doi.org/10.1016/j.jbankfin.2008.07.005)

Kwan, S. H. (1996). Firm-specific information and the correlation between individual stocks and bonds. *Journal of Financial Economics*, 40(1), 63–80. [Article](https://www.sciencedirect.com/science/article/pii/0304405X95008364)

**Supporting results in the project repository.** The monthly regressions and crisis comparisons are in [the monthly report](results_summary.md). The timing tests and forecast comparisons are in [the weekly report](results_summary_weekly.md). The [credit and put-skew report](results_phase1.md) provides the full estimates by credit measure, sample and specification. The company-level estimates, sample construction and data checks are in [the firm-level report](results_firm_level.md).
