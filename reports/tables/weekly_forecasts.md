| direction | target | added | model | oos_start | oos_end | N_oos | oos_r2_vs_benchmark | cw_t | cw_p | dm_t | dm_p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| d_baa10y -> d_skew_std | d_skew_std | d_baa10y | linear | 2000-02-02 | 2026-10-28 | 1389 | 0.001511 | 2.658 | 0.003935 | 0.3744 | 0.3541 |
| d_baa10y -> d_skew_std | d_skew_std | d_baa10y | gradient boosting | 2000-02-02 | 2026-10-28 | 1389 | 0.01314 | 4.34 | 7.12e-06 | 2.843 | 0.002237 |
| d_skew_std -> d_baa10y | d_baa10y | d_skew_std | linear | 2000-02-02 | 2026-10-28 | 1389 | -0.00442 | -0.3128 | 0.6228 | -1.342 | 0.9101 |
| d_skew_std -> d_baa10y | d_baa10y | d_skew_std | gradient boosting | 2000-02-02 | 2026-10-28 | 1389 | 0.002579 | 1.768 | 0.03855 | 0.3947 | 0.3465 |
| d_baa10y -> d_m3_proxy | d_m3_proxy | d_baa10y | linear | 2000-02-02 | 2026-10-28 | 1389 | -0.008783 | -0.2547 | 0.6005 | -1.574 | 0.9423 |
| d_baa10y -> d_m3_proxy | d_m3_proxy | d_baa10y | gradient boosting | 2000-02-02 | 2026-10-28 | 1389 | 0.0258 | 2.222 | 0.01315 | 1.522 | 0.06403 |
| d_m3_proxy -> d_baa10y | d_baa10y | d_m3_proxy | linear | 2000-02-02 | 2026-10-28 | 1389 | -0.07462 | -1.157 | 0.8764 | -1.456 | 0.9273 |
| d_m3_proxy -> d_baa10y | d_baa10y | d_m3_proxy | gradient boosting | 2000-02-02 | 2026-10-28 | 1389 | -0.02278 | -1.478 | 0.9303 | -2.493 | 0.9937 |
| d_baa10y -> d_vrp | d_vrp | d_baa10y | linear | 2000-02-02 | 2026-10-28 | 1389 | -0.01709 | -1.56 | 0.9407 | -1.929 | 0.9732 |
| d_baa10y -> d_vrp | d_vrp | d_baa10y | gradient boosting | 2000-02-02 | 2026-10-28 | 1389 | -0.003105 | 0.6858 | 0.2464 | -0.2378 | 0.594 |
| d_vrp -> d_baa10y | d_baa10y | d_vrp | linear | 2000-02-02 | 2026-10-28 | 1389 | -0.03647 | -0.8848 | 0.8119 | -1.641 | 0.9496 |
| d_vrp -> d_baa10y | d_baa10y | d_vrp | gradient boosting | 2000-02-02 | 2026-10-28 | 1389 | 0.002244 | 1.822 | 0.03424 | 0.3898 | 0.3483 |
| d_baa10y -> d_vvix | d_vvix | d_baa10y | linear | 2017-02-01 | 2026-10-28 | 509 | -0.00376 | 0.2405 | 0.405 | -0.5461 | 0.7075 |
| d_baa10y -> d_vvix | d_vvix | d_baa10y | gradient boosting | 2017-02-01 | 2026-10-28 | 509 | 0.003565 | 1.367 | 0.08584 | 0.3144 | 0.3766 |
| d_vvix -> d_baa10y | d_baa10y | d_vvix | linear | 2017-02-01 | 2026-10-28 | 509 | 0.02799 | 2.646 | 0.004073 | 1.394 | 0.08168 |
| d_vvix -> d_baa10y | d_baa10y | d_vvix | gradient boosting | 2017-02-01 | 2026-10-28 | 509 | 0.0114 | 2.034 | 0.02096 | 0.7841 | 0.2165 |
