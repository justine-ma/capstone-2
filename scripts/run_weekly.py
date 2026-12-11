"""Weekly analysis: download (cached) -> weekly panel -> tables, figures and results_summary_weekly.md.

Steps (config.yaml, section `weekly`):
  1. weekly panel from daily BAA10Y, VIX, SKEW, S&P 500 and VVIX, all sampled on the same day;
  2. downside-risk measures: skew_std, m3_proxy, variance risk premium, VVIX;
  3. core regressions, primary tests, local projections, state dependence, structural break,
     rolling coefficients and robustness;
  4. out-of-sample forecast comparison (linear regression and gradient-boosted trees).

Usage:
    python scripts/run_weekly.py              # uses cached raw files in data/raw/ when present
    python scripts/run_weekly.py --refresh    # downloads every source again
    python scripts/run_weekly.py --skip-forecasts
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src import forecasting, weekly_analysis as wa, weekly_figures  # noqa: E402
from src.data_sources import fetch_weekly_sources  # noqa: E402
from src.descriptives import summary_statistics  # noqa: E402
from src.report_weekly import write_weekly_summary  # noqa: E402
from src.utils import load_config, repo_path, save_table  # noqa: E402
from src.weekly_panel import (build_weekly_panel, daily_frame, save_weekly_panel,  # noqa: E402
                              weekly_data_quality)


def descriptives(panel: pd.DataFrame, cfg: dict) -> dict:
    w = cfg["weekly"]
    changes = [w["credit_var"], "d_vix", w["volatility_control"]] + list(w["downside_risk_vars"]) + ["ret_sp", "rv_week"]
    summary = summary_statistics(panel[changes]).loc["change"]
    corr_vars = [w["credit_var"], "d_vix"] + list(w["downside_risk_vars"]) + ["ret_sp"]
    return {"summary": summary, "correlations": panel[corr_vars].corr()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--refresh", action="store_true", help="download every source again")
    parser.add_argument("--config", default=None, help="path to config.yaml (default: repository root)")
    parser.add_argument("--skip-forecasts", action="store_true", help="skip step 4 (the slowest step)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    w = cfg["weekly"]
    raw_dir, processed_dir = repo_path(cfg, "raw"), repo_path(cfg, "processed")
    tables_dir, fig_dir, reports_dir = repo_path(cfg, "tables"), repo_path(cfg, "figures"), repo_path(cfg, "reports")

    print("1/6 Data: loading cached files or downloading ...")
    raw = fetch_weekly_sources(cfg, raw_dir, refresh=args.refresh)
    for r in raw.values():
        print(f"    {r.name:<12} {r.source:<14} {r.identifier:<8} {r.path.name}")

    print("2/6 Building weekly panels ...")
    panel = build_weekly_panel(raw, cfg)
    save_weekly_panel(panel, processed_dir / "weekly_panel.csv")
    alt = w["robustness"]["alt_week_ending"]
    alt_panel = build_weekly_panel(raw, cfg, week_ending=alt, strict=False) if alt else None
    if alt_panel is not None:
        save_weekly_panel(alt_panel, processed_dir / f"weekly_panel_{alt.lower()}.csv")
    daily = daily_frame(raw, w["rv_window_days"], pd.Timestamp(w["vvix_start"]))
    save_table(weekly_data_quality(panel, daily, w["week_ending"]), "weekly_data_quality", tables_dir)
    print(f"    {len(panel)} weeks, {panel['date'].min().date()} to {panel['date'].max().date()}")

    print("3/6 Descriptives and timing diagnostics ...")
    desc = descriptives(panel, cfg)
    save_table(desc["summary"], "weekly_summary_statistics", tables_dir)
    save_table(desc["correlations"], "weekly_correlations_changes", tables_dir, floatfmt=".3f")
    change_cols = [w["credit_var"], "d_vix", w["volatility_control"]] + list(w["downside_risk_vars"]) + ["ret_sp"]
    diagnostics = {"autocorrelations": wa.autocorrelations(panel, change_cols),
                   "return_lead": wa.return_lead_check(panel, cfg)}
    save_table(diagnostics["autocorrelations"], "weekly_autocorrelations", tables_dir, floatfmt=".3f")
    save_table(diagnostics["return_lead"], "weekly_return_lead_check", tables_dir)

    print("4/6 Regressions, local projections, state dependence, break, rolling, robustness ...")
    core = wa.weekly_core(panel, cfg)
    lps = wa.run_local_projections(panel, cfg)
    primary = wa.primary_tests(core, lps, cfg)
    state = wa.state_dependence(panel, cfg)
    brk = wa.break_test(panel, cfg)
    roll = wa.rolling_coefficients(panel, cfg)
    rob = wa.robustness(panel, alt_panel, cfg)
    for df, name in ((core, "weekly_core_regressions_long"), (lps, "weekly_local_projections"),
                     (primary, "weekly_primary_tests"), (state, "weekly_state_dependence"),
                     (brk, "weekly_break_test"), (roll, "weekly_rolling_coefficients"),
                     (rob, "weekly_robustness")):
        save_table(df, name, tables_dir, index=False)

    if args.skip_forecasts:
        print("5/6 Forecasts skipped (--skip-forecasts).")
        fc = pd.DataFrame(columns=["direction", "target", "added", "model", "oos_start", "oos_end", "N_oos",
                                   "oos_r2_vs_benchmark", "cw_t", "cw_p", "dm_t", "dm_p"])
    else:
        print("5/6 Out-of-sample forecasts (expanding window, runs in parallel) ...")
        fc, fc_preds = forecasting.run_forecasts(panel, cfg)
        save_table(fc, "weekly_forecasts", tables_dir, index=False)
        fc_preds.to_csv(processed_dir / "weekly_forecast_predictions.csv", index=False)

    print("6/6 Figures and reports/results_summary_weekly.md ...")
    figures = {
        "ts": weekly_figures.time_series_new_measures(panel, raw["usrec"].data, fig_dir / "weekly_ts_vrp_vvix.png"),
        "lp": weekly_figures.local_projection_figures(lps, cfg, fig_dir),
        "rolling": weekly_figures.rolling_figure(roll, raw["usrec"].data, cfg, fig_dir / "weekly_rolling_model_b.png"),
    }
    results = {"primary": primary, "diagnostics": diagnostics, "core": core, "local_projections": lps,
               "state_dependence": state, "break_test": brk, "robustness": rob, "forecasts": fc,
               "descriptives": desc, "figures": figures}
    write_weekly_summary(reports_dir / "results_summary_weekly.md", cfg, raw, panel, results, tables_dir)
    print("Done.")


if __name__ == "__main__":
    main()
