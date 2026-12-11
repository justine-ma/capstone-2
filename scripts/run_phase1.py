"""Phase 1, Strand A: the weekly tests with high-yield and investment-grade credit measures.

Steps (config.yaml, section `phase1`):
  1. weekly panel (as in run_weekly.py) plus bond-ETF credit losses and, when the export files
     exist, Bloomberg index OAS, all on the same weekly sample days;
  2. Strand A, claims A1-A3 for every credit measure, on its own sample and on the common sample;
  3. Strand B, claims B1-B2 on monthly spread levels (12-month changes and levels);
  4. when the SPX option files exist: daily 30-day put skew, claims P1 (weekly) and P2 (monthly);
  5. reports/tables/phase1_*, reports/figures/phase1_*.png, reports/results_phase1.md.

Usage:
    python scripts/run_phase1.py              # uses cached raw files in data/raw/ when present
    python scripts/run_phase1.py --refresh    # downloads every source again
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src import phase1  # noqa: E402
from src.build_panel import build_monthly_panel  # noqa: E402
from src.data_sources import (fetch_all, fetch_phase1_sources, fetch_weekly_sources,  # noqa: E402
                              load_manual_series)
from src.report_phase1 import (claims_figure, put_skew_coef_figure, put_skew_series_figure,  # noqa: E402
                               write_phase1_summary)
from src.spx_options import coverage_table, load_put_skew  # noqa: E402
from src.utils import load_config, repo_path, save_table  # noqa: E402
from src.weekly_panel import build_weekly_panel, daily_frame, save_weekly_panel  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--refresh", action="store_true", help="download every source again")
    parser.add_argument("--config", default=None, help="path to config.yaml (default: repository root)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    hy = cfg["phase1"]["high_yield"]
    raw_dir, processed_dir = repo_path(cfg, "raw"), repo_path(cfg, "processed")
    tables_dir, fig_dir, reports_dir = repo_path(cfg, "tables"), repo_path(cfg, "figures"), repo_path(cfg, "reports")

    print("1/5 Data and weekly panel ...")
    raw = fetch_weekly_sources(cfg, raw_dir, refresh=args.refresh)
    etf_raw = fetch_phase1_sources(cfg, raw_dir, refresh=args.refresh)
    oas_raw = {name: load_manual_series(ROOT / rel, name, "Bloomberg", Path(rel).stem.split("_")[1])
               for name, rel in hy["bloomberg_files"].items()}
    put_skew = load_put_skew(ROOT, cfg, refresh=args.refresh)
    for r in etf_raw.values():
        print(f"    {r.name:<6} {r.source:<14} {r.path.name}  ({r.data.index.min().date()} to {r.data.index.max().date()})")
    for name, r in oas_raw.items():
        print(f"    {name:<6} " + (f"Bloomberg      {r.path.name}" if r else "no export file, skipped"))
    print("    put_skew " + (f"SPX options    {put_skew.index.min().date()} to {put_skew.index.max().date()}, "
                             f"{len(put_skew)} days" if put_skew is not None else "no option files, skipped"))

    panel = build_weekly_panel(raw, cfg)
    panel = phase1.add_credit_measures(panel, phase1.credit_levels(etf_raw, oas_raw, cfg))
    if put_skew is not None:
        rel_skew = put_skew["put_skew"] / (100 * put_skew["iv_atm"])    # post-hoc robustness only
        panel = phase1.add_credit_measures(panel, {"put_skew": put_skew["put_skew"], "rel_skew": rel_skew})
    save_weekly_panel(panel, processed_dir / "phase1_weekly_panel.csv")

    print("2/5 Strand A: claims A1-A3 for each credit measure ...")
    results = phase1.run_strand_a(panel, cfg)
    print(f"    credit measures: {', '.join(results['credits'])}; "
          f"common sample from {results['common_start'].end_time.date()}")
    save_table(results["spans"], "phase1_samples", tables_dir, index=False)
    save_table(results["claims"], "phase1_claims", tables_dir, index=False)
    save_table(results["a3"], "phase1_a3_hy_vs_ig", tables_dir, index=False)
    save_table(results["primary"], "phase1_primary_by_credit", tables_dir, index=False)

    print("3/5 Strand B: claims B1-B2 on monthly spread levels ...")
    monthly = build_monthly_panel(fetch_all(cfg, raw_dir, refresh=args.refresh), cfg, method=cfg["aggregation"])
    daily = daily_frame(raw, cfg["weekly"]["rv_window_days"], pd.Timestamp(cfg["weekly"]["vvix_start"]))
    extra = {k: v for k, v in phase1.credit_levels(etf_raw, oas_raw, cfg).items() if k in oas_raw}
    if put_skew is not None:
        extra.update(put_skew=put_skew["put_skew"], rel_skew=rel_skew)
    lpanel = phase1.levels_panel(monthly, daily, extra)
    levels = phase1.strand_b(lpanel, cfg)
    save_table(levels, "phase1_levels", tables_dir, index=False)

    ps_results = None
    if put_skew is not None:
        print("4/5 Put skew: claims P1 (weekly) and P2 (monthly) ...")
        ps_results = phase1.run_put_skew_weekly(panel, cfg)
        ps_results["levels"] = phase1.put_skew_levels(lpanel, cfg)
        ps_results["coverage"] = coverage_table(put_skew)
        save_table(ps_results["coverage"], "phase1_put_skew_coverage", tables_dir)
        save_table(ps_results["claims"], "phase1_put_skew_weekly", tables_dir, index=False)
        save_table(ps_results["primary"], "phase1_put_skew_primary", tables_dir, index=False)
        save_table(ps_results["levels"], "phase1_put_skew_levels", tables_dir, index=False)
        weeks = panel.loc[panel["put_skew"].notna()]
        ps_results["corr_vix"] = {c: weeks[c].corr(weeks["vix"]) for c in ("put_skew", "rel_skew")}
        ps_results["robust_weekly"] = phase1.put_skew_robustness_weekly(panel, cfg)
        ps_results["robust_monthly"] = phase1.put_skew_robustness_monthly(lpanel, cfg)
        save_table(ps_results["robust_weekly"], "phase1_put_skew_robust_weekly", tables_dir, index=False)
        save_table(ps_results["robust_monthly"], "phase1_put_skew_robust_monthly", tables_dir, index=False)
        ps_results["figures"] = [
            put_skew_series_figure(panel, cfg, fig_dir / "phase1_put_skew_series.png"),
            put_skew_coef_figure(ps_results, fig_dir / "phase1_put_skew_claims.png"),
        ]
    else:
        print("4/5 Put skew: no option files, skipped")

    print("5/5 Figure and reports/results_phase1.md ...")
    fig = claims_figure(results["claims"], results["credits"], fig_dir / "phase1_claims.png")
    write_phase1_summary(reports_dir / "results_phase1.md", cfg, etf_raw, oas_raw, results, fig, tables_dir,
                         levels, ps_results)
    print("Done.")


if __name__ == "__main__":
    main()
