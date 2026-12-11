"""End-to-end run: download (cached) -> monthly panel -> all tables, figures and the results summary.

Usage:
    python scripts/run_all.py              # uses cached raw files in data/raw/ when present
    python scripts/run_all.py --refresh    # downloads every source again
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import descriptives, episodes, regressions, report, var_analysis  # noqa: E402
from src.build_panel import build_monthly_panel, data_quality_tables, save_panel  # noqa: E402
from src.data_sources import fetch_all  # noqa: E402
from src.utils import load_config, repo_path, sample_label, save_table  # noqa: E402

AGGREGATION_LABELS = {"mean": "monthly averages", "eom": "end-of-month values"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--refresh", action="store_true", help="download every source again")
    parser.add_argument("--config", default=None, help="path to config.yaml (default: repository root)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    raw_dir, processed_dir = repo_path(cfg, "raw"), repo_path(cfg, "processed")
    tables_dir, fig_dir, reports_dir = repo_path(cfg, "tables"), repo_path(cfg, "figures"), repo_path(cfg, "reports")

    print("1/7 Data: loading cached files or downloading ...")
    raw = fetch_all(cfg, raw_dir, refresh=args.refresh)
    for r in raw.values():
        print(f"    {r.name:<16} {r.source:<22} {r.identifier:<16} {r.path.name}")

    print("2/7 Building monthly panel ...")
    method = cfg["aggregation"]
    agg_label = AGGREGATION_LABELS[method]
    panel = build_monthly_panel(raw, cfg, method=method)
    save_panel(panel, processed_dir / "monthly_panel.csv")
    print(f"    {len(panel)} months, {sample_label(panel.index)}, {agg_label}")

    # The robustness panel uses the other aggregation method on the same raw data.
    eom_panel = None
    if cfg["robustness"]["run"] and cfg["robustness"]["end_of_month"] and method == "mean":
        eom_panel = build_monthly_panel(raw, cfg, method="eom")
        save_panel(eom_panel, processed_dir / "monthly_panel_eom.csv")

    coverage, alignment = data_quality_tables(raw, cfg, panel.index.min(), panel.index.max())
    save_table(coverage, "data_quality", tables_dir)
    save_table(alignment, "vix_skew_alignment", tables_dir)

    print("3/7 Descriptives ...")
    desc = descriptives.run(panel, cfg, tables_dir, fig_dir, agg_label)
    print("4/7 Regressions (core, lead-lag, robustness) ...")
    reg = regressions.run(panel, eom_panel, cfg, tables_dir, agg_label)
    print("5/7 VAR and Granger tests ...")
    var = var_analysis.run(panel, cfg, tables_dir)
    print("6/7 Stress episodes ...")
    epi = episodes.run(panel, cfg, tables_dir, fig_dir, agg_label)

    print("7/7 Writing reports/results_summary.md ...")
    report.write_results_summary(reports_dir / "results_summary.md", cfg, raw, panel,
                                 desc, reg, var, epi, agg_label)
    print("Done.")


if __name__ == "__main__":
    main()
