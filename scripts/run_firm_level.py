"""Firm level: firm bond spreads and firm stock risk (config.yaml, section `firm_level`).

Steps:
  1. WRDS extracts (Bond Returns, bond-CRSP link, CRSP daily), cached in data/raw/wrds/ (licensed,
     git-ignored); the login is read from ~/.pgpass;
  2. firm-month panel, cached in data/processed/firm_level_panel.parquet and rebuilt when the raw
     files or src/firm_level.py change;
  3. claims F1 (volatility) and F2 (skewness), and the secondary specifications;
  4. reports/tables/firm_level_*, reports/figures/firm_level_*.png, reports/results_firm_level.md.

Usage:
    python scripts/run_firm_level.py              # uses the cached WRDS files when present
    python scripts/run_firm_level.py --refresh    # downloads from WRDS again
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src import firm_level as fl  # noqa: E402
from src.report_firm_level import coef_figure, series_figure, write_report  # noqa: E402
from src.utils import load_config, repo_path, save_table  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def load_panel(cfg: dict, refresh: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    files = fl.raw_files(ROOT, cfg)
    cache = ROOT / cfg["firm_level"]["panel_cache"]
    cons_cache = cache.with_name(cache.stem + "_construction.csv")
    sources = [files["bonds"], files["link"], Path(fl.__file__), *files["crsp"].glob("*.parquet")]
    newest = max(p.stat().st_mtime for p in sources)
    if not refresh and cache.exists() and cons_cache.exists() and cache.stat().st_mtime > newest:
        panel = pd.read_parquet(cache)
        panel["month"] = pd.PeriodIndex(panel["month"], freq="M")
        return panel, pd.read_csv(cons_cache)
    curve = fl.treasury_curve(repo_path(cfg, "raw"), cfg, refresh=refresh)
    panel, construction = fl.build_panel(fl.load_raw(ROOT, cfg), cfg, curve)
    out = panel.copy()
    out["month"] = out["month"].astype(str)
    cache.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(cache, index=False)
    construction.to_csv(cons_cache, index=False)
    return panel, construction


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--refresh", action="store_true", help="download from WRDS again")
    parser.add_argument("--config", default=None, help="path to config.yaml (default: repository root)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    tables_dir, fig_dir, reports_dir = repo_path(cfg, "tables"), repo_path(cfg, "figures"), repo_path(cfg, "reports")

    print("1/4 WRDS data ...")
    fl.pull_wrds(ROOT, cfg, refresh=args.refresh)
    print("2/4 Firm-month panel ...")
    panel, construction = load_panel(cfg, args.refresh)
    info = fl.pull_info(ROOT, cfg)
    print(f"    {len(panel):,} firm-months, {panel['permno'].nunique():,} firms, "
          f"{panel['month'].min()} to {panel['month'].max()}")

    print("3/4 Regressions ...")
    res = fl.run_firm_level(panel, cfg)
    for _, r in res["claims"].iterrows():
        print(f"    {r['claim']} {r['term']:<5} coef {r['coef']:+.3f}  t {r['t']:6.2f}  Holm p {r['p_holm']:.3g}  "
              f"{'verified' if r['verified'] else 'not verified'}")

    print("4/4 Tables, figures, report ...")
    desc = fl.describe(res["sample"])
    medians = fl.monthly_medians(res["sample"])
    save_table(construction, "firm_level_sample_construction", tables_dir, index=False)
    save_table(desc, "firm_level_descriptives", tables_dir)
    save_table(res["claims"], "firm_level_claims", tables_dir, index=False)
    save_table(res["table"], "firm_level_coefficients", tables_dir, index=False)
    figs = {"coef": coef_figure(res, cfg, fig_dir / "firm_level_coefficients.png"),
            "series": series_figure(medians, fig_dir / "firm_level_medians.png")}
    write_report(reports_dir / "results_firm_level.md", cfg, construction, desc, res, info, figs)
    print(f"    wrote {reports_dir / 'results_firm_level.md'}")


if __name__ == "__main__":
    main()
