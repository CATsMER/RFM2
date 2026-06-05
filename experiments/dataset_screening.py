from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.screening_loaders import (  # noqa: E402,F401
    DatasetUnavailable,
    ensure_dataset_available,
    load_dataset,
    load_dunnhumby_complete_journey,
    load_olist,
)
from experiments.screening_report import build_dataset_quality_report, _quality_report_markdown  # noqa: E402
from experiments.screening_runner import (  # noqa: E402,F401
    _clean_screening_transactions,
    _limit_customers,
    infer_window,
    run_pipeline_for_dataset,
)
from experiments.screening_specs import DATASETS, OUTPUT_ROOT  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Download, normalize, and screen candidate transaction datasets.")
    parser.add_argument("--datasets", nargs="+", choices=sorted(DATASETS), default=list(DATASETS), help="Datasets to process.")
    parser.add_argument("--out", type=Path, default=None, help="Output directory. Defaults to outputs/dataset_screening/<timestamp>.")
    parser.add_argument("--download-only", action="store_true", help="Only download/check archives; do not run the CLV pipeline.")
    parser.add_argument("--skip-download", action="store_true", help="Use local files only.")
    parser.add_argument("--limit-customers", type=int, default=3000, help="Deterministic customer cap for screening runs. Use 0 for no cap.")
    parser.add_argument("--max-raw-rows", type=int, default=1_500_000, help="Raw row cap for very large CSV datasets. Use 0 for no cap.")
    parser.add_argument("--horizon-days", type=int, default=91)
    parser.add_argument("--washout-days", type=int, default=60)
    parser.add_argument("--maxiter", type=int, default=80)
    parser.add_argument("--skip-baselines", action="store_true", help="Do not add zero/global/customer-history baseline rows to the summary.")
    parser.add_argument("--skip-routed-analysis", action="store_true", help="Do not add assumption-routed analysis rows to the summary.")
    args = parser.parse_args()

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = args.out or (OUTPUT_ROOT / run_id)
    out_dir.mkdir(parents=True, exist_ok=True)

    selected = [DATASETS[key] for key in args.datasets]
    manifest_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []

    for spec in selected:
        dataset_out = out_dir / spec.key
        dataset_out.mkdir(parents=True, exist_ok=True)
        status = "ok"
        error = ""
        archive = spec.archive_path

        try:
            archive = ensure_dataset_available(spec, skip_download=args.skip_download)
            if args.download_only:
                n_txn = n_customers = None
            else:
                raw = load_dataset(spec, archive, max_raw_rows=None if args.max_raw_rows == 0 else args.max_raw_rows)
                raw = _clean_screening_transactions(raw)
                if args.limit_customers and args.limit_customers > 0:
                    raw = _limit_customers(raw, args.limit_customers)
                raw.to_csv(dataset_out / "normalized_transactions.csv", index=False)
                n_txn = int(len(raw))
                n_customers = int(raw["customer_id"].nunique())
                if n_customers < 20:
                    raise DatasetUnavailable(f"Only {n_customers} usable customers after normalization; too small for this pipeline.")
                rows = run_pipeline_for_dataset(
                    spec=spec,
                    raw=raw,
                    out_dir=dataset_out,
                    horizon_days=args.horizon_days,
                    washout_days=args.washout_days,
                    maxiter=args.maxiter,
                    include_baselines=not args.skip_baselines,
                    include_routed_analysis=not args.skip_routed_analysis,
                )
                summary_rows.extend(rows)
        except Exception as exc:  # keep screening one-by-one even when a source fails
            status = "skipped" if isinstance(exc, DatasetUnavailable) else "error"
            error = str(exc)
            n_txn = None
            n_customers = None
            (dataset_out / "error.txt").write_text(error + "\n", encoding="utf-8")
            print(f"[{status}] {spec.key}: {error}", flush=True)

        manifest_rows.append(
            {
                "dataset_key": spec.key,
                "display_name": spec.display_name,
                "source_url": spec.source_url,
                "local_archive": str(archive) if archive else "",
                "archive_exists": bool(archive and archive.exists()),
                "archive_size_bytes": int(archive.stat().st_size) if archive and archive.exists() else None,
                "status": status,
                "error": error,
                "n_transactions_screened": n_txn,
                "n_customers_screened": n_customers,
                "notes": spec.notes,
            }
        )

    manifest = pd.DataFrame(manifest_rows)
    manifest.to_csv(out_dir / "dataset_manifest.csv", index=False)
    (out_dir / "dataset_manifest.json").write_text(json.dumps(manifest_rows, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out_dir / "screening_summary.csv", index=False)
    quality_report = build_dataset_quality_report(summary)
    quality_report.to_csv(out_dir / "dataset_quality_report.csv", index=False)
    (out_dir / "dataset_quality_report.md").write_text(_quality_report_markdown(quality_report), encoding="utf-8")

    latest = OUTPUT_ROOT / "latest_manifest.csv"
    latest.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(latest, index=False)
    summary.to_csv(OUTPUT_ROOT / "latest_screening_summary.csv", index=False)
    quality_report.to_csv(OUTPUT_ROOT / "latest_dataset_quality_report.csv", index=False)

    print("\nDataset manifest:")
    print(manifest.to_string(index=False))
    if not summary.empty:
        print("\nScreening summary:")
        print(summary.to_string(index=False))
    if not quality_report.empty:
        print("\nDataset quality report:")
        print(quality_report.to_string(index=False))
    print(f"outputs={out_dir}")


if __name__ == "__main__":
    main()
