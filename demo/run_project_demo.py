from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parent
DEFAULT_OUT = PROJECT_ROOT / "outputs" / "demo_recording"

KEY_BENCHMARK_METHODS = [
    "customer_historical_average",
    "classic_bgnbd_gamma_gamma_global",
    "rfmc_layered_bgnbd_gamma_gamma",
    "rfmc_relative_segment_calibrated",
]

KEY_BENCHMARK_METRICS = [
    "MAE_revenue",
    "RMSE_revenue",
    "Spearman_revenue",
    "Lift@10%",
    "RevenueCapture@10%",
]

ROUTE_FOCUS = {"A", "E", "F"}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a recording-friendly demo package for the assumption-aware CLV project."
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output directory for the demo package.")
    parser.add_argument(
        "--recording",
        action="store_true",
        help="Fast and stable mode: run the CDNOW live smoke check and reuse existing heavy experiment outputs.",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Regenerate heavier benchmark outputs before building the demo page. This is slower and not recommended during recording.",
    )
    parser.add_argument("--pause", action="store_true", help="Pause after each major section for screen recording.")
    parser.add_argument(
        "--autoplay",
        action="store_true",
        help="Generate a self-playing browser demo page that auto-advances through each section.",
    )
    parser.add_argument("--skip-live-run", action="store_true", help="Do not run the CDNOW smoke check; reuse existing JSON if present.")
    parser.add_argument(
        "--live-visuals",
        action="store_true",
        help="Generate fresh CDNOW visualizations. This reruns the pipeline and may take a few minutes.",
    )
    parser.add_argument("--clean", action="store_true", help="Remove the output directory before building the package.")
    args = parser.parse_args()

    if not args.recording and not args.full:
        args.recording = True

    out = args.out.resolve() if args.out.is_absolute() else (PROJECT_ROOT / args.out).resolve()
    if args.clean and out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    announce("Project demo package", f"output={out}")
    pause_if_needed(args.pause)

    smoke_summary = run_live_smoke(out, skip=args.skip_live_run)
    pause_if_needed(args.pause)

    if args.live_visuals:
        generate_cdnow_visuals(out)
    else:
        write_visual_placeholder(out)
    pause_if_needed(args.pause)

    if args.full:
        regenerate_heavy_outputs(out)
        pause_if_needed(args.pause)

    copied_assets = copy_presentation_assets(out)
    benchmark = collect_benchmark(out)
    route_validation = collect_route_validation(out)
    pause_if_needed(args.pause)

    markdown = build_markdown(smoke_summary, benchmark, route_validation, copied_assets, out)
    html_text = build_html(smoke_summary, benchmark, route_validation, copied_assets, out, autoplay=args.autoplay)
    (out / "demo_summary.md").write_text(markdown, encoding="utf-8")
    (out / "demo_index.html").write_text(html_text, encoding="utf-8")

    announce("Demo package complete", str(out / "demo_index.html"))
    print("\nSuggested recording command:")
    print("  cd RFM2")
    if args.autoplay:
        print("  .venv/bin/python demo/run_project_demo.py --recording --autoplay")
    else:
        print("  .venv/bin/python demo/run_project_demo.py --recording --pause")
    print("\nOpen this file in the browser while recording:")
    print(f"  {out / 'demo_index.html'}")


def run_live_smoke(out: Path, *, skip: bool) -> dict[str, Any] | None:
    metrics_path = out / "01_smoke_metrics.json"
    console_path = out / "01_smoke_console.txt"

    if skip and metrics_path.exists():
        announce("[1/5] CDNOW live smoke check", "skipped; reused existing metrics JSON")
        return read_json(metrics_path)

    if skip:
        announce("[1/5] CDNOW live smoke check", "skipped; no existing metrics JSON found")
        return None

    announce("[1/5] CDNOW live smoke check", "running experiments/cdnow/smoke.py")
    cmd = [
        sys.executable,
        "experiments/cdnow/smoke.py",
        "--metrics-json",
        str(metrics_path),
    ]
    started_at = datetime.now().isoformat(timespec="seconds")
    result = subprocess.run(cmd, cwd=PROJECT_ROOT, text=True, capture_output=True)
    finished_at = datetime.now().isoformat(timespec="seconds")
    console_path.write_text(result.stdout + "\n" + result.stderr, encoding="utf-8")
    manifest = {
        "step": "CDNOW live smoke check",
        "started_at": started_at,
        "finished_at": finished_at,
        "cwd": str(PROJECT_ROOT),
        "command": " ".join(cmd),
        "returncode": result.returncode,
        "python_executable": sys.executable,
        "input_dataset": str(PROJECT_ROOT / "dataset" / "CDNOW_master.txt"),
        "input_dataset_sha256_12": sha256_short(PROJECT_ROOT / "dataset" / "CDNOW_master.txt"),
        "script": str(PROJECT_ROOT / "experiments" / "cdnow" / "smoke.py"),
        "script_sha256_12": sha256_short(PROJECT_ROOT / "experiments" / "cdnow" / "smoke.py"),
        "metrics_json": str(metrics_path),
        "console_log": str(console_path),
    }
    (out / "00_run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(result.stdout.strip())
    if result.returncode != 0:
        raise RuntimeError(f"CDNOW smoke check failed. See {console_path}")
    return read_json(metrics_path)


def generate_cdnow_visuals(out: Path) -> None:
    visual_dir = out / "02_cdnow_visuals"
    if visual_dir.exists():
        shutil.rmtree(visual_dir)
    visual_dir.mkdir(parents=True, exist_ok=True)
    announce("[2/5] CDNOW live visualizations", "running experiments/cdnow/visualization.py")
    cmd = [sys.executable, "experiments/cdnow/visualization.py", "--out", str(visual_dir)]
    result = subprocess.run(cmd, cwd=PROJECT_ROOT, text=True, capture_output=True)
    (out / "02_cdnow_visuals_console.txt").write_text(result.stdout + "\n" + result.stderr, encoding="utf-8")
    print(result.stdout.strip())
    if result.returncode != 0:
        raise RuntimeError(f"CDNOW visualization failed. See {out / '02_cdnow_visuals_console.txt'}")


def write_visual_placeholder(out: Path) -> None:
    visual_dir = out / "02_cdnow_visuals"
    visual_dir.mkdir(parents=True, exist_ok=True)
    (visual_dir / "README.md").write_text(
        "Fresh CDNOW visualizations were not generated in recording mode.\n"
        "Use --live-visuals if you want to regenerate 01_layer_distribution.png, "
        "03_cluster_pca.png, 04_forecast_vs_actual.png and 05_lift_curve.png.\n"
        "The demo page still uses the prepared presentation assets under assets/.\n",
        encoding="utf-8",
    )
    announce("[2/5] Visual assets", "using prepared presentation images; pass --live-visuals to regenerate plots")


def regenerate_heavy_outputs(out: Path) -> None:
    announce("[3/5] Full benchmark regeneration", "this may take a long time")
    bench_out = out / "03_main_benchmark_full"
    route_out = out / "04_route_validation_full"
    run_checked([
        sys.executable,
        "experiments/cdnow/segment_calibration_benchmark.py",
        "--out",
        str(bench_out),
    ], PROJECT_ROOT, out / "03_full_benchmark_console.txt")
    run_checked([
        sys.executable,
        "experiments/route_validation/real_data_route_validation.py",
        "--out",
        str(route_out),
        "--maxiter",
        "120",
        "--skip-uci-download",
    ], PROJECT_ROOT, out / "04_full_route_validation_console.txt")


def run_checked(cmd: list[str], cwd: Path, log_path: Path) -> None:
    result = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True)
    log_path.write_text(result.stdout + "\n" + result.stderr, encoding="utf-8")
    print(result.stdout.strip())
    if result.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}. See {log_path}")


def copy_presentation_assets(out: Path) -> list[Path]:
    announce("[3/5] Presentation assets", "copying ready-to-use figures")
    source = REPO_ROOT / "presentation_materials" / "assets"
    target = out / "assets"
    target.mkdir(parents=True, exist_ok=True)
    copied: list[Path] = []
    if not source.exists():
        return copied
    for path in sorted(source.glob("*.png")):
        dest = target / path.name
        shutil.copy2(path, dest)
        copied.append(dest)
    return copied


def collect_benchmark(out: Path) -> dict[str, Any]:
    announce("[4/5] Main benchmark", "collecting CDNOW segment-calibration evidence")
    target = out / "03_main_benchmark"
    target.mkdir(parents=True, exist_ok=True)
    source = first_output_source(
        [
            out / "03_main_benchmark_full",
            PROJECT_ROOT / "outputs" / "cdnow_segment_calibration_benchmark_upgrade",
            PROJECT_ROOT / "outputs" / "cdnow_segment_calibration_benchmark",
            latest_output_source("review_cdnow_segment_calibration_*", required_files=("method_comparison.csv",)),
            PROJECT_ROOT / "outputs" / "cdnow_method_benchmark",
            latest_output_source("review_cdnow_method_benchmark_*", required_files=("method_comparison.csv",)),
        ],
        required_files=("method_comparison.csv",),
    )
    if source is None:
        return {"source": None, "rows": [], "report": None}

    copy_if_exists(source / "method_comparison.csv", target / "method_comparison.csv")
    copy_if_exists(source / "benchmark_report.md", target / "benchmark_report.md")
    copy_if_exists(source / "verdict.json", target / "verdict.json")
    rows = read_csv_dicts(source / "method_comparison.csv")
    selected = [row for row in rows if row.get("run_name") in KEY_BENCHMARK_METHODS]
    return {
        "source": source,
        "rows": selected,
        "all_rows": rows,
        "report": source / "benchmark_report.md" if (source / "benchmark_report.md").exists() else None,
    }


def collect_route_validation(out: Path) -> dict[str, Any]:
    announce("[5/5] Route validation", "collecting Route A / E / F evidence")
    target = out / "04_route_validation"
    target.mkdir(parents=True, exist_ok=True)
    source = first_output_source(
        [
            out / "04_route_validation_full",
            PROJECT_ROOT / "outputs" / "route_validation_real_data",
            latest_output_source("review_route_validation_*", required_files=("route_validation_summary.csv", "all_route_metrics.csv")),
        ],
        required_files=("route_validation_summary.csv", "all_route_metrics.csv"),
    )
    if source is None:
        return {"source": None, "summary_rows": [], "metric_rows": [], "report": None}

    copy_if_exists(source / "route_validation_summary.csv", target / "route_validation_summary.csv")
    copy_if_exists(source / "all_route_metrics.csv", target / "all_route_metrics.csv")
    copy_if_exists(source / "route_validation_report.md", target / "route_validation_report.md")
    summary_rows = [row for row in read_csv_dicts(source / "route_validation_summary.csv") if row.get("route") in ROUTE_FOCUS]
    metric_rows = [row for row in read_csv_dicts(source / "all_route_metrics.csv") if row.get("route") in ROUTE_FOCUS]
    return {
        "source": source,
        "summary_rows": summary_rows,
        "metric_rows": metric_rows,
        "report": source / "route_validation_report.md" if (source / "route_validation_report.md").exists() else None,
    }


def build_markdown(
    smoke: dict[str, Any] | None,
    benchmark: dict[str, Any],
    route_validation: dict[str, Any],
    assets: list[Path],
    out: Path,
) -> str:
    lines: list[str] = []
    lines.append("# CLV Project Demo Summary")
    lines.append("")
    lines.append(f"Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")
    lines.append("## Demo story")
    lines.append("")
    lines.append(
        "This demo shows an assumption-aware routed CLV framework: raw transactions are cleaned, "
        "customer origin is made explicit, assumptions are diagnosed, customers are layered and segmented, "
        "then a suitable modelling route is selected before forecasting and evaluation."
    )
    lines.append("")
    lines.append("## 1. Live execution evidence")
    lines.append("")
    lines.append(execution_evidence_md(out))
    lines.append("")
    lines.append("## 2. Live CDNOW run")
    lines.append("")
    if smoke:
        lines.append(metric_block_md(smoke))
    else:
        lines.append("Live smoke metrics were not available.")
    lines.append("")
    lines.append("## 3. Main benchmark")
    lines.append("")
    lines.append(benchmark_table_md(benchmark.get("rows", [])))
    lines.append("")
    lines.append("## 4. Route validation focus")
    lines.append("")
    lines.append(route_summary_md(route_validation.get("summary_rows", [])))
    lines.append("")
    lines.append("## 5. Figures")
    lines.append("")
    for asset in assets:
        lines.append(f"- `{asset.relative_to(out)}`")
    lines.append("")
    lines.append("## Suggested closing line")
    lines.append("")
    lines.append(
        "> The framework improves robustness and interpretability by diagnosing repeat-purchase signal, "
        "customer-origin reliability, monetary tail risk and order granularity before modelling. "
        "The evidence supports a measured claim: RFMC conservative calibration improves over uncalibrated RFMC "
        "and simple baselines, while remaining competitive rather than universally superior to classic BG/NBD + Gamma-Gamma."
    )
    lines.append("")
    return "\n".join(lines)


def build_html(
    smoke: dict[str, Any] | None,
    benchmark: dict[str, Any],
    route_validation: dict[str, Any],
    assets: list[Path],
    out: Path,
    *,
    autoplay: bool = False,
) -> str:
    autoplay_js = "true" if autoplay else "false"
    demo_command = ".venv/bin/python demo/run_project_demo.py --recording --autoplay" if autoplay else ".venv/bin/python demo/run_project_demo.py --recording --pause"
    mode_note = "This page will auto-advance through the demo sections. Press Space to pause/resume, or use ← / → to move manually." if autoplay else "Recommended layout: terminal on the left, this page in the browser on the right. Use the terminal to prove the pipeline runs, and use this page to explain the result."
    asset_imgs = "\n".join(
        f'<figure><img src="{html.escape(str(path.relative_to(out)))}" alt="{html.escape(path.stem)}"><figcaption>{html.escape(path.name)}</figcaption></figure>'
        for path in assets
    )
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Assumption-aware CLV Project Demo</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 0; color: #172033; background: #f6f8fb; }}
    header {{ background: linear-gradient(135deg, #1f3b73, #3c7dd9); color: white; padding: 42px 56px; }}
    header h1 {{ margin: 0 0 12px; font-size: 34px; }}
    header p {{ margin: 0; font-size: 18px; max-width: 960px; line-height: 1.5; }}
    main {{ max-width: 1180px; margin: 0 auto; padding: 28px; }}
    section {{ background: white; border-radius: 18px; padding: 26px 30px; margin: 22px 0; box-shadow: 0 8px 30px rgba(20, 34, 66, .08); }}
    h2 {{ margin-top: 0; color: #1f3b73; }}
    h3 {{ color: #294b83; }}
    code, pre {{ background: #eef3fb; border-radius: 8px; }}
    code {{ padding: 2px 6px; }}
    pre {{ padding: 14px; overflow-x: auto; }}
    table {{ border-collapse: collapse; width: 100%; margin: 14px 0; font-size: 14px; }}
    th, td {{ border-bottom: 1px solid #dfe7f3; padding: 9px 10px; text-align: left; vertical-align: top; }}
    th {{ background: #eef3fb; color: #18345f; }}
    .pipeline {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }}
    .node {{ background: #eef3fb; border: 1px solid #c9d8ef; border-radius: 999px; padding: 8px 12px; font-weight: 600; }}
    .arrow {{ color: #58749e; font-weight: 700; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 16px; }}
    .card {{ border: 1px solid #dfe7f3; border-radius: 14px; padding: 16px; background: #fbfdff; }}
    .metric {{ font-size: 24px; font-weight: 700; color: #1f3b73; }}
    .terminal {{ background: #0f172a; color: #d8e2f0; border-radius: 14px; padding: 16px; overflow-x: auto; font-family: "SFMono-Regular", Consolas, monospace; font-size: 13px; line-height: 1.45; white-space: pre-wrap; }}
    .terminal .prompt {{ color: #84d4ff; font-weight: 700; }}
    .figures {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 18px; }}
    figure {{ margin: 0; border: 1px solid #dfe7f3; border-radius: 14px; overflow: hidden; background: #fff; }}
    figure img {{ width: 100%; display: block; }}
    figcaption {{ padding: 10px 12px; font-size: 13px; color: #53657f; }}
    .note {{ border-left: 4px solid #3c7dd9; padding: 10px 14px; background: #f1f6ff; }}
    .warn {{ border-left-color: #e0a126; background: #fff8e8; }}
    .demo-bar {{ position: fixed; left: 0; right: 0; bottom: 0; z-index: 20; background: rgba(18, 32, 58, .94); color: #fff; padding: 10px 18px; display: flex; align-items: center; gap: 14px; box-shadow: 0 -6px 24px rgba(0,0,0,.18); }}
    .demo-bar button {{ border: 0; border-radius: 999px; padding: 8px 12px; background: #eaf2ff; color: #17335f; font-weight: 700; cursor: pointer; }}
    .demo-progress {{ flex: 1; height: 8px; background: rgba(255,255,255,.22); border-radius: 999px; overflow: hidden; }}
    .demo-progress span {{ display: block; width: 0%; height: 100%; background: #72c2ff; transition: width .3s ease; }}
    .demo-status {{ min-width: 260px; font-size: 14px; }}
    .demo-autoplay section {{ min-height: 76vh; scroll-margin-top: 16px; }}
    .demo-autoplay main {{ padding-bottom: 82px; }}
  </style>
</head>
<body class="{'demo-autoplay' if autoplay else ''}">
<div class="demo-bar" aria-live="polite">
  <button type="button" id="demo-prev">← Prev</button>
  <button type="button" id="demo-toggle">Pause</button>
  <button type="button" id="demo-next">Next →</button>
  <div class="demo-progress"><span id="demo-progress"></span></div>
  <div class="demo-status" id="demo-status">Ready</div>
</div>
<header>
  <h1>Assumption-aware Customer Lifetime Value Prediction</h1>
  <p>A recording-friendly demo for the routed CLV framework: diagnostics, customer-origin policy, RFMC segmentation, route selection, forecasting and evaluation.</p>
</header>
<main>
  <section>
    <h2>0. Recording command</h2>
    <pre>cd RFM2
{html.escape(demo_command)}</pre>
    <p class="note">{html.escape(mode_note)}</p>
  </section>

  <section>
    <h2>1. Project story</h2>
    <p>This project does not treat <b>BG/NBD + Gamma-Gamma</b> as a universal default. It first diagnoses whether the data supports standard CLV assumptions, then selects or warns about the appropriate modelling route.</p>
    <div class="pipeline">
      {pipeline_nodes_html(["Raw Transactions", "Preprocessing", "Origin Policy", "Diagnostics", "Lifecycle Layering", "RFMC Segmentation", "Routed Modelling", "Forecasting", "Evaluation"])}
    </div>
  </section>

  <section>
    <h2>2. Live execution evidence</h2>
    <p>This section records the command that was actually executed by the demo script, together with the captured console output and reproducibility metadata.</p>
    {execution_evidence_html(out)}
  </section>

  <section>
    <h2>3. Live CDNOW run</h2>
    <p>This is the part that proves the project can run end-to-end from transaction data to predictions and metrics.</p>
    {metric_block_html(smoke)}
  </section>

  <section>
    <h2>4. Why assumption-aware routing matters</h2>
    <table>
      <tr><th>Diagnostic area</th><th>Risk being checked</th><th>Route / response</th></tr>
      <tr><td>Repeat-purchase signal</td><td>Too many one-time customers can make MAE misleading.</td><td>Route A or Route C</td></tr>
      <tr><td>Customer origin</td><td>First observed purchase may not be true customer origin.</td><td>Origin policy, strict-origin metrics, Route D</td></tr>
      <tr><td>Monetary tail</td><td>Heavy-tailed revenue can destabilise monetary prediction.</td><td>Route B</td></tr>
      <tr><td>Order granularity</td><td>Line items may be mistaken as purchase events.</td><td>Route E warning / aggregation</td></tr>
      <tr><td>Discrete incidence</td><td>Regular opportunity data may fit binary incidence better.</td><td>Route F: BG/BB</td></tr>
    </table>
  </section>

  <section>
    <h2>5. Visual and presentation assets</h2>
    <p>Use these figures while explaining the evidence. They are copied from <code>presentation_materials/assets/</code>.</p>
    <div class="figures">{asset_imgs or '<p>No presentation assets found.</p>'}</div>
  </section>

  <section>
    <h2>6. Main CDNOW benchmark</h2>
    <p>The key message is measured: RFMC conservative relative calibration improves over uncalibrated RFMC and simple baselines, while classic BG/NBD + Gamma-Gamma remains strong on several ranking/top-k metrics.</p>
    {benchmark_table_html(benchmark.get('rows', []))}
  </section>

  <section>
    <h2>7. Route validation focus</h2>
    <p>For the recorded demo, focus on Route A, Route E and Route F. These give the clearest evidence for the routed framework.</p>
    {route_summary_html(route_validation.get('summary_rows', []))}
  </section>

  <section>
    <h2>8. Self-contained narrative summary</h2>
    <ol>
      <li><b>Project:</b> This project predicts CLV for non-contractual transaction data, where churn is not directly observed.</li>
      <li><b>Problem:</b> Standard CLV models are useful, but their assumptions are not always satisfied in real transaction datasets.</li>
      <li><b>Contribution:</b> The framework checks repeat signal, origin reliability, monetary tail risk and order granularity before modelling.</li>
      <li><b>Evidence:</b> CDNOW shows RFMC conservative calibration improves over uncalibrated RFMC and simple baselines; route validation shows order aggregation and BG/BB route selection matter.</li>
      <li><b>Conclusion:</b> The result is competitive and more interpretable, not a claim of universal dominance over classic BG/NBD + Gamma-Gamma.</li>
    </ol>
    <p class="note warn"><b>Avoid saying:</b> “my model universally beats BG/NBD + Gamma-Gamma.” Say: “the framework is assumption-aware, robust, interpretable and competitive.”</p>
  </section>

  <section>
    <h2>9. Generated files</h2>
    <ul>
      <li><code>00_run_manifest.json</code></li>
      <li><code>01_smoke_metrics.json</code> and <code>01_smoke_console.txt</code></li>
      <li><code>02_cdnow_visuals/</code></li>
      <li><code>03_main_benchmark/</code></li>
      <li><code>04_route_validation/</code></li>
      <li><code>demo_summary.md</code></li>
    </ul>
  </section>
</main>
<script>
  const AUTOPLAY = {autoplay_js};
  const INTERVAL_MS = 12000;
  const sections = Array.from(document.querySelectorAll('main > section'));
  const statusEl = document.getElementById('demo-status');
  const progressEl = document.getElementById('demo-progress');
  const toggleBtn = document.getElementById('demo-toggle');
  const prevBtn = document.getElementById('demo-prev');
  const nextBtn = document.getElementById('demo-next');
  let currentIndex = 0;
  let paused = !AUTOPLAY;
  let timer = null;

  function sectionTitle(index) {{
    const h2 = sections[index]?.querySelector('h2');
    return h2 ? h2.textContent.trim() : `Section ${{index + 1}}`;
  }}

  function updateStatus() {{
    const total = sections.length;
    const progress = total <= 1 ? 100 : (currentIndex / (total - 1)) * 100;
    progressEl.style.width = `${{progress}}%`;
    statusEl.textContent = `${{paused ? 'Paused' : 'Autoplay'}} · ${{currentIndex + 1}}/${{total}} · ${{sectionTitle(currentIndex)}}`;
    toggleBtn.textContent = paused ? 'Play' : 'Pause';
  }}

  function goTo(index, smooth = true) {{
    currentIndex = Math.max(0, Math.min(index, sections.length - 1));
    sections[currentIndex].scrollIntoView({{ behavior: smooth ? 'smooth' : 'auto', block: 'start' }});
    updateStatus();
    if (currentIndex === sections.length - 1 && timer) {{
      window.clearInterval(timer);
      timer = null;
      paused = true;
      updateStatus();
    }}
  }}

  function next() {{ goTo(currentIndex + 1); }}
  function prev() {{ goTo(currentIndex - 1); }}

  function startTimer() {{
    if (!timer) {{
      timer = window.setInterval(() => {{
        if (!paused) next();
      }}, INTERVAL_MS);
    }}
  }}

  function togglePlay() {{
    paused = !paused;
    if (!paused && currentIndex === sections.length - 1) currentIndex = 0;
    updateStatus();
    startTimer();
  }}

  toggleBtn.addEventListener('click', togglePlay);
  prevBtn.addEventListener('click', () => {{ paused = true; prev(); }});
  nextBtn.addEventListener('click', () => {{ paused = true; next(); }});
  document.addEventListener('keydown', (event) => {{
    if (event.key === ' ') {{ event.preventDefault(); togglePlay(); }}
    if (event.key === 'ArrowRight') {{ paused = true; next(); }}
    if (event.key === 'ArrowLeft') {{ paused = true; prev(); }}
  }});

  window.addEventListener('load', () => {{
    goTo(0, false);
    if (AUTOPLAY) {{
      paused = false;
      updateStatus();
      startTimer();
    }} else {{
      updateStatus();
    }}
  }});
</script>
</body>
</html>
"""


def pipeline_nodes_html(nodes: list[str]) -> str:
    parts: list[str] = []
    for idx, node in enumerate(nodes):
        if idx:
            parts.append('<span class="arrow">→</span>')
        parts.append(f'<span class="node">{html.escape(node)}</span>')
    return "\n".join(parts)


def execution_evidence_html(out: Path) -> str:
    manifest_path = out / "00_run_manifest.json"
    console_path = out / "01_smoke_console.txt"
    if not manifest_path.exists() and not console_path.exists():
        return '<p class="note warn">No live execution log found. Run without --skip-live-run to capture fresh command output.</p>'
    manifest = read_json(manifest_path) if manifest_path.exists() else {}
    command = manifest.get("command", f"{sys.executable} experiments/cdnow/smoke.py --metrics-json {out / '01_smoke_metrics.json'}")
    console = console_path.read_text(encoding="utf-8") if console_path.exists() else ""
    console = console.strip() or "No console output captured."
    rows = [
        ["Started", manifest.get("started_at", "")],
        ["Finished", manifest.get("finished_at", "")],
        ["Return code", return_code_label(manifest.get("returncode", ""))],
        ["Input dataset", shorten_path(manifest.get("input_dataset", ""))],
        ["Dataset SHA-256", manifest.get("input_dataset_sha256_12", "")],
        ["Script", shorten_path(manifest.get("script", ""))],
        ["Script SHA-256", manifest.get("script_sha256_12", "")],
    ]
    return (
        '<div class="terminal"><span class="prompt">$</span> '
        + html.escape(command)
        + "\n\n"
        + html.escape(console)
        + "</div>"
        + table_html(["Evidence item", "Value"], rows)
    )


def execution_evidence_md(out: Path) -> str:
    manifest_path = out / "00_run_manifest.json"
    console_path = out / "01_smoke_console.txt"
    if not manifest_path.exists() and not console_path.exists():
        return "No live execution log found. Run without `--skip-live-run` to capture fresh command output."
    manifest = read_json(manifest_path) if manifest_path.exists() else {}
    command = manifest.get("command", f"{sys.executable} experiments/cdnow/smoke.py --metrics-json {out / '01_smoke_metrics.json'}")
    console = console_path.read_text(encoding="utf-8").strip() if console_path.exists() else ""
    rows = [
        ["Command", command],
        ["Started", manifest.get("started_at", "")],
        ["Finished", manifest.get("finished_at", "")],
        ["Return code", return_code_label(manifest.get("returncode", ""))],
        ["Input dataset", shorten_path(manifest.get("input_dataset", ""))],
        ["Dataset SHA-256", manifest.get("input_dataset_sha256_12", "")],
        ["Script", shorten_path(manifest.get("script", ""))],
        ["Script SHA-256", manifest.get("script_sha256_12", "")],
    ]
    return table_md(["Evidence item", "Value"], rows) + "\n\n```text\n" + console + "\n```"


def metric_block_html(smoke: dict[str, Any] | None) -> str:
    if not smoke:
        return '<p class="note warn">Live smoke metrics are not available. Run without --skip-live-run to generate them.</p>'
    metrics = smoke.get("metrics", {}) or {}
    cards = [
        ("Raw transactions", smoke.get("raw_transactions")),
        ("Calibration customers", smoke.get("calibration_customers")),
        ("Holdout transactions", smoke.get("holdout_transactions")),
        ("MAE revenue", metrics.get("MAE_revenue")),
        ("RMSE revenue", metrics.get("RMSE_revenue")),
        ("Lift@10%", metrics.get("Lift@10%")),
    ]
    return '<div class="grid">' + "\n".join(
        f'<div class="card"><div>{html.escape(label)}</div><div class="metric">{html.escape(fmt_value(value))}</div></div>'
        for label, value in cards
    ) + "</div>"


def metric_block_md(smoke: dict[str, Any]) -> str:
    metrics = smoke.get("metrics", {}) or {}
    rows = [
        ("Raw transactions", smoke.get("raw_transactions")),
        ("Calibration customers", smoke.get("calibration_customers")),
        ("Holdout transactions", smoke.get("holdout_transactions")),
        ("MAE revenue", metrics.get("MAE_revenue")),
        ("RMSE revenue", metrics.get("RMSE_revenue")),
        ("Lift@10%", metrics.get("Lift@10%")),
    ]
    return table_md(["Metric", "Value"], [[label, fmt_value(value)] for label, value in rows])


def benchmark_table_html(rows: list[dict[str, str]]) -> str:
    if not rows:
        return '<p class="note warn">Benchmark table was not found. Run the segment calibration benchmark or keep existing outputs under RFM2/outputs/.</p>'
    headers = ["method_label", *KEY_BENCHMARK_METRICS]
    return table_html(headers, [[row.get(col, "") for col in headers] for row in rows])


def benchmark_table_md(rows: list[dict[str, str]]) -> str:
    if not rows:
        return "Benchmark table was not found."
    headers = ["method_label", *KEY_BENCHMARK_METRICS]
    return table_md(headers, [[row.get(col, "") for col in headers] for row in rows])


def route_summary_html(rows: list[dict[str, str]]) -> str:
    if not rows:
        return '<p class="note warn">Route validation outputs were not found.</p>'
    headers = ["route", "scenario_name", "route_flags", "best_focus_run", "validation_question"]
    return table_html(headers, [[row.get(col, "") for col in headers] for row in rows])


def route_summary_md(rows: list[dict[str, str]]) -> str:
    if not rows:
        return "Route validation outputs were not found."
    headers = ["route", "scenario_name", "route_flags", "best_focus_run", "validation_question"]
    return table_md(headers, [[row.get(col, "") for col in headers] for row in rows])


def table_html(headers: list[str], rows: list[list[Any]]) -> str:
    header_html = "".join(f"<th>{html.escape(pretty_header(h))}</th>" for h in headers)
    body_rows = []
    for row in rows:
        body_rows.append("<tr>" + "".join(f"<td>{html.escape(fmt_value(cell))}</td>" for cell in row) + "</tr>")
    return f"<table><thead><tr>{header_html}</tr></thead><tbody>{''.join(body_rows)}</tbody></table>"


def table_md(headers: list[str], rows: list[list[Any]]) -> str:
    out = []
    out.append("| " + " | ".join(pretty_header(h) for h in headers) + " |")
    out.append("| " + " | ".join("---" for _ in headers) + " |")
    for row in rows:
        out.append("| " + " | ".join(fmt_value(cell).replace("|", "\\|") for cell in row) + " |")
    return "\n".join(out)


def pretty_header(value: str) -> str:
    return value.replace("_", " ")


def fmt_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (int, float)):
        return fmt_number(float(value))
    text = str(value)
    if text == "" or text.lower() == "nan":
        return ""
    try:
        return fmt_number(float(text))
    except ValueError:
        return text


def fmt_number(value: float) -> str:
    if abs(value) >= 1000:
        return f"{value:,.0f}" if value.is_integer() else f"{value:,.2f}"
    if abs(value) >= 100:
        return f"{value:.2f}"
    return f"{value:.4f}"


def return_code_label(value: Any) -> str:
    if value == "" or value is None:
        return ""
    try:
        code = int(value)
    except (TypeError, ValueError):
        return str(value)
    return "0 (success)" if code == 0 else f"{code} (failed)"


def sha256_short(path: Path, length: int = 12) -> str:
    if not path.exists():
        return ""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()[:length]


def shorten_path(value: Any) -> str:
    text = str(value or "")
    if not text:
        return ""
    try:
        path = Path(text)
        if path.is_absolute():
            return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return text
    return text


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv_dicts(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def first_output_source(paths: list[Path | None], *, required_files: tuple[str, ...]) -> Path | None:
    for path in paths:
        if path is not None and output_has_files(path, required_files):
            return path
    return None


def latest_output_source(pattern: str, *, required_files: tuple[str, ...]) -> Path | None:
    outputs_dir = PROJECT_ROOT / "outputs"
    if not outputs_dir.exists():
        return None
    candidates = [path for path in outputs_dir.glob(pattern) if output_has_files(path, required_files)]
    if not candidates:
        return None
    return max(candidates, key=lambda path: (path.stat().st_mtime, path.name))


def output_has_files(path: Path, required_files: tuple[str, ...]) -> bool:
    return path.is_dir() and all((path / name).exists() for name in required_files)


def copy_if_exists(source: Path, target: Path) -> None:
    if source.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def announce(title: str, detail: str = "") -> None:
    print(f"\n=== {title} ===")
    if detail:
        print(detail)


def pause_if_needed(enabled: bool) -> None:
    if enabled:
        input("\nPress Enter to continue...")


if __name__ == "__main__":
    main()
