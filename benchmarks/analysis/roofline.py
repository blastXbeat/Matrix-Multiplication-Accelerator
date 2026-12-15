#!/usr/bin/env python3
"""Compute GEMM arithmetic intensity, roofline ceilings, and bottleneck classifications."""

import argparse
import csv
import datetime
import html
import math
from pathlib import Path
from typing import Any


def find_repo_root(start_file: Path) -> Path:
    resolved = start_file.resolve()
    current = resolved.parent
    for candidate in [current, *current.parents]:
        if (candidate / "benchmarks").is_dir() and (candidate / "verification").is_dir():
            return candidate
        if (candidate / "bin").is_dir() and (candidate / "verification").is_dir():
            return candidate
    return resolved.parents[2] if len(resolved.parents) >= 3 else resolved.parent


REPO_ROOT = find_repo_root(Path(__file__))
DEFAULT_PROCESSED_DIR = REPO_ROOT / "benchmarks" / "results" / "processed"
DEFAULT_MD_DIR = REPO_ROOT / "benchmarks" / "results" / "md"


def _to_float(val: Any) -> float | None:
    if val is None:
        return None
    s = str(val).strip()
    if not s:
        return None
    try:
        x = float(s)
        return x if math.isfinite(x) else None
    except ValueError:
        return None


def _to_int(val: Any, default: int = 0) -> int:
    if val is None:
        return default
    s = str(val).strip()
    if not s:
        return default
    try:
        return int(float(s))
    except ValueError:
        return default


def _fmt_float(val: float | None, decimals: int = 2, suffix: str = "") -> str:
    if val is None:
        return "-"
    return f"{val:.{decimals}f}{suffix}"


def resolve_input_csvs(args: argparse.Namespace) -> list[Path]:
    if args.input:
        paths: list[Path] = []
        for raw_p in args.input.split(","):
            p_str = raw_p.strip()
            if not p_str:
                continue
            p = Path(p_str)
            resolved = p if p.is_absolute() else (REPO_ROOT / p)
            if not resolved.exists():
                raise FileNotFoundError(f"Processed CSV not found: {resolved}")
            paths.append(resolved)
        return paths

    proc_dir = Path(args.processed_dir) if args.processed_dir else DEFAULT_PROCESSED_DIR
    if not proc_dir.is_absolute():
        proc_dir = REPO_ROOT / proc_dir

    candidates = sorted(proc_dir.glob("summary_*.csv"), key=lambda p: p.stat().st_mtime)
    if not candidates:
        raise FileNotFoundError(
            f"No summary_*.csv files found in {proc_dir}. Run analyse_raw.py first or pass --input."
        )

    if args.all:
        return candidates
    return [candidates[-1]]


def load_summary_rows(csv_paths: list[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for csv_path in csv_paths:
        with csv_path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for raw in reader:
                M = _to_int(raw.get("M"))
                N = _to_int(raw.get("N"))
                K = _to_int(raw.get("K"))
                flops = _to_int(raw.get("flops"))
                if flops <= 0 and M > 0 and N > 0 and K > 0:
                    flops = 2 * M * N * K

                gemm_med = _to_float(raw.get("gemm_time_median_sec"))
                gflops_med = _to_float(raw.get("gflops_median"))
                if gflops_med is None and gemm_med is not None and gemm_med > 0 and flops > 0:
                    gflops_med = (flops / gemm_med) / 1e9

                rows.append(
                    {
                        "source_file": csv_path.name,
                        "pass": (raw.get("pass") or "unknown").strip(),
                        "backend": (raw.get("backend") or "cpu").strip(),
                        "impl": (raw.get("impl") or "unknown").strip(),
                        "case_name": (raw.get("case_name") or "unknown").strip(),
                        "shape_type": (raw.get("shape_type") or "").strip(),
                        "M": M,
                        "N": N,
                        "K": K,
                        "flops": flops,
                        "gemm_time_median_sec": gemm_med,
                        "gflops_median": gflops_med,
                    }
                )
    return rows


def compute_bytes_moved(M: int, N: int, K: int, bytes_per_elem: int, traffic_mode: str) -> int:
    elems_a = M * K
    elems_b = K * N
    elems_c = M * N
    if traffic_mode == "read-ab-write-c":
        elems = elems_a + elems_b + elems_c
    elif traffic_mode == "read-abc-write-c":
        elems = elems_a + elems_b + 2 * elems_c
    else:
        elems = elems_a + elems_b + elems_c
    return max(0, elems) * bytes_per_elem


def compute_roofline(
    rows: list[dict[str, Any]],
    cpu_peak_gflops: float,
    cpu_bw_gbs: float,
    gpu_peak_gflops: float,
    gpu_bw_gbs: float,
    bytes_per_elem: int,
    traffic_mode: str,
) -> list[dict[str, Any]]:
    enriched: list[dict[str, Any]] = []

    for r in rows:
        backend = r["backend"]
        M, N, K, flops = r["M"], r["N"], r["K"], r["flops"]
        gf_med = r["gflops_median"]

        if backend == "gpu":
            peak_gf = gpu_peak_gflops
            bw_gbs = gpu_bw_gbs
        else:
            peak_gf = cpu_peak_gflops
            bw_gbs = cpu_bw_gbs

        ridge_ai = (peak_gf / bw_gbs) if (peak_gf > 0 and bw_gbs > 0) else None
        bytes_moved = compute_bytes_moved(M, N, K, bytes_per_elem, traffic_mode)
        ai = (flops / bytes_moved) if (flops > 0 and bytes_moved > 0) else None

        attainable_gf = None
        if ai is not None and peak_gf > 0 and bw_gbs > 0:
            attainable_gf = min(peak_gf, bw_gbs * ai)

        roofline_eff_pct = (
            (gf_med / attainable_gf) * 100.0
            if (gf_med is not None and attainable_gf is not None and attainable_gf > 0)
            else None
        )
        peak_util_pct = (
            (gf_med / peak_gf) * 100.0
            if (gf_med is not None and peak_gf > 0)
            else None
        )

        if ai is not None and ridge_ai is not None:
            regime = "compute-bound" if ai >= ridge_ai else "memory-bound"
        else:
            regime = "unknown"

        item = dict(r)
        item["bytes_moved"] = bytes_moved
        item["arithmetic_intensity"] = ai
        item["ridge_ai"] = ridge_ai
        item["peak_gflops_ceiling"] = peak_gf
        item["bw_gbs_ceiling"] = bw_gbs
        item["attainable_gflops"] = attainable_gf
        item["roofline_efficiency_pct"] = roofline_eff_pct
        item["peak_utilization_pct"] = peak_util_pct
        item["regime"] = regime
        enriched.append(item)

    return enriched


def filter_rows(
    rows: list[dict[str, Any]],
    pass_filter: str,
    backend_filter: str,
    impl_filter: set[str] | None,
    regime_filter: str,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for r in rows:
        if pass_filter != "all" and r["pass"] != pass_filter:
            continue
        if backend_filter != "all" and r["backend"] != backend_filter:
            continue
        if impl_filter is not None and r["impl"] not in impl_filter:
            continue
        if regime_filter != "all" and r["regime"] != regime_filter:
            continue
        out.append(r)
    return out


def sort_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        rows,
        key=lambda r: (
            r["pass"],
            r["backend"],
            r["M"] * r["N"] * r["K"],
            r["case_name"],
            r["impl"],
        ),
    )


def render_box_table(
    title: str,
    headers: list[str],
    rows: list[list[str]],
    right_align_cols: set[int] | None = None,
) -> str:
    align_right = right_align_cols or set()
    widths = [len(h) for h in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            if idx < len(widths):
                widths[idx] = max(widths[idx], len(cell))

    def fmt_row(cells: list[str]) -> str:
        parts = []
        for idx, w in enumerate(widths):
            val = cells[idx] if idx < len(cells) else ""
            parts.append(f" {val:>{w}} " if idx in align_right else f" {val:<{w}} ")
        return "│" + "│".join(parts) + "│"

    top = "┌" + "┬".join("─" * (w + 2) for w in widths) + "┐"
    sep = "├" + "┼".join("─" * (w + 2) for w in widths) + "┤"
    bot = "└" + "┴".join("─" * (w + 2) for w in widths) + "┘"

    lines = [f"\n{title}", top, fmt_row(headers), sep]
    for r in rows:
        lines.append(fmt_row(r))
    lines.append(bot)
    return "\n".join(lines)


def render_markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    pipe_header = "| " + " | ".join(headers) + " |"
    pipe_sep = "| " + " | ".join("---" for _ in headers) + " |"
    pipe_rows = ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join([pipe_header, pipe_sep, *pipe_rows])


def build_sections(rows: list[dict[str, Any]]) -> list[tuple[str, list[str], list[list[str]], set[int]]]:
    headers = [
        "Pass",
        "Backend",
        "Impl",
        "Case",
        "AI(F/B)",
        "RidgeAI",
        "MedGFLOPS",
        "RoofCap",
        "RoofEff",
        "Regime",
    ]
    body = [
        [
            r["pass"],
            r["backend"],
            r["impl"],
            r["case_name"],
            _fmt_float(r["arithmetic_intensity"], 2),
            _fmt_float(r["ridge_ai"], 2),
            _fmt_float(r["gflops_median"], 2),
            _fmt_float(r["attainable_gflops"], 2),
            _fmt_float(r["roofline_efficiency_pct"], 1, "%"),
            r["regime"],
        ]
        for r in rows
    ]
    return [
        (
            "GEMM Roofline Analysis (Arithmetic Intensity, Ceiling & Bottleneck)",
            headers,
            body,
            {4, 5, 6, 7, 8},
        )
    ]


def write_csv(rows: list[dict[str, Any]], out_path: Path) -> None:
    fieldnames = [
        "pass",
        "backend",
        "impl",
        "case_name",
        "shape_type",
        "M",
        "N",
        "K",
        "flops",
        "bytes_moved",
        "arithmetic_intensity",
        "ridge_ai",
        "peak_gflops_ceiling",
        "bw_gbs_ceiling",
        "gemm_time_median_sec",
        "gflops_median",
        "attainable_gflops",
        "roofline_efficiency_pct",
        "peak_utilization_pct",
        "regime",
    ]

    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            out_row: dict[str, Any] = {}
            for k in fieldnames:
                val = r.get(k)
                if isinstance(val, float):
                    out_row[k] = f"{val:.6f}"
                elif val is None:
                    out_row[k] = ""
                else:
                    out_row[k] = val
            writer.writerow(out_row)


def write_markdown(sections: list[tuple[str, list[str], list[list[str]], set[int]]], out_path: Path) -> None:
    blocks = ["# GEMM Roofline Report", ""]
    for title, headers, body, _ in sections:
        blocks.append(f"## {title}")
        blocks.append("")
        blocks.append(render_markdown_table(headers, body))
        blocks.append("")
    out_path.write_text("\n".join(blocks), encoding="utf-8")


def write_html(sections: list[tuple[str, list[str], list[list[str]], set[int]]], out_path: Path) -> None:
    parts = [
        "<!DOCTYPE html>",
        "<html lang='en'>",
        "<head>",
        "<meta charset='utf-8'>",
        "<title>GEMM Roofline Report</title>",
        "<style>",
        "body { font-family: system-ui, -apple-system, sans-serif; margin: 24px; color: #1f2937; }",
        "h1 { font-size: 1.5rem; margin-bottom: 0.5rem; }",
        "h2 { font-size: 1.15rem; margin-top: 1.75rem; margin-bottom: 0.5rem; }",
        "table { border-collapse: collapse; width: 100%; margin-bottom: 1.5rem; font-size: 0.9rem; }",
        "th, td { border: 1px solid #d1d5db; padding: 6px 10px; }",
        "th { background: #f3f4f6; text-align: left; font-weight: 600; }",
        "tr:nth-child(even) { background: #f9fafb; }",
        ".num { text-align: right; font-variant-numeric: tabular-nums; }",
        "</style>",
        "</head>",
        "<body>",
        "<h1>GEMM Roofline Report</h1>",
    ]
    for title, headers, body, right_cols in sections:
        parts.append(f"<h2>{html.escape(title)}</h2>")
        parts.append("<table><thead><tr>")
        for idx, h in enumerate(headers):
            cls = " class='num'" if idx in right_cols else ""
            parts.append(f"<th{cls}>{html.escape(h)}</th>")
        parts.append("</tr></thead><tbody>")
        for row in body:
            parts.append("<tr>")
            for idx, cell in enumerate(row):
                cls = " class='num'" if idx in right_cols else ""
                parts.append(f"<td{cls}>{html.escape(cell)}</td>")
            parts.append("</tr>")
        parts.append("</tbody></table>")
    parts.extend(["</body>", "</html>"])
    out_path.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute GEMM roofline metrics and export visual reports")
    parser.add_argument(
        "--input",
        type=str,
        default="",
        help="Comma-separated summary CSV path(s) (default: latest summary_*.csv in benchmarks/results/processed)",
    )
    parser.add_argument(
        "--processed-dir",
        type=str,
        default="",
        help="Directory containing summary_*.csv files (default: benchmarks/results/processed)",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="",
        help="Output directory for CSV/HTML files (default: benchmarks/results/processed)",
    )
    parser.add_argument(
        "--md-dir",
        type=str,
        default="",
        help="Output directory for Markdown reports (default: benchmarks/results/md)",
    )
    parser.add_argument(
        "--pass",
        dest="pass_filter",
        type=str,
        default="all",
        help="Filter by pass: sanity, scaling, shapes, or all (default: all)",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="all",
        help="Filter by backend: cpu, gpu, or all (default: all)",
    )
    parser.add_argument(
        "--impls",
        type=str,
        default="",
        help="Comma-separated implementation names to include",
    )
    parser.add_argument(
        "--regime",
        type=str,
        default="all",
        choices=["all", "memory-bound", "compute-bound", "unknown"],
        help="Filter by roofline regime (default: all)",
    )
    parser.add_argument(
        "--cpu-peak-gflops",
        type=float,
        default=512.0,
        help="Assumed peak CPU compute in GFLOPS (default: 512.0)",
    )
    parser.add_argument(
        "--cpu-bw-gbs",
        type=float,
        default=64.0,
        help="Assumed peak CPU memory bandwidth in GB/s (default: 64.0)",
    )
    parser.add_argument(
        "--gpu-peak-gflops",
        type=float,
        default=20000.0,
        help="Assumed peak GPU compute in GFLOPS (default: 20000.0)",
    )
    parser.add_argument(
        "--gpu-bw-gbs",
        type=float,
        default=288.0,
        help="Assumed peak GPU memory bandwidth in GB/s (default: 288.0)",
    )
    parser.add_argument(
        "--bytes-per-elem",
        type=int,
        default=4,
        help="Bytes per matrix element (default: 4 for FP32)",
    )
    parser.add_argument(
        "--traffic-mode",
        type=str,
        default="read-ab-write-c",
        choices=["read-ab-write-c", "read-abc-write-c"],
        help="Memory traffic accounting mode (default: read-ab-write-c)",
    )
    parser.add_argument(
        "--formats",
        type=str,
        default="csv,md",
        help="Comma-separated output formats to write: csv, md, html (default: csv,md)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Load and combine all summary_*.csv files in processed-dir",
    )
    args = parser.parse_args()

    csv_paths = resolve_input_csvs(args)
    raw_rows = load_summary_rows(csv_paths)

    modeled = compute_roofline(
        rows=raw_rows,
        cpu_peak_gflops=args.cpu_peak_gflops,
        cpu_bw_gbs=args.cpu_bw_gbs,
        gpu_peak_gflops=args.gpu_peak_gflops,
        gpu_bw_gbs=args.gpu_bw_gbs,
        bytes_per_elem=args.bytes_per_elem,
        traffic_mode=args.traffic_mode,
    )

    impl_filter = {x.strip() for x in args.impls.split(",") if x.strip()} if args.impls else None
    filtered = sort_rows(
        filter_rows(
            modeled,
            pass_filter=args.pass_filter.strip(),
            backend_filter=args.backend.strip(),
            impl_filter=impl_filter,
            regime_filter=args.regime,
        )
    )

    print("Loaded summary CSV(s):")
    for p in csv_paths:
        print(f"  - {p}")

    if not filtered:
        print("No matching rows found after applying filters.")
        return

    sections = build_sections(filtered)
    for title, headers, body, right_cols in sections:
        print(render_box_table(title, headers, body, right_cols))

    out_dir = Path(args.out_dir) if args.out_dir else DEFAULT_PROCESSED_DIR
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    md_dir = Path(args.md_dir) if args.md_dir else DEFAULT_MD_DIR
    if not md_dir.is_absolute():
        md_dir = REPO_ROOT / md_dir

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    formats = {f.strip().lower() for f in args.formats.split(",") if f.strip()}

    print("\nSaved outputs:")
    if "csv" in formats:
        csv_out = out_dir / f"roofline_{stamp}.csv"
        write_csv(filtered, csv_out)
        print(f"  - CSV:  {csv_out}")
    if "md" in formats:
        md_dir.mkdir(parents=True, exist_ok=True)
        md_out = md_dir / f"roofline_{stamp}.md"
        write_markdown(sections, md_out)
        print(f"  - MD:   {md_out}")
    if "html" in formats:
        html_out = out_dir / f"roofline_{stamp}.html"
        write_html(sections, html_out)
        print(f"  - HTML: {html_out}")


if __name__ == "__main__":
    main()