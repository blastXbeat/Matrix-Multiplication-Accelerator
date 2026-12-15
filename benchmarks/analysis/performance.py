#!/usr/bin/env python3
"""Analyze processed GEMM benchmark summaries with visual tables and CSV/MD/HTML exports."""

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


def _fmt_float(val: float | None, decimals: int = 4) -> str:
    return f"{val:.{decimals}f}" if val is not None else "-"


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
                total_med = _to_float(raw.get("total_run_median_sec"))
                overhead_med = _to_float(raw.get("overhead_median_sec"))
                if overhead_med is None and gemm_med is not None and total_med is not None:
                    overhead_med = max(0.0, total_med - gemm_med)

                overhead_pct = None
                if overhead_med is not None and total_med is not None and total_med > 0:
                    overhead_pct = (overhead_med / total_med) * 100.0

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
                        "runs_total": _to_int(raw.get("runs_total")),
                        "runs_passed": _to_int(raw.get("runs_passed")),
                        "runs_failed": _to_int(raw.get("runs_failed")),
                        "gemm_time_min_sec": _to_float(raw.get("gemm_time_min_sec")),
                        "gemm_time_median_sec": gemm_med,
                        "gemm_time_mean_sec": _to_float(raw.get("gemm_time_mean_sec")),
                        "gemm_time_std_sec": _to_float(raw.get("gemm_time_std_sec")),
                        "total_run_median_sec": total_med,
                        "overhead_median_sec": overhead_med,
                        "overhead_pct": overhead_pct,
                        "gflops_max": _to_float(raw.get("gflops_max")),
                        "gflops_median": _to_float(raw.get("gflops_median")),
                        "gflops_mean": _to_float(raw.get("gflops_mean")),
                        "speedup_vs_naive": _to_float(raw.get("speedup_vs_naive")),
                    }
                )
    return rows


def filter_rows(
    rows: list[dict[str, Any]],
    pass_filter: str,
    backend_filter: str,
    impl_filter: set[str] | None,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for r in rows:
        if pass_filter != "all" and r["pass"] != pass_filter:
            continue
        if backend_filter != "all" and r["backend"] != backend_filter:
            continue
        if impl_filter is not None and r["impl"] not in impl_filter:
            continue
        out.append(r)
    return out


def enrich_performance_metrics(rows: list[dict[str, Any]], ref_square: str) -> list[dict[str, Any]]:
    ref_gflops: dict[tuple[str, str], float] = {}
    for r in rows:
        if r["case_name"] == ref_square and r["gflops_median"] is not None:
            ref_gflops[(r["backend"], r["impl"])] = r["gflops_median"]

    cohort_best: dict[tuple[str, str, str], float] = {}
    for r in rows:
        gf = r["gflops_median"]
        if gf is None:
            continue
        ckey = (r["pass"], r["backend"], r["case_name"])
        if ckey not in cohort_best or gf > cohort_best[ckey]:
            cohort_best[ckey] = gf

    enriched: list[dict[str, Any]] = []
    for r in rows:
        gf = r["gflops_median"]
        ref_val = ref_gflops.get((r["backend"], r["impl"]))
        retention_pct = (
            (gf / ref_val) * 100.0
            if (gf is not None and ref_val is not None and ref_val > 0)
            else None
        )

        best_val = cohort_best.get((r["pass"], r["backend"], r["case_name"]))
        pct_of_cohort_best = (
            (gf / best_val) * 100.0
            if (gf is not None and best_val is not None and best_val > 0)
            else None
        )

        bytes_moved = 4 * (r["M"] * r["K"] + r["K"] * r["N"] + r["M"] * r["N"])
        arith_intensity = (r["flops"] / bytes_moved) if bytes_moved > 0 else None

        item = dict(r)
        item["arith_intensity_flop_per_byte"] = arith_intensity
        item["pct_of_backend_case_best"] = pct_of_cohort_best
        item[f"retention_vs_{ref_square}_pct"] = retention_pct
        enriched.append(item)

    return enriched


def sort_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        rows,
        key=lambda r: (
            r["pass"],
            r["backend"],
            r["impl"],
            r["M"] * r["N"] * r["K"],
            r["case_name"],
        ),
    )


def render_box_table(
    title: str,
    headers: list[str],
    rows: list[list[str]],
    right_align_cols: set[int] | None = None,
) -> str:
    """Render a box-drawn Unicode table with zero external dependencies."""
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


def build_sections(rows: list[dict[str, Any]], ref_square: str) -> list[tuple[str, list[str], list[list[str]], set[int]]]:
    ret_key = f"retention_vs_{ref_square}_pct"

    scaling_rows = [
        r for r in rows if r["pass"] == "scaling" or (r["M"] == r["N"] == r["K"] and r["pass"] != "shapes")
    ]
    shape_rows = [r for r in rows if r["pass"] == "shapes" or (r["shape_type"] == "rectangular")]
    other_rows = [r for r in rows if r not in scaling_rows and r not in shape_rows]

    sections: list[tuple[str, list[str], list[list[str]], set[int]]] = []

    if scaling_rows:
        headers = [
            "Backend",
            "Impl",
            "Case",
            "Dim(M=N=K)",
            "MedTime(s)",
            "MedGFLOPS",
            "MaxGFLOPS",
            "Ovhd(%)",
            "%Best",
        ]
        body = [
            [
                r["backend"],
                r["impl"],
                r["case_name"],
                str(r["M"]),
                _fmt_float(r["gemm_time_median_sec"], 6),
                _fmt_float(r["gflops_median"], 2),
                _fmt_float(r["gflops_max"], 2),
                _fmt_float(r["overhead_pct"], 1),
                _fmt_float(r["pct_of_backend_case_best"], 1),
            ]
            for r in scaling_rows
        ]
        sections.append((
            "Square Scaling Performance (Sorted by Matrix Size)",
            headers,
            body,
            {3, 4, 5, 6, 7, 8},
        ))

    if shape_rows:
        headers = [
            "Backend",
            "Impl",
            "Case",
            "Shape(MxKxN)",
            "AI(F/B)",
            "MedTime(s)",
            "MedGFLOPS",
            f"RetVs{ref_square}(%)",
        ]
        body = [
            [
                r["backend"],
                r["impl"],
                r["case_name"],
                f"{r['M']}x{r['K']}x{r['N']}",
                _fmt_float(r["arith_intensity_flop_per_byte"], 2),
                _fmt_float(r["gemm_time_median_sec"], 6),
                _fmt_float(r["gflops_median"], 2),
                _fmt_float(r.get(ret_key), 1),
            ]
            for r in shape_rows
        ]
        sections.append((
            f"Rectangular Shape Performance (Retention vs {ref_square})",
            headers,
            body,
            {4, 5, 6, 7},
        ))

    if other_rows:
        headers = ["Pass", "Backend", "Impl", "Case", "MedTime(s)", "MedGFLOPS"]
        body = [
            [
                r["pass"],
                r["backend"],
                r["impl"],
                r["case_name"],
                _fmt_float(r["gemm_time_median_sec"], 6),
                _fmt_float(r["gflops_median"], 2),
            ]
            for r in other_rows
        ]
        sections.append(("Other Performance Rows", headers, body, {4, 5}))

    return sections


def write_csv(rows: list[dict[str, Any]], out_path: Path, ref_square: str) -> None:
    ret_key = f"retention_vs_{ref_square}_pct"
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
        "arith_intensity_flop_per_byte",
        "runs_total",
        "runs_passed",
        "runs_failed",
        "gemm_time_min_sec",
        "gemm_time_median_sec",
        "gemm_time_mean_sec",
        "gemm_time_std_sec",
        "total_run_median_sec",
        "overhead_median_sec",
        "overhead_pct",
        "gflops_max",
        "gflops_median",
        "gflops_mean",
        "speedup_vs_naive",
        "pct_of_backend_case_best",
        ret_key,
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
    blocks = ["# GEMM Performance Report", ""]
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
        "<title>GEMM Performance Report</title>",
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
        "<h1>GEMM Performance Report</h1>",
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
    parser = argparse.ArgumentParser(description="Generate structured GEMM performance tables and reports")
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
        "--ref-square",
        type=str,
        default="square_512",
        help="Square reference case for shape retention % (default: square_512)",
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
    raw_summary = load_summary_rows(csv_paths)
    impl_filter = {x.strip() for x in args.impls.split(",") if x.strip()} if args.impls else None

    filtered = filter_rows(raw_summary, args.pass_filter.strip(), args.backend.strip(), impl_filter)
    enriched = sort_rows(enrich_performance_metrics(filtered, args.ref_square))

    print("Loaded summary CSV(s):")
    for p in csv_paths:
        print(f"  - {p}")

    if not enriched:
        print("No matching rows found after applying filters.")
        return

    sections = build_sections(enriched, args.ref_square)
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
        csv_out = out_dir / f"performance_{stamp}.csv"
        write_csv(enriched, csv_out, args.ref_square)
        print(f"  - CSV:  {csv_out}")
    if "md" in formats:
        md_dir.mkdir(parents=True, exist_ok=True)
        md_out = md_dir / f"performance_{stamp}.md"
        write_markdown(sections, md_out)
        print(f"  - MD:   {md_out}")
    if "html" in formats:
        html_out = out_dir / f"performance_{stamp}.html"
        write_html(sections, html_out)
        print(f"  - HTML: {html_out}")


if __name__ == "__main__":
    main()