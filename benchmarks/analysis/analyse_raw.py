#!/usr/bin/env python3
"""Analyze raw GEMM benchmark CSVs into processed summary tables and speedups."""

import argparse
import csv
import datetime
import math
import statistics
from collections import defaultdict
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
DEFAULT_RAW_DIR = REPO_ROOT / "benchmarks" / "results" / "raw"
DEFAULT_PROCESSED_DIR = REPO_ROOT / "benchmarks" / "results" / "processed"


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
                raise FileNotFoundError(f"Input CSV not found: {resolved}")
            paths.append(resolved)
        return paths

    raw_dir = Path(args.raw_dir) if args.raw_dir else DEFAULT_RAW_DIR
    if not raw_dir.is_absolute():
        raw_dir = REPO_ROOT / raw_dir

    candidates = sorted(raw_dir.glob("*.csv"), key=lambda p: p.stat().st_mtime)
    if args.prefix:
        candidates = [p for p in candidates if p.name.startswith(args.prefix)]

    if not candidates:
        raise FileNotFoundError(f"No matching CSV files found in {raw_dir}")

    if args.all:
        return candidates
    return [candidates[-1]]


def load_rows(csv_paths: list[Path]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    valid_rows: list[dict[str, Any]] = []
    failure_rows: list[dict[str, Any]] = []

    for csv_path in csv_paths:
        with csv_path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for idx, raw in enumerate(reader, start=2):
                pass_name = (raw.get("pass") or "unknown").strip()
                backend = (raw.get("backend") or "cpu").strip()
                impl = (raw.get("impl") or raw.get("implementation") or "unknown").strip()
                case_name = (raw.get("case_name") or raw.get("dataset") or "unknown").strip()
                shape_type = (raw.get("shape_type") or "").strip()

                M = _to_int(raw.get("M"))
                N = _to_int(raw.get("N"))
                K = _to_int(raw.get("K"))
                flops = _to_int(raw.get("flops"))
                if flops <= 0 and M > 0 and N > 0 and K > 0:
                    flops = 2 * M * N * K

                gemm_time = _to_float(raw.get("gemm_time_sec"))
                if gemm_time is None:
                    gemm_time = _to_float(raw.get("time_sec"))
                total_time = _to_float(raw.get("total_run_sec"))

                gflops = _to_float(raw.get("gflops"))
                if gflops is None and gemm_time is not None and gemm_time > 0 and flops > 0:
                    gflops = (flops / gemm_time) / 1e9

                passed_raw = raw.get("passed")
                timed_out = _to_int(raw.get("timed_out"), 0)
                exit_code = _to_int(raw.get("exit_code"), 0)

                if passed_raw is not None and str(passed_raw).strip() != "":
                    passed = _to_int(passed_raw, 0) == 1
                else:
                    status_str = (raw.get("status") or "").strip().upper()
                    passed = status_str in ("PASS", "PASSED", "OK", "1", "TRUE")

                is_ok = passed and (timed_out == 0) and (exit_code == 0) and (gemm_time is not None) and (gemm_time > 0)

                rec = {
                    "source_file": csv_path.name,
                    "line": idx,
                    "pass": pass_name,
                    "backend": backend,
                    "impl": impl,
                    "case_name": case_name,
                    "shape_type": shape_type,
                    "M": M,
                    "N": N,
                    "K": K,
                    "flops": flops,
                    "gemm_time_sec": gemm_time,
                    "total_run_sec": total_time,
                    "gflops": gflops,
                    "passed": int(is_ok),
                    "exit_code": exit_code,
                    "timed_out": timed_out,
                    "error_msg": (raw.get("error_msg") or "").strip(),
                }

                if is_ok:
                    valid_rows.append(rec)
                else:
                    failure_rows.append(rec)

    return valid_rows, failure_rows


def summarize(valid_rows: list[dict[str, Any]], failure_rows: list[dict[str, Any]], ref_square: str) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str, str, int, int, int, int], list[dict[str, Any]]] = defaultdict(list)
    counts_total: dict[tuple[str, str, str, str, int, int, int, int], int] = defaultdict(int)
    counts_fail: dict[tuple[str, str, str, str, int, int, int, int], int] = defaultdict(int)

    for r in valid_rows:
        key = (r["pass"], r["backend"], r["impl"], r["case_name"], r["M"], r["N"], r["K"], r["flops"])
        grouped[key].append(r)
        counts_total[key] += 1

    for r in failure_rows:
        key = (r["pass"], r["backend"], r["impl"], r["case_name"], r["M"], r["N"], r["K"], r["flops"])
        counts_total[key] += 1
        counts_fail[key] += 1

    all_keys = sorted(counts_total.keys())
    summary_rows: list[dict[str, Any]] = []

    # Map median GFLOPS by (pass, backend, case_name, impl) for speedup calculation
    med_gflops_lookup: dict[tuple[str, str, str, str], float] = {}
    # Map median GFLOPS for square reference case per (pass, backend, impl)
    square_ref_lookup: dict[tuple[str, str, str], float] = {}

    for key in all_keys:
        pass_name, backend, impl, case_name, M, N, K, flops = key
        ok_list = grouped.get(key, [])
        if not ok_list:
            continue
        g_vals = [x["gflops"] for x in ok_list if x["gflops"] is not None]
        if g_vals:
            med_g = statistics.median(g_vals)
            med_gflops_lookup[(pass_name, backend, case_name, impl)] = med_g
            if case_name == ref_square:
                square_ref_lookup[(pass_name, backend, impl)] = med_g

    for key in all_keys:
        pass_name, backend, impl, case_name, M, N, K, flops = key
        ok_list = grouped.get(key, [])

        gemm_times = [x["gemm_time_sec"] for x in ok_list if x["gemm_time_sec"] is not None]
        total_times = [x["total_run_sec"] for x in ok_list if x["total_run_sec"] is not None]
        gflops_vals = [x["gflops"] for x in ok_list if x["gflops"] is not None]

        gemm_min = min(gemm_times) if gemm_times else None
        gemm_med = statistics.median(gemm_times) if gemm_times else None
        gemm_mean = statistics.mean(gemm_times) if gemm_times else None
        gemm_std = statistics.stdev(gemm_times) if len(gemm_times) >= 2 else 0.0 if gemm_times else None

        total_med = statistics.median(total_times) if total_times else None
        overhead_med = (
            (total_med - gemm_med)
            if (total_med is not None and gemm_med is not None)
            else None
        )

        gf_max = max(gflops_vals) if gflops_vals else None
        gf_med = statistics.median(gflops_vals) if gflops_vals else None
        gf_mean = statistics.mean(gflops_vals) if gflops_vals else None

        naive_name = "cuda_naive" if backend == "gpu" else "naive"
        naive_med = med_gflops_lookup.get((pass_name, backend, case_name, naive_name))
        speedup_vs_naive = (
            (gf_med / naive_med)
            if (gf_med is not None and naive_med is not None and naive_med > 0)
            else None
        )

        ref_gf = square_ref_lookup.get((pass_name, backend, impl))
        ratio_vs_square = (
            (gf_med / ref_gf)
            if (gf_med is not None and ref_gf is not None and ref_gf > 0)
            else None
        )

        shape_type = ok_list[0]["shape_type"] if ok_list else ""

        summary_rows.append(
            {
                "pass": pass_name,
                "backend": backend,
                "impl": impl,
                "case_name": case_name,
                "shape_type": shape_type,
                "M": M,
                "N": N,
                "K": K,
                "flops": flops,
                "runs_total": counts_total[key],
                "runs_passed": len(ok_list),
                "runs_failed": counts_fail[key],
                "gemm_time_min_sec": f"{gemm_min:.9f}" if gemm_min is not None else "",
                "gemm_time_median_sec": f"{gemm_med:.9f}" if gemm_med is not None else "",
                "gemm_time_mean_sec": f"{gemm_mean:.9f}" if gemm_mean is not None else "",
                "gemm_time_std_sec": f"{gemm_std:.9f}" if gemm_std is not None else "",
                "total_run_median_sec": f"{total_med:.9f}" if total_med is not None else "",
                "overhead_median_sec": f"{overhead_med:.9f}" if overhead_med is not None else "",
                "gflops_max": f"{gf_max:.6f}" if gf_max is not None else "",
                "gflops_median": f"{gf_med:.6f}" if gf_med is not None else "",
                "gflops_mean": f"{gf_mean:.6f}" if gf_mean is not None else "",
                "speedup_vs_naive": f"{speedup_vs_naive:.4f}" if speedup_vs_naive is not None else "",
                f"gflops_ratio_vs_{ref_square}": f"{ratio_vs_square:.4f}" if ratio_vs_square is not None else "",
            }
        )

    return summary_rows


def print_console_report(summary_rows: list[dict[str, Any]], failure_rows: list[dict[str, Any]], ref_square: str) -> None:
    if failure_rows:
        print(f"\n[!] Found {len(failure_rows)} failed/timed-out runs:")
        for r in failure_rows[:15]:
            print(
                f"    - [{r['pass']}:{r['backend']}:{r['impl']}] {r['case_name']} "
                f"(exit={r['exit_code']}, timeout={r['timed_out']}): {r['error_msg'] or 'failed'}"
            )
        if len(failure_rows) > 15:
            print(f"    ... and {len(failure_rows) - 15} more (see failures CSV)")

    if not summary_rows:
        print("\nNo passing runs to summarize.")
        return

    ratio_col = f"gflops_ratio_vs_{ref_square}"
    print("\n=== Processed Benchmark Summary (Median GFLOPS & Speedup) ===")
    header = (
        f"{'Pass':<8} {'Backend':<7} {'Impl':<14} {'Case':<14} "
        f"{'MedTime(s)':>11} {'MedGFLOPS':>10} {'SpdNaive':>9} {'vsSqRef':>8}"
    )
    print(header)
    print("-" * len(header))

    for r in summary_rows:
        t_str = r["gemm_time_median_sec"] or "N/A"
        gf_str = r["gflops_median"] or "N/A"
        spd_str = r["speedup_vs_naive"] or "-"
        rat_str = r.get(ratio_col) or "-"
        print(
            f"{r['pass']:<8} {r['backend']:<7} {r['impl']:<14} {r['case_name']:<14} "
            f"{t_str:>11} {gf_str:>10} {spd_str:>9} {rat_str:>8}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze raw GEMM benchmark CSVs")
    parser.add_argument(
        "--input",
        type=str,
        default="",
        help="Comma-separated path(s) to raw CSV file(s) (default: latest CSV in benchmarks/results/raw)",
    )
    parser.add_argument(
        "--raw-dir",
        type=str,
        default="",
        help="Directory containing raw CSVs (default: benchmarks/results/raw)",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="",
        help="Output directory for processed CSVs (default: benchmarks/results/processed)",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default="",
        help="Filter raw CSVs by filename prefix (e.g., scaling_, shapes_, sanity_)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Analyze all matching CSVs in raw-dir instead of only the latest one",
    )
    parser.add_argument(
        "--ref-square",
        type=str,
        default="square_512",
        help="Square case name used for gflops_ratio_vs_<ref_square> (default: square_512)",
    )
    args = parser.parse_args()

    csv_paths = resolve_input_csvs(args)
    valid_rows, failure_rows = load_rows(csv_paths)
    summary_rows = summarize(valid_rows, failure_rows, args.ref_square)

    out_dir = Path(args.out_dir) if args.out_dir else DEFAULT_PROCESSED_DIR
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_path = out_dir / f"summary_{stamp}.csv"

    if summary_rows:
        with summary_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)

    failures_path: Path | None = None
    if failure_rows:
        failures_path = out_dir / f"failures_{stamp}.csv"
        with failures_path.open("w", newline="", encoding="utf-8") as f:
            fieldnames = list(failure_rows[0].keys())
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(failure_rows)

    print("Analyzed raw CSV(s):")
    for p in csv_paths:
        print(f"  - {p}")

    print_console_report(summary_rows, failure_rows, args.ref_square)

    if summary_rows:
        print(f"\nSaved processed summary: {summary_path}")
    if failures_path:
        print(f"Saved failure log:       {failures_path}")


if __name__ == "__main__":
    main()