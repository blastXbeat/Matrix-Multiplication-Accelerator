#!/usr/bin/env python3
"""Generate publication-ready GEMM scaling, speedup, shape, execution, and roofline plots."""

import argparse
import csv
import datetime
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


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
DEFAULT_PLOTS_DIR = REPO_ROOT / "benchmarks" / "results" / "plots"

CPU_IMPL_ORDER = ["naive", "blocked", "simd", "openmp", "optimized", "blas"]
GPU_IMPL_ORDER = ["cuda_naive", "cuda_tiled", "cublas", "cublaslt", "cublasxt"]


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


def resolve_latest_csv(explicit_path: str, processed_dir: Path, pattern: str) -> Path | None:
    if explicit_path:
        p = Path(explicit_path.strip())
        resolved = p if p.is_absolute() else (REPO_ROOT / p)
        if not resolved.exists():
            raise FileNotFoundError(f"CSV not found: {resolved}")
        return resolved

    if not processed_dir.is_dir():
        return None
    matches = sorted(processed_dir.glob(pattern), key=lambda p: p.stat().st_mtime)
    return matches[-1] if matches else None


def load_csv_rows(csv_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            row: dict[str, Any] = {}
            for k, v in raw.items():
                if k is None:
                    continue
                key = k.strip()
                if key in {
                    "M",
                    "N",
                    "K",
                    "flops",
                    "bytes_moved",
                    "runs_total",
                    "runs_passed",
                    "runs_failed",
                }:
                    row[key] = _to_int(v)
                elif key in {
                    "pass",
                    "backend",
                    "impl",
                    "case_name",
                    "shape_type",
                    "regime",
                    "backend_baseline_impl",
                    "prev_impl",
                    "ref_lib_impl",
                }:
                    row[key] = (v or "").strip()
                else:
                    as_float = _to_float(v)
                    row[key] = as_float if as_float is not None else (v or "").strip()

            M = _to_int(row.get("M"))
            N = _to_int(row.get("N"))
            K = _to_int(row.get("K"))
            flops = _to_int(row.get("flops"))
            if flops <= 0 and M > 0 and N > 0 and K > 0:
                flops = 2 * M * N * K
            row["M"], row["N"], row["K"], row["flops"] = M, N, K, flops
            row.setdefault("pass", "unknown")
            row.setdefault("backend", "cpu")
            row.setdefault("impl", "unknown")
            row.setdefault("case_name", "unknown")
            row.setdefault("shape_type", "")

            gemm_med = (
                row.get("gemm_time_median_sec")
                if isinstance(row.get("gemm_time_median_sec"), float)
                else None
            )
            gflops_med = (
                row.get("gflops_median")
                if isinstance(row.get("gflops_median"), float)
                else None
            )
            if gflops_med is None and gemm_med is not None and gemm_med > 0 and flops > 0:
                gflops_med = (flops / gemm_med) / 1e9
            row["gflops_median"] = gflops_med

            rows.append(row)
    return rows


def filter_rows(
    rows: list[dict[str, Any]],
    pass_filter: str,
    backend_filter: str,
    impl_filter: set[str] | None,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for r in rows:
        if pass_filter != "all" and r.get("pass") != pass_filter:
            continue
        if backend_filter != "all" and r.get("backend") != backend_filter:
            continue
        if impl_filter is not None and r.get("impl") not in impl_filter:
            continue
        out.append(r)
    return out


def ordered_impls(rows: list[dict[str, Any]], backend: str) -> list[str]:
    present: list[str] = []
    for r in rows:
        impl = r.get("impl", "")
        if impl and impl not in present:
            present.append(impl)
    preferred = CPU_IMPL_ORDER if backend == "cpu" else GPU_IMPL_ORDER
    ordered = [x for x in preferred if x in present]
    extras = sorted(x for x in present if x not in ordered)
    return ordered + extras


def _impl_rank(impl: str, backend: str) -> tuple[int, str]:
    order = CPU_IMPL_ORDER if backend == "cpu" else GPU_IMPL_ORDER
    if impl in order:
        return (order.index(impl), impl)
    return (len(order), impl)


def _sort_cases_by_workload(rows: list[dict[str, Any]]) -> list[str]:
    best_vol: dict[str, int] = {}
    order: list[str] = []
    for r in rows:
        c = r.get("case_name", "")
        if not c:
            continue
        vol = r["M"] * r["N"] * r["K"]
        if c not in best_vol:
            order.append(c)
            best_vol[c] = vol
        elif vol > best_vol[c]:
            best_vol[c] = vol
    return sorted(order, key=lambda c: (best_vol[c], c))


def plot_scaling_curves(
    rows: list[dict[str, Any]],
    backend: str,
    metric: str,
    ylabel: str,
    title: str,
    out_path: Path,
    log_x: bool = True,
    log_y: bool = False,
) -> bool:
    scaling = [
        r
        for r in rows
        if (
            r.get("pass") == "scaling"
            or (r["M"] == r["N"] == r["K"] and r["M"] > 0 and r.get("pass") != "shapes")
        )
        and isinstance(r.get(metric), float)
    ]
    if not scaling:
        return False

    impls = ordered_impls(scaling, backend)
    series: dict[str, dict[int, float]] = defaultdict(dict)
    sizes_set: set[int] = set()

    for r in scaling:
        dim = r["M"] if r["M"] > 0 else r["N"]
        val = r[metric]
        if dim > 0 and isinstance(val, float):
            if log_y and val <= 0:
                continue
            sizes_set.add(dim)
            series[r["impl"]][dim] = val

    sizes = sorted(sizes_set)
    if not sizes or not series:
        return False

    fig, ax = plt.subplots(figsize=(9.8, 5.6))
    for impl in impls:
        pts = series.get(impl, {})
        xs = [s for s in sizes if s in pts]
        ys = [pts[s] for s in xs]
        if xs:
            ax.plot(xs, ys, marker="o", linewidth=2.1, markersize=6, label=impl)

    if log_x:
        ax.set_xscale("log", base=2)
        ax.set_xticks(sizes)
        ax.set_xticklabels([str(s) for s in sizes])
    if log_y:
        ax.set_yscale("log")

    ax.set_xlabel("Matrix Dimension (M = N = K)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(title="Implementation", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return True


def plot_speedup_by_case(
    rows: list[dict[str, Any]],
    speedup_rows: list[dict[str, Any]],
    backend: str,
    out_path: Path,
    step_mode: bool = False,
) -> bool:
    source = [r for r in speedup_rows if r.get("backend") == backend] if speedup_rows else []
    base_rows = [r for r in rows if r.get("backend") == backend]
    if not source and not base_rows:
        return False

    gf_lookup: dict[tuple[str, str], float] = {}
    for r in base_rows:
        if isinstance(r.get("gflops_median"), float):
            gf_lookup[(r["pass"], r["case_name"], r["impl"])] = r["gflops_median"]

    sp_lookup: dict[tuple[str, str, str], float] = {}
    for r in source:
        col = "step_speedup_vs_prev" if step_mode else "speedup_vs_backend_naive"
        if isinstance(r.get(col), float):
            sp_lookup[(r["pass"], r["case_name"], r["impl"])] = r[col]

    base_impl = "cuda_naive" if backend == "gpu" else "naive"
    cases = _sort_cases_by_workload(source if source else base_rows)
    impls = ordered_impls(source if source else base_rows, backend)
    if not step_mode:
        impls = [i for i in impls if i != base_impl]
    if not cases or not impls:
        return False

    x_positions = np.arange(len(cases), dtype=float)
    width = 0.82 / max(1, len(impls))

    fig, ax = plt.subplots(figsize=(max(10.5, len(cases) * 1.15), 5.6))
    any_bar = False

    for idx, impl in enumerate(impls):
        vals: list[float] = []
        for cname in cases:
            sp: float | None = None
            for p_name in {r["pass"] for r in (source if source else base_rows)}:
                if (p_name, cname, impl) in sp_lookup:
                    sp = sp_lookup[(p_name, cname, impl)]
                    break
            if sp is None and not step_mode:
                for r in base_rows:
                    if r["case_name"] == cname and r["impl"] == impl:
                        for col in ("speedup_vs_backend_naive", "speedup_vs_naive"):
                            if isinstance(r.get(col), float):
                                sp = r[col]
                                break
                        if sp is None and isinstance(r.get("gflops_median"), float):
                            b_gf = gf_lookup.get((r["pass"], cname, base_impl))
                            if b_gf and b_gf > 0:
                                sp = r["gflops_median"] / b_gf
                        break
            vals.append(sp if sp is not None else 0.0)
            if sp is not None and sp > 0:
                any_bar = True

        offset = (idx - (len(impls) - 1) / 2.0) * width
        ax.bar(x_positions + offset, vals, width=width, label=impl)

    if not any_bar:
        plt.close(fig)
        return False

    ref_label = "Previous Tier (1.0x)" if step_mode else f"Baseline ({base_impl} = 1.0x)"
    ax.axhline(1.0, color="#6b7280", linestyle=":", linewidth=1.2, label=ref_label)
    ax.set_xticks(x_positions)
    ax.set_xticklabels(cases, rotation=28, ha="right")
    ax.set_ylabel("Step Gain vs. Previous Tier (x)" if step_mode else f"Speedup vs {base_impl} (x)")
    ax.set_title(
        f"{backend.upper()} Step-over-Step Optimization Gains"
        if step_mode
        else f"{backend.upper()} Speedup Across Benchmark Cases"
    )
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(title="Implementation", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return True


def plot_shapes_comparison(
    all_backend_rows: list[dict[str, Any]],
    backend: str,
    ref_square: str,
    out_path: Path,
    heatmap_out_path: Path,
) -> tuple[bool, bool]:
    b_all = [r for r in all_backend_rows if r.get("backend") == backend]
    shape_rows = [
        r
        for r in b_all
        if (r.get("pass") == "shapes" or r.get("shape_type") == "rectangular")
        and isinstance(r.get("gflops_median"), float)
    ]
    if not shape_rows:
        return False, False

    cases = _sort_cases_by_workload(shape_rows)
    impls = ordered_impls(shape_rows, backend)
    if not cases or not impls:
        return False, False

    grid: dict[tuple[str, str], float] = {
        (r["case_name"], r["impl"]): r["gflops_median"] for r in shape_rows
    }

    x_pos = np.arange(len(cases), dtype=float)
    width = 0.82 / max(1, len(impls))

    fig, ax = plt.subplots(figsize=(max(10.5, len(cases) * 1.25), 5.6))
    for idx, impl in enumerate(impls):
        vals = [grid.get((c, impl), 0.0) for c in cases]
        offset = (idx - (len(impls) - 1) / 2.0) * width
        ax.bar(x_pos + offset, vals, width=width, label=impl)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(cases, rotation=28, ha="right")
    ax.set_ylabel("Median Throughput (GFLOPS/s)")
    ax.set_title(f"{backend.upper()} Rectangular Shape Performance")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(title="Implementation", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)

    ref_gf: dict[str, float] = {}
    for r in b_all:
        if r.get("case_name") == ref_square and isinstance(r.get("gflops_median"), float):
            ref_gf[r["impl"]] = r["gflops_median"]

    if not ref_gf:
        return True, False

    matrix = np.full((len(impls), len(cases)), np.nan, dtype=float)
    for r_idx, impl in enumerate(impls):
        base_val = ref_gf.get(impl)
        if not base_val or base_val <= 0:
            continue
        for c_idx, cname in enumerate(cases):
            cur = grid.get((cname, impl))
            if cur is not None:
                matrix[r_idx, c_idx] = (cur / base_val) * 100.0

    if np.all(np.isnan(matrix)):
        return True, False

    fig_h, ax_h = plt.subplots(figsize=(max(9.0, len(cases) * 1.15), max(4.5, len(impls) * 0.65)))
    im = ax_h.imshow(matrix, aspect="auto", cmap="YlGnBu")
    ax_h.set_xticks(np.arange(len(cases)))
    ax_h.set_xticklabels(cases, rotation=28, ha="right")
    ax_h.set_yticks(np.arange(len(impls)))
    ax_h.set_yticklabels(impls)

    for i in range(len(impls)):
        for j in range(len(cases)):
            v = matrix[i, j]
            if not math.isnan(v):
                ax_h.text(j, i, f"{v:.0f}%", ha="center", va="center", fontsize=8, color="#111827")

    cbar = fig_h.colorbar(im, ax=ax_h)
    cbar.set_label(f"Retention vs. {ref_square} (%)")
    ax_h.set_title(f"{backend.upper()} Shape Throughput Retention vs. {ref_square}")
    fig_h.tight_layout()
    fig_h.savefig(heatmap_out_path, dpi=160)
    plt.close(fig_h)
    return True, True


def plot_execution_time(
    rows: list[dict[str, Any]],
    backend: str,
    metric_col: str,
    metric_title: str,
    out_path: Path,
    log_y: bool = False,
    unit: str = "ms",
    color: str = "#2563eb",
) -> bool:
    scale = 1000.0 if unit == "ms" else 1.0
    valid = sorted(
        [
            r
            for r in rows
            if r.get("backend") == backend
            and isinstance(r.get(metric_col), float)
            and (not log_y or r[metric_col] > 0.0)
        ],
        key=lambda r: (
            r["M"] * r["N"] * r["K"],
            r["case_name"],
            _impl_rank(r.get("impl", ""), backend),
        ),
    )
    if not valid:
        return False

    labels = [f"{r['case_name']} [{r['impl']}]" for r in valid]
    values = [r[metric_col] * scale for r in valid]

    x = np.arange(len(labels), dtype=float)
    fig_width = min(34.0, max(11.0, len(labels) * 0.42))
    fig, ax = plt.subplots(figsize=(fig_width, 5.8))
    ax.bar(x, values, width=0.68, color=color)

    if log_y:
        ax.set_yscale("log")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_xlabel("Benchmark Case [Implementation]")
    ax.set_ylabel(f"{metric_title} ({unit})")
    ax.set_title(f"{backend.upper()} — {metric_title} (All Implementations)")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return True


def plot_roofline(roofline_rows: list[dict[str, Any]], backend: str, out_path: Path) -> bool:
    pts = [
        r
        for r in roofline_rows
        if isinstance(r.get("arithmetic_intensity"), float)
        and r["arithmetic_intensity"] > 0
        and isinstance(r.get("gflops_median"), float)
        and r["gflops_median"] > 0
    ]
    if not pts:
        return False

    peak_gf: float | None = None
    bw_gbs: float | None = None
    for r in pts:
        if isinstance(r.get("peak_gflops_ceiling"), float) and r["peak_gflops_ceiling"] > 0:
            peak_gf = r["peak_gflops_ceiling"]
        if isinstance(r.get("bw_gbs_ceiling"), float) and r["bw_gbs_ceiling"] > 0:
            bw_gbs = r["bw_gbs_ceiling"]

    ais = [r["arithmetic_intensity"] for r in pts]
    min_ai = max(1e-3, min(ais) * 0.5)
    max_ai = max(ais) * 2.0

    fig, ax = plt.subplots(figsize=(9.8, 5.8))

    if peak_gf and bw_gbs:
        ridge = peak_gf / bw_gbs
        roof_x = sorted({min_ai, ridge, max_ai})
        roof_y = [min(peak_gf, bw_gbs * x) for x in roof_x]
        ax.plot(roof_x, roof_y, color="#111827", linestyle="--", linewidth=2.0, label="Roofline Ceiling")

    by_impl: dict[str, tuple[list[float], list[float]]] = defaultdict(lambda: ([], []))
    for r in pts:
        by_impl[r["impl"]][0].append(r["arithmetic_intensity"])
        by_impl[r["impl"]][1].append(r["gflops_median"])

    for impl in ordered_impls(pts, backend):
        xs, ys = by_impl.get(impl, ([], []))
        if xs:
            ax.scatter(xs, ys, s=58, alpha=0.88, label=impl)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(min_ai, max_ai)
    ax.set_xlabel("Arithmetic Intensity (FLOPs / Byte)")
    ax.set_ylabel("Achieved Median Throughput (GFLOPS/s)")
    ax.set_title(f"{backend.upper()} Roofline Model")
    ax.grid(True, which="both", linestyle="--", alpha=0.25)
    ax.legend(title="Implementation", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate GEMM scaling, speedup, shape, execution, and roofline plots"
    )
    parser.add_argument(
        "--input",
        type=str,
        default="",
        help="Path to summary_*.csv (default: latest summary_*.csv in benchmarks/results/processed)",
    )
    parser.add_argument(
        "--speedup-csv",
        type=str,
        default="",
        help="Optional path to speedup_*.csv (default: latest speedup_*.csv if present)",
    )
    parser.add_argument(
        "--roofline-csv",
        type=str,
        default="",
        help="Optional path to roofline_*.csv (default: latest roofline_*.csv if present)",
    )
    parser.add_argument(
        "--processed-dir",
        type=str,
        default="",
        help="Directory containing processed CSVs (default: benchmarks/results/processed)",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="",
        help="Directory where plot PNGs are saved (default: benchmarks/results/plots)",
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
        choices=["cpu", "gpu", "all"],
        help="Backend to plot: cpu, gpu, or all (default: all)",
    )
    parser.add_argument(
        "--impls",
        type=str,
        default="",
        help="Comma-separated list of implementations to include",
    )
    parser.add_argument(
        "--ref-square",
        type=str,
        default="square_512",
        help="Square reference case for shape retention heatmap (default: square_512)",
    )
    parser.add_argument(
        "--unit",
        type=str,
        default="ms",
        choices=["ms", "s"],
        help="Time unit for Kernel Execution and Program Execution plots: ms or s (default: ms)",
    )
    parser.add_argument(
        "--log-time",
        action="store_true",
        help="Use log y-axis for execution time plots",
    )
    args = parser.parse_args()

    proc_dir = Path(args.processed_dir) if args.processed_dir else DEFAULT_PROCESSED_DIR
    if not proc_dir.is_absolute():
        proc_dir = REPO_ROOT / proc_dir

    summary_csv = resolve_latest_csv(args.input, proc_dir, "summary_*.csv")
    if summary_csv is None:
        raise FileNotFoundError(
            f"No summary_*.csv found in {proc_dir}. Run analyse_raw.py first or pass --input."
        )

    speedup_csv = resolve_latest_csv(args.speedup_csv, proc_dir, "speedup_*.csv")
    roofline_csv = resolve_latest_csv(args.roofline_csv, proc_dir, "roofline_*.csv")

    all_rows = load_csv_rows(summary_csv)
    impl_filter = {x.strip() for x in args.impls.split(",") if x.strip()} if args.impls else None
    filtered = filter_rows(all_rows, args.pass_filter.strip(), "all", impl_filter)

    sp_rows = (
        filter_rows(load_csv_rows(speedup_csv), args.pass_filter.strip(), "all", impl_filter)
        if speedup_csv is not None
        else []
    )
    roof_rows = (
        filter_rows(load_csv_rows(roofline_csv), args.pass_filter.strip(), "all", impl_filter)
        if roofline_csv is not None
        else []
    )

    out_dir = Path(args.out_dir) if args.out_dir else DEFAULT_PLOTS_DIR
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    backends = ["cpu", "gpu"] if args.backend == "all" else [args.backend]
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    saved: list[Path] = []

    print(f"Using summary CSV: {summary_csv}")
    if speedup_csv is not None:
        print(f"Using speedup CSV:  {speedup_csv}")
    if roofline_csv is not None:
        print(f"Using roofline CSV: {roofline_csv}")

    for b in backends:
        b_all = [r for r in all_rows if r.get("backend") == b]
        b_rows = [r for r in filtered if r.get("backend") == b]
        if not b_rows:
            continue

        gf_path = out_dir / f"gflops_vs_size_{b}_{stamp}.png"
        if plot_scaling_curves(
            b_rows,
            backend=b,
            metric="gflops_median",
            ylabel="Median Throughput (GFLOPS/s)",
            title=f"{b.upper()} Throughput vs. Matrix Size",
            out_path=gf_path,
            log_x=True,
            log_y=False,
        ):
            saved.append(gf_path)

        t_path = out_dir / f"time_vs_size_{b}_{stamp}.png"
        if plot_scaling_curves(
            b_rows,
            backend=b,
            metric="gemm_time_median_sec",
            ylabel="Median Kernel Execution (s)",
            title=f"{b.upper()} Kernel Execution vs. Matrix Size",
            out_path=t_path,
            log_x=True,
            log_y=args.log_time,
        ):
            saved.append(t_path)

        b_sp = [r for r in sp_rows if r.get("backend") == b]
        sp_path = out_dir / f"speedup_vs_base_{b}_{stamp}.png"
        if plot_speedup_by_case(b_rows, b_sp, backend=b, out_path=sp_path, step_mode=False):
            saved.append(sp_path)

        if b_sp:
            step_path = out_dir / f"speedup_step_gains_{b}_{stamp}.png"
            if plot_speedup_by_case(b_rows, b_sp, backend=b, out_path=step_path, step_mode=True):
                saved.append(step_path)

        sh_path = out_dir / f"shapes_gflops_{b}_{stamp}.png"
        hm_path = out_dir / f"shapes_retention_{b}_{stamp}.png"
        sh_ok, hm_ok = plot_shapes_comparison(
            b_all,
            backend=b,
            ref_square=args.ref_square,
            out_path=sh_path,
            heatmap_out_path=hm_path,
        )
        if sh_ok:
            saved.append(sh_path)
        if hm_ok:
            saved.append(hm_path)

        ke_path = out_dir / f"kernel_execution_{b}_{stamp}.png"
        if plot_execution_time(
            b_rows,
            backend=b,
            metric_col="gemm_time_median_sec",
            metric_title="Kernel Execution",
            out_path=ke_path,
            log_y=args.log_time,
            unit=args.unit,
            color="#2563eb",
        ):
            saved.append(ke_path)

        pe_path = out_dir / f"program_execution_{b}_{stamp}.png"
        if plot_execution_time(
            b_rows,
            backend=b,
            metric_col="total_run_median_sec",
            metric_title="Program Execution",
            out_path=pe_path,
            log_y=args.log_time,
            unit=args.unit,
            color="#0d9488",
        ):
            saved.append(pe_path)

        if roof_rows:
            b_roof = [r for r in roof_rows if r.get("backend") == b]
            rf_path = out_dir / f"roofline_{b}_{stamp}.png"
            if plot_roofline(b_roof, backend=b, out_path=rf_path):
                saved.append(rf_path)

    if saved:
        print("\nSaved plots:")
        for p in saved:
            print(f"  - {p}")
    else:
        print("\nNo plots generated for the selected filters/data.")


if __name__ == "__main__":
    main()