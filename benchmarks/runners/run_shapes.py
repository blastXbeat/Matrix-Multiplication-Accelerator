#!/usr/bin/env python3
"""Pass 3 Rectangular Shape Stress Runner for CPU and GPU GEMM implementations."""

import argparse
import csv
import datetime
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

try:
    import yaml  # type: ignore
except ImportError:
    yaml = None

TIME_RE = re.compile(r"TIME_SEC:\s*([0-9]*\.?[0-9]+(?:[eE][+-]?[0-9]+)?)")
BRAILLE_FRAMES = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]


def find_repo_root(start_file: Path) -> Path:
    """Locate the top-level Matrix-Multiplication-Accelerator repository root."""
    resolved = start_file.resolve()
    current = resolved.parent
    for candidate in [current, *current.parents]:
        if (candidate / "benchmarks").is_dir() and (candidate / "verification").is_dir():
            return candidate
        if (candidate / "bin").is_dir() and (candidate / "verification").is_dir():
            return candidate
    return resolved.parents[2] if len(resolved.parents) >= 3 else resolved.parent


REPO_ROOT = find_repo_root(Path(__file__))
CPU_CONFIG_PATH = REPO_ROOT / "benchmarks" / "configs" / "cpu.yaml"
GPU_CONFIG_PATH = REPO_ROOT / "benchmarks" / "configs" / "gpu.yaml"

RECTANGULAR_CASES: list[str] = [
    "large_output",
    "skinny_gemm",
    "small_output",
    "tall_input",
    "tall_output",
    "wide_input",
    "wide_output",
]

CSV_FIELDS = [
    "timestamp",
    "pass",
    "backend",
    "impl",
    "case_name",
    "shape_type",
    "matrix_dir",
    "M",
    "N",
    "K",
    "flops",
    "warmup",
    "repeat_idx",
    "gemm_time_sec",
    "total_run_sec",
    "gflops",
    "passed",
    "exit_code",
    "timed_out",
    "error_msg",
]


def _strip_yaml_comment(line: str) -> str:
    in_single = False
    in_double = False
    out = []
    for ch in line:
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            break
        out.append(ch)
    return "".join(out).strip()


def _parse_scalar(val: str) -> Any:
    val = val.strip()
    if len(val) >= 2 and ((val[0] == '"' and val[-1] == '"') or (val[0] == "'" and val[-1] == "'")):
        return val[1:-1]
    if val.lower() == "true":
        return True
    if val.lower() == "false":
        return False
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        return val


def load_yaml_file(path: Path) -> dict[str, Any]:
    """Load YAML via PyYAML if available, or fall back to a minimal parser for build/runner YAML."""
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    raw_text = path.read_text(encoding="utf-8")
    if yaml is not None:
        return yaml.safe_load(raw_text) or {}

    root: dict[str, Any] = {}
    section: str | None = None
    subsection: str | None = None
    in_implementations = False
    current_impl: dict[str, Any] | None = None

    for raw_line in raw_text.splitlines():
        clean = _strip_yaml_comment(raw_line)
        if not clean:
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))

        if indent == 0 and clean.endswith(":"):
            key = clean[:-1].strip()
            subsection = None
            if key == "implementations":
                in_implementations = True
                current_impl = None
                root.setdefault("implementations", [])
                section = None
            else:
                in_implementations = False
                current_impl = None
                section = key
                root.setdefault(section, {})
            continue

        if in_implementations:
            if clean.startswith("- "):
                current_impl = {}
                root["implementations"].append(current_impl)
                item_body = clean[2:].strip()
                if ":" in item_body:
                    k, v = item_body.split(":", 1)
                    current_impl[k.strip()] = _parse_scalar(v)
            elif current_impl is not None and ":" in clean:
                k, v = clean.split(":", 1)
                v_strip = v.strip()
                if v_strip.startswith("[") and v_strip.endswith("]"):
                    inner = v_strip[1:-1].strip()
                    current_impl[k.strip()] = (
                        [_parse_scalar(x) for x in inner.split(",") if x.strip()] if inner else []
                    )
                else:
                    current_impl[k.strip()] = _parse_scalar(v_strip)
            continue

        if section is not None:
            if indent >= 4 and subsection is not None and ":" in clean:
                k, v = clean.split(":", 1)
                root[section][subsection][k.strip()] = _parse_scalar(v)
            elif clean.endswith(":"):
                sub = clean[:-1].strip()
                subsection = sub
                root[section].setdefault(sub, {})
            elif ":" in clean:
                subsection = None
                k, v = clean.split(":", 1)
                root[section][k.strip()] = _parse_scalar(v)

    return root


def auto_warmup(M: int, N: int, K: int, backend: str) -> int:
    """Automatically adjust warmup iterations based on matrix FLOP count."""
    flops = 2 * int(M) * int(N) * int(K)
    is_gpu = backend == "gpu"

    if flops <= 5_000_000:
        return 5 if is_gpu else 3
    if flops <= 100_000_000:
        return 3 if is_gpu else 2
    if flops <= 1_000_000_000:
        return 1
    return 1 if is_gpu else 0


def parse_meta_txt(meta_path: Path) -> tuple[int, int, int]:
    """Parse M, N, K from a dataset folder's meta.txt."""
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing meta.txt: {meta_path}")

    dims: dict[str, int] = {}
    text = meta_path.read_text(encoding="utf-8")

    for match in re.finditer(r"\b([MNK])\s*[:=]\s*(\d+)", text, flags=re.IGNORECASE):
        dims[match.group(1).upper()] = int(match.group(2))

    if len(dims) < 3:
        nums = [int(tok) for tok in re.findall(r"\b\d+\b", text)]
        if len(nums) >= 3:
            dims.setdefault("M", nums[0])
            dims.setdefault("N", nums[1])
            dims.setdefault("K", nums[2])

    if not all(k in dims for k in ("M", "N", "K")):
        raise ValueError(f"Could not parse M, N, K from {meta_path}: {text.strip()!r}")

    return dims["M"], dims["N"], dims["K"]


def resolve_path(repo_root: Path, p: str | Path) -> Path:
    path_obj = Path(p)
    return path_obj if path_obj.is_absolute() else (repo_root / path_obj)


def format_progress_bar(current: int, total: int, width: int = 24) -> str:
    if total <= 0:
        return "[" + ("-" * width) + "] 0/0"
    ratio = min(max(current / total, 0.0), 1.0)
    filled = int(round(ratio * width))
    bar = ("#" * filled) + ("-" * (width - filled))
    return f"[{bar}] {current}/{total} ({int(ratio * 100):3d}%)"


def render_status_line(
    spinner_idx: int,
    step_idx: int,
    total_steps: int,
    backend: str,
    impl: str,
    case_name: str,
    M: int,
    N: int,
    K: int,
    rep: int,
    repeats: int,
    warmup: int,
) -> None:
    frame = BRAILLE_FRAMES[spinner_idx % len(BRAILLE_FRAMES)]
    bar = format_progress_bar(step_idx, total_steps)
    line = (
        f"\r{frame} {bar} | {backend.upper()}:{impl} | "
        f"{case_name} ({M}x{K}x{N}) | rep {rep}/{repeats} | warmup={warmup}"
    )
    sys.stdout.write(line[:140].ljust(140))
    sys.stdout.flush()


def run_with_spinner(
    cmd: list[str],
    timeout_sec: float,
    step_idx: int,
    total_steps: int,
    backend: str,
    impl: str,
    case_name: str,
    M: int,
    N: int,
    K: int,
    rep: int,
    repeats: int,
    warmup: int,
) -> tuple[int, str, float, bool]:
    """Execute a binary while animating a Braille spinner and measuring wall time."""
    t_wall_start = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    spin_idx = 0
    timed_out = False
    stdout_str = ""
    stderr_str = ""

    while True:
        ret = proc.poll()
        if ret is not None:
            out, err = proc.communicate()
            stdout_str += out or ""
            stderr_str += err or ""
            break

        elapsed_wall = time.perf_counter() - t_wall_start
        if elapsed_wall > timeout_sec:
            timed_out = True
            proc.kill()
            out, err = proc.communicate()
            stdout_str += out or ""
            stderr_str += err or ""
            break

        render_status_line(
            spin_idx, step_idx, total_steps, backend, impl, case_name, M, N, K, rep, repeats, warmup
        )
        spin_idx += 1
        time.sleep(0.08)

    total_run_sec = time.perf_counter() - t_wall_start
    combined_out = (stdout_str + "\n" + stderr_str).strip()
    exit_code = -1 if timed_out else (proc.returncode if proc.returncode is not None else -1)
    return exit_code, combined_out, total_run_sec, timed_out


def load_backend_targets(
    repo_root: Path,
    backend: str,
    cfg: dict[str, Any],
    impl_filter: set[str] | None,
) -> tuple[list[tuple[str, str, Path]], dict[str, Any]]:
    build_settings = cfg.get("build_settings", {})
    out_dir = resolve_path(repo_root, build_settings.get("output_dir", f"bin/{backend}"))
    runner_cfg = cfg.get("runner", {})

    targets: list[tuple[str, str, Path]] = []
    for item in cfg.get("implementations", []):
        name = str(item["name"])
        if impl_filter is not None and name not in impl_filter:
            continue
        bin_name = str(item["binary_name"])
        targets.append((backend, name, out_dir / bin_name))
    return targets, runner_cfg


def select_shape_cases(repo_root: Path, shapes_arg: str, squares_arg: str) -> list[tuple[str, str, Path]]:
    cases: list[tuple[str, str, Path]] = []

    if shapes_arg.strip():
        for raw in shapes_arg.split(","):
            name = raw.strip()
            if not name:
                continue
            m_dir = resolve_path(repo_root, Path("verification/data/directed/rectangular") / name)
            cases.append((name, "rectangular", m_dir))
    else:
        for name in RECTANGULAR_CASES:
            m_dir = resolve_path(repo_root, Path("verification/data/directed/rectangular") / name)
            cases.append((name, "rectangular", m_dir))

    if squares_arg.strip():
        for raw in squares_arg.split(","):
            token = raw.strip()
            if not token:
                continue
            case_name = token if token.startswith("square_") else f"square_{token}"
            m_dir = resolve_path(repo_root, Path("verification/data/random/square") / case_name)
            cases.append((case_name, "square_ref", m_dir))

    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Pass 3 Rectangular Shape GEMM Benchmarks")
    parser.add_argument("--cpu", action="store_true", help="Run CPU implementations from cpu.yaml")
    parser.add_argument("--gpu", action="store_true", help="Run GPU implementations from gpu.yaml")
    parser.add_argument(
        "--impls",
        type=str,
        default="",
        help="Comma-separated implementation names (e.g., simd,openmp,optimized,blas,cublaslt)",
    )
    parser.add_argument(
        "--shapes",
        type=str,
        default="",
        help="Comma-separated rectangular shape names (default: all 7 rectangular datasets)",
    )
    parser.add_argument(
        "--squares",
        type=str,
        default="",
        help="Optional comma-separated square reference sizes/names (e.g., 512,1024 or square_512)",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=None,
        help="Override repeats from YAML runner config (default: YAML runner.repeats)",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=-1,
        help="Optional fixed warmup count (-1 = auto-adjust by matrix size)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="Per-run subprocess timeout in seconds",
    )
    args = parser.parse_args()

    run_cpu = args.cpu or (not args.cpu and not args.gpu)
    run_gpu = args.gpu or (not args.cpu and not args.gpu)
    impl_filter = {x.strip() for x in args.impls.split(",") if x.strip()} if args.impls else None

    targets: list[tuple[str, str, Path]] = []
    runner_configs: list[dict[str, Any]] = []

    if run_cpu:
        cpu_cfg = load_yaml_file(CPU_CONFIG_PATH)
        cpu_targets, cpu_runner = load_backend_targets(REPO_ROOT, "cpu", cpu_cfg, impl_filter)
        targets.extend(cpu_targets)
        runner_configs.append(cpu_runner)

    if run_gpu:
        gpu_cfg = load_yaml_file(GPU_CONFIG_PATH)
        gpu_targets, gpu_runner = load_backend_targets(REPO_ROOT, "gpu", gpu_cfg, impl_filter)
        targets.extend(gpu_targets)
        runner_configs.append(gpu_runner)

    if not targets:
        print("No matching implementations found in YAML configs.", file=sys.stderr)
        sys.exit(1)

    default_repeats = 5
    for r_cfg in runner_configs:
        if "repeats" in r_cfg and r_cfg["repeats"] is not None:
            default_repeats = int(r_cfg["repeats"])
            break
    repeats = args.repeats if args.repeats is not None else default_repeats

    results_rel = "benchmarks/results/raw"
    for r_cfg in runner_configs:
        if r_cfg.get("results_dir"):
            results_rel = str(r_cfg["results_dir"])
            break

    cases = select_shape_cases(REPO_ROOT, args.shapes, args.squares)
    loaded_cases: list[tuple[str, str, Path, int, int, int]] = []
    for case_name, shape_type, m_dir in cases:
        M, N, K = parse_meta_txt(m_dir / "meta.txt")
        loaded_cases.append((case_name, shape_type, m_dir, M, N, K))

    available_runs: list[tuple[str, str, Path, str, str, Path, int, int, int]] = []
    for case_name, shape_type, m_dir, M, N, K in loaded_cases:
        for backend, impl_name, bin_path in targets:
            if bin_path.exists():
                available_runs.append((backend, impl_name, bin_path, case_name, shape_type, m_dir, M, N, K))

    total_steps = len(available_runs) * repeats
    if total_steps == 0:
        print("No built binaries found on disk for the selected flags.", file=sys.stderr)
        sys.exit(1)

    out_dir = resolve_path(REPO_ROOT, results_rel)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = out_dir / f"shapes_{stamp}.csv"

    rows: list[dict[str, Any]] = []
    step_idx = 0

    for backend, impl_name, bin_path, case_name, shape_type, m_dir, M, N, K in available_runs:
        warmup = args.warmup if args.warmup >= 0 else auto_warmup(M, N, K, backend)
        flops = 2 * M * N * K

        for rep in range(1, repeats + 1):
            step_idx += 1
            dir_arg = str(m_dir) if str(m_dir).endswith("/") else f"{m_dir}/"
            cmd = [str(bin_path), dir_arg, str(M), str(N), str(K), str(warmup)]

            exit_code, combined_out, total_run_sec, timed_out = run_with_spinner(
                cmd=cmd,
                timeout_sec=args.timeout,
                step_idx=step_idx,
                total_steps=total_steps,
                backend=backend,
                impl=impl_name,
                case_name=case_name,
                M=M,
                N=N,
                K=K,
                rep=rep,
                repeats=repeats,
                warmup=warmup,
            )

            match = TIME_RE.search(combined_out)
            gemm_time_sec = float(match.group(1)) if match else None
            gflops = (flops / gemm_time_sec / 1e9) if (gemm_time_sec and gemm_time_sec > 0) else None
            passed = (not timed_out) and (exit_code == 0) and ("FAILED" not in combined_out)

            err_msg = ""
            if timed_out:
                err_msg = f"Timeout after {args.timeout}s"
            elif not passed:
                lines = [ln.strip() for ln in combined_out.splitlines() if ln.strip()]
                err_msg = lines[-1] if lines else f"Exit code {exit_code}"

            rows.append(
                {
                    "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
                    "pass": "shapes",
                    "backend": backend,
                    "impl": impl_name,
                    "case_name": case_name,
                    "shape_type": shape_type,
                    "matrix_dir": str(m_dir),
                    "M": M,
                    "N": N,
                    "K": K,
                    "flops": flops,
                    "warmup": warmup,
                    "repeat_idx": rep,
                    "gemm_time_sec": f"{gemm_time_sec:.9f}" if gemm_time_sec is not None else "",
                    "total_run_sec": f"{total_run_sec:.9f}",
                    "gflops": f"{gflops:.6f}" if gflops is not None else "",
                    "passed": int(passed),
                    "exit_code": exit_code,
                    "timed_out": int(timed_out),
                    "error_msg": err_msg,
                }
            )

    sys.stdout.write("\r" + (" " * 140) + "\r")
    sys.stdout.flush()

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    passed_count = sum(r["passed"] for r in rows)
    print(f"Completed {len(rows)} shape runs ({passed_count}/{len(rows)} passed).")
    print(f"Saved CSV: {csv_path}")


if __name__ == "__main__":
    main()