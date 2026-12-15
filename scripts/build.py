#!/usr/bin/env python3
"""Build script for CPU and GPU GEMM implementations based on YAML config(s)."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import yaml

DEFAULT_CONFIGS = {
    "cpu": "benchmarks/configs/cpu.yaml",
    "gpu": "benchmarks/configs/gpu.yaml",
}


def load_config(config_path: Path) -> dict:
    if not config_path.exists():
        print(f"[-] Configuration file not found: {config_path}", file=sys.stderr)
        sys.exit(1)
    with open(config_path, "r") as f:
        return yaml.safe_load(f) or {}


def resolve_path(base: Path, raw_path: str) -> Path:
    p = Path(raw_path)
    return p if p.is_absolute() else (base / p).resolve()


def build_from_config(
    label: str,
    config_path: Path,
    project_root: Path,
    target_names: set[str] | None,
    verbose: bool = False,
) -> list[dict]:
    config = load_config(config_path)

    build_settings = config.get("build_settings", {})
    compiler = build_settings.get("compiler", "nvcc" if label == "gpu" else "g++")
    std = build_settings.get("std", "-std=c++17")
    opt_level = build_settings.get("default_opt_level", "-O3")
    common_flags = build_settings.get("common_flags", [])
    include_dirs = [resolve_path(project_root, d) for d in build_settings.get("include_dirs", [])]

    default_out = "bin/gpu" if label == "gpu" else "bin/cpu"
    out_dir = resolve_path(project_root, build_settings.get("output_dir", default_out))
    out_dir.mkdir(parents=True, exist_ok=True)

    implementations = [
        impl for impl in config.get("implementations", [])
        if target_names is None or impl.get("name") in target_names
    ]

    print("=" * 80)
    print(f"[{label.upper()}] Config: {config_path}")
    print(f"[{label.upper()}] Compiler: {compiler} | Output: {out_dir}")
    print("=" * 80)

    if not implementations:
        print(f"    [WARN] No matching implementations found in {config_path.name}.")
        return []

    records = []

    for impl in implementations:
        name = impl.get("name", "<unnamed>")
        binary_name = impl.get("binary_name", f"gemm_{name}")
        binary_path = out_dir / binary_name

        sources = [resolve_path(project_root, src) for src in impl.get("sources", [])]
        impl_flags = impl.get("flags", [])
        impl_libs = impl.get("libraries", [])

        missing_sources = [str(s) for s in sources if not s.exists()]
        if not sources or missing_sources:
            reason = (
                "no source files specified"
                if not sources
                else f"missing source(s): {', '.join(missing_sources)}"
            )
            print(f"[NOT BUILT] {name:<14} -> {binary_name} ({reason})")
            records.append({
                "device": label,
                "name": name,
                "binary": str(binary_path),
                "built": False,
                "reason": reason,
            })
            continue

        cmd = [compiler, std, opt_level, *common_flags]
        for inc in include_dirs:
            cmd.append(f"-I{inc}")
        cmd.extend(str(src) for src in sources)
        cmd.extend(impl_flags)
        cmd.extend(impl_libs)
        cmd.extend(["-o", str(binary_path)])

        if verbose:
            print(f"    cmd: {' '.join(cmd)}")

        try:
            subprocess.run(cmd, capture_output=True, text=True, check=True, cwd=project_root)
            print(f"[BUILT    ] {name:<14} -> {binary_path}")
            records.append({
                "device": label,
                "name": name,
                "binary": str(binary_path),
                "built": True,
                "reason": "",
            })
        except FileNotFoundError:
            reason = f"compiler '{compiler}' not found in PATH"
            print(f"[NOT BUILT] {name:<14} -> {binary_name} ({reason})")
            records.append({
                "device": label,
                "name": name,
                "binary": str(binary_path),
                "built": False,
                "reason": reason,
            })
        except subprocess.CalledProcessError as e:
            err_lines = [line.strip() for line in (e.stderr or "").splitlines() if line.strip()]
            summary_err = err_lines[-1] if err_lines else f"exit code {e.returncode}"
            print(f"[NOT BUILT] {name:<14} -> {binary_name} ({summary_err})")
            if e.stderr:
                print(e.stderr.rstrip(), file=sys.stderr)
            records.append({
                "device": label,
                "name": name,
                "binary": str(binary_path),
                "built": False,
                "reason": summary_err,
            })

    return records


def main():
    parser = argparse.ArgumentParser(
        description="Build script for CPU and GPU GEMM implementations based on config file(s)"
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "gpu", "all"],
        default=None,
        help="Target device config(s) to build: cpu, gpu, or all (overrides --config default)",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Explicit path to a YAML config file (default: benchmarks/configs/cpu.yaml)",
    )
    parser.add_argument(
        "--targets",
        nargs="+",
        help="Specific implementations to build (e.g., naive blas cuda_naive cublaslt)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print full compiler invocations",
    )
    args = parser.parse_args()

    # Since the script is in scripts/, the project root is one level up
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent

    target_names = set(args.targets) if args.targets else None
    jobs: list[tuple[str, Path]] = []

    if args.device == "all":
        for dev in ("cpu", "gpu"):
            cfg = project_root / DEFAULT_CONFIGS[dev]
            if cfg.exists():
                jobs.append((dev, cfg))
            else:
                print(f"[WARN] Skipping '{dev}': default config not found at {cfg}")
    elif args.device in ("cpu", "gpu"):
        cfg_raw = args.config or DEFAULT_CONFIGS[args.device]
        jobs.append((args.device, resolve_path(project_root, cfg_raw)))
    else:
        cfg_raw = args.config or DEFAULT_CONFIGS["cpu"]
        cfg_path = resolve_path(project_root, cfg_raw)
        inferred_label = "gpu" if "gpu" in cfg_path.stem.lower() else "cpu"
        jobs.append((inferred_label, cfg_path))

    all_records: list[dict] = []
    for label, cfg_path in jobs:
        all_records.extend(
            build_from_config(label, cfg_path, project_root, target_names, verbose=args.verbose)
        )

    built_items = [r for r in all_records if r["built"]]
    not_built_items = [r for r in all_records if not r["built"]]

    print("\n" + "=" * 80)
    print("BUILD SUMMARY")
    print("=" * 80)
    for r in all_records:
        status = "BUILT" if r["built"] else "NOT BUILT"
        extra = f" — {r['reason']}" if r["reason"] else ""
        print(f"  [{status:<9}] ({r['device'].upper()}) {r['name']}{extra}")
    print("-" * 80)
    print(f"Total: {len(all_records)} | Built: {len(built_items)} | Not built: {len(not_built_items)}")

    if not_built_items:
        sys.exit(1)


if __name__ == "__main__":
    main()