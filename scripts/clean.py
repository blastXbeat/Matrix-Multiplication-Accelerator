#!/usr/bin/env python3
"""Clean script for compiled CPU and GPU GEMM binaries based on YAML config(s)."""

import argparse
import shutil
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


def clean_from_config(
    label: str,
    config_path: Path,
    project_root: Path,
    target_names: set[str] | None,
    remove_all: bool = False,
) -> dict:
    config = load_config(config_path)

    build_settings = config.get("build_settings", {})
    default_out = "bin/gpu" if label == "gpu" else "bin/cpu"
    out_dir = resolve_path(project_root, build_settings.get("output_dir", default_out))

    print("=" * 80)
    print(f"[{label.upper()}] Config: {config_path} | Output: {out_dir}")
    print("=" * 80)

    removed_count = 0
    missing_count = 0

    if remove_all and target_names is None:
        if out_dir.exists():
            shutil.rmtree(out_dir)
            print(f"[REMOVED  ] Entire output directory: {out_dir}")
            removed_count += 1
        else:
            print(f"[ABSENT   ] Output directory already clean: {out_dir}")
        return {
            "device": label,
            "removed": removed_count,
            "missing": missing_count,
            "dir_removed": not out_dir.exists(),
        }

    implementations = [
        impl for impl in config.get("implementations", [])
        if target_names is None or impl.get("name") in target_names
    ]

    if not implementations:
        print(f"    [WARN] No matching implementations found in {config_path.name}.")
    else:
        for impl in implementations:
            name = impl.get("name", "<unnamed>")
            binary_name = impl.get("binary_name", f"gemm_{name}")
            binary_path = out_dir / binary_name

            if binary_path.exists() or binary_path.is_symlink():
                binary_path.unlink()
                print(f"[REMOVED  ] {name:<14} -> {binary_path}")
                removed_count += 1
            else:
                print(f"[ABSENT   ] {name:<14} -> {binary_path} (already clean)")
                missing_count += 1

    if out_dir.exists() and not any(out_dir.iterdir()):
        out_dir.rmdir()
        print(f"[REMOVED  ] Empty directory: {out_dir}")

    return {
        "device": label,
        "removed": removed_count,
        "missing": missing_count,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Clean compiled CPU and GPU GEMM binaries based on config file(s)"
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "gpu", "all"],
        default=None,
        help="Target device config(s) to clean: cpu, gpu, or all",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Explicit path to a YAML config file (default: benchmarks/configs/cpu.yaml)",
    )
    parser.add_argument(
        "--targets",
        nargs="+",
        help="Specific implementations to clean (e.g., naive blas cuda_naive cublaslt)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Remove the entire output directory (when --targets is not specified)",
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

    summaries = [
        clean_from_config(label, cfg_path, project_root, target_names, remove_all=args.all)
        for label, cfg_path in jobs
    ]

    total_removed = sum(s["removed"] for s in summaries)
    total_missing = sum(s["missing"] for s in summaries)

    print("\n" + "=" * 80)
    print("CLEAN SUMMARY")
    print("=" * 80)
    for s in summaries:
        print(
            f"  [{s['device'].upper()}] Removed: {s['removed']} | Already absent: {s['missing']}"
        )
    print("-" * 80)
    print(f"Total removed: {total_removed} | Total already absent: {total_missing}")


if __name__ == "__main__":
    main()