#!/usr/bin/env python3
"""Inspect and print the contents of binary matrix files."""

import argparse
import math
import struct
from pathlib import Path

import numpy as np


DTYPE_MAP: dict[str, np.dtype] = {
    "f32": np.dtype("<f4"),
    "float32": np.dtype("<f4"),
    "f64": np.dtype("<f8"),
    "float64": np.dtype("<f8"),
    "i32": np.dtype("<i4"),
    "int32": np.dtype("<i4"),
    "u32": np.dtype("<u4"),
    "uint32": np.dtype("<u4"),
    "i8": np.dtype("<i1"),
    "int8": np.dtype("<i1"),
    "u8": np.dtype("<u1"),
    "uint8": np.dtype("<u1"),
}


def _parse_int_pair(spec: str) -> tuple[int, int]:
    parts = [p.strip() for p in spec.replace("x", ",").split(",") if p.strip()]
    if len(parts) != 2:
        raise ValueError(f"Expected two integers (e.g. '4,4' or '4x4'), got: {spec!r}")
    r, c = int(parts[0]), int(parts[1])
    if r <= 0 or c <= 0:
        raise ValueError(f"Dimensions must be positive, got: {r}x{c}")
    return r, c


def read_binary_matrix(
    path: Path,
    dtype_name: str,
    shape_spec: str,
    header_mode: str,
    offset_bytes: int,
) -> tuple[np.ndarray, dict[str, int | str]]:
    if dtype_name not in DTYPE_MAP:
        raise ValueError(f"Unsupported dtype {dtype_name!r}. Choose from: {', '.join(DTYPE_MAP)}")

    dt = DTYPE_MAP[dtype_name]
    raw_bytes = path.read_bytes()
    total_bytes = len(raw_bytes)
    meta: dict[str, int | str] = {
        "file_bytes": total_bytes,
        "dtype": str(dt),
        "header_mode": header_mode,
    }

    rows: int | None = None
    cols: int | None = None
    data_offset = max(0, offset_bytes)

    if shape_spec:
        rows, cols = _parse_int_pair(shape_spec)

    if header_mode == "dims2_u32":
        if total_bytes < 8:
            raise ValueError(f"File too small ({total_bytes} bytes) for 2x uint32 header.")
        h_rows, h_cols = struct.unpack_from("<II", raw_bytes, 0)
        data_offset = max(data_offset, 8)
        rows = rows or int(h_rows)
        cols = cols or int(h_cols)
        meta["header_rows"] = int(h_rows)
        meta["header_cols"] = int(h_cols)
    elif header_mode == "dims2_i32":
        if total_bytes < 8:
            raise ValueError(f"File too small ({total_bytes} bytes) for 2x int32 header.")
        h_rows, h_cols = struct.unpack_from("<ii", raw_bytes, 0)
        data_offset = max(data_offset, 8)
        rows = rows or int(h_rows)
        cols = cols or int(h_cols)
        meta["header_rows"] = int(h_rows)
        meta["header_cols"] = int(h_cols)
    elif header_mode == "dims3_u32":
        if total_bytes < 12:
            raise ValueError(f"File too small ({total_bytes} bytes) for 3x uint32 header.")
        m_dim, n_dim, k_dim = struct.unpack_from("<III", raw_bytes, 0)
        data_offset = max(data_offset, 12)
        meta["header_M"] = int(m_dim)
        meta["header_N"] = int(n_dim)
        meta["header_K"] = int(k_dim)
        if rows is None or cols is None:
            rows, cols = int(m_dim), int(n_dim)

    payload = memoryview(raw_bytes)[data_offset:]
    elem_size = dt.itemsize
    if len(payload) % elem_size != 0:
        raise ValueError(
            f"Payload size ({len(payload)} bytes after offset {data_offset}) is not a multiple of "
            f"{dtype_name} ({elem_size} bytes)."
        )

    arr = np.frombuffer(payload, dtype=dt)
    meta["data_offset_bytes"] = data_offset
    meta["num_elements"] = int(arr.size)

    if rows is not None and cols is not None:
        expected = rows * cols
        if arr.size != expected:
            raise ValueError(
                f"Element count mismatch: got {arr.size} elements, expected {rows}x{cols} = {expected}."
            )
        mat = arr.reshape((rows, cols))
    else:
        # Try square inference if exact square integer exists; otherwise print as 1xN row vector
        root = math.isqrt(arr.size)
        if root * root == arr.size and arr.size > 0:
            mat = arr.reshape((root, root))
            meta["inferred_square"] = root
        else:
            mat = arr.reshape((1, arr.size))
            meta["inferred_1d"] = True

    meta["shape_rows"] = int(mat.shape[0])
    meta["shape_cols"] = int(mat.shape[1])
    return mat, meta


def print_stats(mat: np.ndarray, meta: dict[str, int | str]) -> None:
    print(f"=== Matrix Info: {meta} ===")
    if mat.size == 0:
        print("Matrix is empty.")
        return

    if np.issubdtype(mat.dtype, np.floating):
        finite_mask = np.isfinite(mat)
        nan_count = int(np.isnan(mat).sum())
        inf_count = int(np.isinf(mat).sum())
        if np.any(finite_mask):
            finite_vals = mat[finite_mask]
            print(
                f"min={float(finite_vals.min()):.6g}  max={float(finite_vals.max()):.6g}  "
                f"mean={float(finite_vals.mean()):.6g}  std={float(finite_vals.std()):.6g}  "
                f"l2_norm={float(np.linalg.norm(finite_vals)):.6g}"
            )
        if nan_count or inf_count:
            print(f"warnings: nan={nan_count}, inf={inf_count}")
    else:
        print(
            f"min={int(mat.min())}  max={int(mat.max())}  "
            f"mean={float(mat.mean()):.6g}  sum={int(mat.sum())}"
        )


def print_matrix_slice(
    mat: np.ndarray,
    row_start: int,
    max_rows: int,
    col_start: int,
    max_cols: int,
    precision: int,
) -> None:
    r0 = max(0, min(row_start, mat.shape[0]))
    r1 = mat.shape[0] if max_rows <= 0 else min(mat.shape[0], r0 + max_rows)
    c0 = max(0, min(col_start, mat.shape[1]))
    c1 = mat.shape[1] if max_cols <= 0 else min(mat.shape[1], c0 + max_cols)

    sub = mat[r0:r1, c0:c1]
    print(f"\n--- Slice rows [{r0}:{r1}), cols [{c0}:{c1}) of {mat.shape[0]}x{mat.shape[1]} ---")
    with np.printoptions(
        precision=precision,
        suppress=False,
        linewidth=140,
        threshold=sub.size + 1,
    ):
        print(sub)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Print contents and summary statistics of binary matrix files"
    )
    parser.add_argument("files", nargs="+", help="Path(s) to binary matrix file(s)")
    parser.add_argument(
        "--dtype",
        type=str,
        default="f32",
        choices=sorted(DTYPE_MAP.keys()),
        help="Element data type (default: f32)",
    )
    parser.add_argument(
        "--shape",
        type=str,
        default="",
        help="Explicit matrix shape as ROWSxCOLS (e.g. '128x128' or '64,256')",
    )
    parser.add_argument(
        "--header",
        type=str,
        default="none",
        choices=["none", "dims2_u32", "dims2_i32", "dims3_u32"],
        help="Optional binary header format (default: none)",
    )
    parser.add_argument(
        "--offset",
        type=int,
        default=0,
        help="Additional byte offset before matrix payload (default: 0)",
    )
    parser.add_argument(
        "--row-start",
        type=int,
        default=0,
        help="Starting row index to print (default: 0)",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=16,
        help="Maximum rows to print; use 0 for all rows (default: 16)",
    )
    parser.add_argument(
        "--col-start",
        type=int,
        default=0,
        help="Starting column index to print (default: 0)",
    )
    parser.add_argument(
        "--max-cols",
        type=int,
        default=16,
        help="Maximum columns to print; use 0 for all columns (default: 16)",
    )
    parser.add_argument(
        "--precision",
        type=int,
        default=6,
        help="Floating-point print precision (default: 6)",
    )
    parser.add_argument(
        "--no-stats",
        action="store_true",
        help="Skip summary statistics header",
    )
    args = parser.parse_args()

    for f_str in args.files:
        path = Path(f_str)
        if not path.exists():
            raise FileNotFoundError(f"Binary file not found: {path}")

        mat, meta = read_binary_matrix(
            path=path,
            dtype_name=args.dtype,
            shape_spec=args.shape,
            header_mode=args.header,
            offset_bytes=args.offset,
        )
        print(f"\nFile: {path}")
        if not args.no_stats:
            print_stats(mat, meta)
        print_matrix_slice(
            mat=mat,
            row_start=args.row_start,
            max_rows=args.max_rows,
            col_start=args.col_start,
            max_cols=args.max_cols,
            precision=args.precision,
        )


if __name__ == "__main__":
    main()