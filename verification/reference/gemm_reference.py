import numpy as np


def gemm_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """
    Golden reference implementation for matrix multiplication.

    Computes:
        C = A @ B
    """

    if A.ndim != 2 or B.ndim != 2:
        raise ValueError("Both A and B must be 2-dimensional matrices.")

    if A.shape[1] != B.shape[0]:
        raise ValueError(
            f"Incompatible matrix dimensions: {A.shape} and {B.shape}"
        )

    return A @ B


if __name__ == "__main__":

    A = np.array([
        [1.0, 2.0, 3.0],
        [4.0, 5.0, 6.0]
    ])

    B = np.array([
        [7.0, 8.0],
        [9.0, 10.0],
        [11.0, 12.0]
    ])

    C = gemm_matrix(A, B)

    print("A:")
    print(A)

    print("\nB:")
    print(B)

    print("\nGolden Result C:")
    print(C)