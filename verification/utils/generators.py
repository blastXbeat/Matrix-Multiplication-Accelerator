import os
import yaml
import numpy as np

def generate_and_save(M: int, N: int, K: int, target_dir: str):
    os.makedirs(target_dir, exist_ok=True)
    
    A = np.random.uniform(-1.0, 1.0, (M, K)).astype(np.float64)
    B = np.random.uniform(-1.0, 1.0, (K, N)).astype(np.float64)
    C_ref = np.matmul(A, B)

    A.tofile(os.path.join(target_dir, "A.bin"))
    B.tofile(os.path.join(target_dir, "B.bin"))
    C_ref.tofile(os.path.join(target_dir, "C_ref.bin"))

    with open(os.path.join(target_dir, "meta.txt"), "w") as f:
        f.write(f"{M} {N} {K}\n")

def process_yaml(yaml_path: str, output_base: str):
    with open(yaml_path, "r") as f:
        data = yaml.safe_load(f)

    if "cases" in data:
        for case in data["cases"]:
            name = case["name"]
            M, N, K = case["M"], case["N"], case["K"]
            print(f"Generating {name} ({M}x{K} * {K}x{N})...")
            generate_and_save(M, N, K, os.path.join(output_base, name))

if __name__ == "__main__":
    # Generate for directed rectangular stress tests
    process_yaml("benchmarks/datasets/rectangular.yaml", "verification/data/directed/rectangular")
    
    # Generate for square datasets
    process_yaml("benchmarks/datasets/square.yaml", "verification/data/random/square")