#!/usr/bin/env python3
"""Generate deterministic raw input files for the MSE ANN benchmark.

The generator intentionally mirrors the project's Colab workload recipe:
NumPy default_rng, clustered normalized FP32 vectors, and exact FAISS inner-
product top-10 ground truth. It writes data files and a hash-bearing manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def generate(n: int, d: int, nq: int, k: int, seed: int,
             distribution: str = "clustered", query_seed: int | None = None):
    try:
        import faiss
        import numpy as np
    except ImportError as exc:
        print(
            "Missing benchmark-data dependency. Install with:\n"
            "  python -m pip install -r scripts/benchmark_requirements.txt",
            file=sys.stderr,
        )
        raise SystemExit(2) from exc

    if min(n, d, nq, k) <= 0 or k > n:
        raise ValueError("N, D, NQ and K must be positive, and K must not exceed N.")

    rng = np.random.default_rng(seed)
    cluster_count = max(50, n // 400)
    centroids = rng.standard_normal((cluster_count, d)).astype("float32")

    def make_vectors(count: int):
        if distribution == "uniform":
            vectors = rng.standard_normal((count, d)).astype("float32")
        else:
            assignments = rng.integers(0, cluster_count, count)
            vectors = centroids[assignments] + 0.6 * rng.standard_normal((count, d)).astype("float32")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        vectors /= np.maximum(norms, 1e-12)
        return vectors.astype("float32")

    base = make_vectors(n)
    if query_seed is not None:
        rng = np.random.default_rng(query_seed)
    queries = make_vectors(nq)
    exact = faiss.IndexFlatIP(d)
    exact.add(base)
    _, ground_truth = exact.search(queries, k)
    return base, queries, ground_truth.astype("int32"), np.__version__, getattr(faiss, "__version__", "unknown")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=100_000, help="number of base vectors (default: 100000)")
    parser.add_argument("--d", type=int, default=128, help="vector dimension (default: 128)")
    parser.add_argument("--nq", type=int, default=200, help="number of queries (default: 200)")
    parser.add_argument("--k", type=int, default=10, help="ground-truth neighbors per query (MSE benchmark requires 10)")
    parser.add_argument("--seed", type=int, default=1, help="NumPy Generator seed (default: 1)")
    parser.add_argument("--distribution", choices=("clustered", "uniform"), default="clustered")
    parser.add_argument("--query-seed", type=int, default=None,
                        help="independent query seed for a disjoint calibration set; base stays unchanged")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/benchmark_100k"),
        help="directory for binary files and data_manifest.json",
    )
    args = parser.parse_args()
    if args.k != 10:
        parser.error("The current MSE ann_benchmark uses fixed K=10; pass --k 10.")

    try:
        base, queries, ground_truth, numpy_version, faiss_version = generate(
            args.n, args.d, args.nq, args.k, args.seed, args.distribution, args.query_seed
        )
    except ValueError as exc:
        parser.error(str(exc))

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    base_path = output_dir / f"base_{args.n}.f32"
    queries_path = output_dir / f"queries_{args.n}.f32"
    gt_path = output_dir / f"ground_truth_{args.n}.i32"

    # On the project's Linux/Windows x86 benchmark targets, native float32 and
    # int32 are little-endian. Reject a big-endian host rather than silently
    # emitting binary files with an unsupported byte order.
    import sys as _sys
    if _sys.byteorder != "little":
        raise SystemExit("This raw-file benchmark currently requires a little-endian host.")

    base.tofile(base_path)
    queries.tofile(queries_path)
    ground_truth.tofile(gt_path)
    files = {"base": base_path, "queries": queries_path, "ground_truth": gt_path}
    manifest = {
        "format_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "generator": "scripts/generate_ann_benchmark_data.py",
        "recipe": f"{args.distribution}; NumPy default_rng; normalized FP32 vectors; FAISS IndexFlatIP ground truth",
        "parameters": {"n": args.n, "d": args.d, "nq": args.nq, "k": args.k, "seed": args.seed,
                       "cluster_count": max(50, args.n // 400), "noise_sigma": 0.6,
                       "distribution": args.distribution, "query_seed": args.query_seed},
        "versions": {"python": _sys.version.split()[0], "numpy": numpy_version, "faiss": faiss_version},
        "binary_format": {"base": "row-major float32, little-endian", "queries": "row-major float32, little-endian",
                          "ground_truth": "row-major signed int32, little-endian, zero-based IDs"},
        "files": {
            name: {"path": path.name, "size_bytes": path.stat().st_size, "sha256": sha256_file(path)}
            for name, path in files.items()
        },
    }
    manifest_path = output_dir / "data_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"Generated {args.n} x {args.d} base vectors, {args.nq} queries, K={args.k}, seed={args.seed}.")
    print(f"BASE={base_path}")
    print(f"QUERIES={queries_path}")
    print(f"GROUND_TRUTH={gt_path}")
    print(f"MANIFEST={manifest_path}")
    print(f"SHA256 base={manifest['files']['base']['sha256']}")
    print(f"SHA256 queries={manifest['files']['queries']['sha256']}")
    print(f"SHA256 ground_truth={manifest['files']['ground_truth']['sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
