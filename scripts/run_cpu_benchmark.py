#!/usr/bin/env python3
"""Run the file-backed MSE ANN benchmark and save a reproducibility manifest.

This wrapper does not build the project or alter any CUDA/GPU source. Configure
and build the desired CMake target first, then point this script at the binary.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shlex
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_cmake_cache(path: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    if not path.exists():
        return result
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("//") or line.startswith("#") or "=" not in line or ":" not in line:
            continue
        lhs, value = line.split("=", 1)
        key = lhs.split(":", 1)[0]
        result[key] = value
    return result


def cpu_model() -> str:
    if sys.platform == "win32":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                               r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    if sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/cpuinfo").read_text(errors="replace").splitlines():
                if line.lower().startswith(("model name", "hardware")):
                    return line.split(":", 1)[-1].strip()
        except OSError:
            pass
    return platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER", "unknown")


def representative_compile_commands(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    try:
        entries = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    wanted = {"ann_benchmark.cpp", "vector_repository.cpp", "hnsw_index.cpp", "ivf_pq_index.cpp", "ivf_index.cpp", "flat_index.cpp"}
    found: dict[str, str] = {}
    for entry in entries:
        name = Path(entry.get("file", "")).name
        if name in wanted:
            command = entry.get("command")
            if not command and entry.get("arguments"):
                command = shlex.join(entry["arguments"])
            found[name] = command or "unavailable"
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=Path("build-cpu-release"))
    parser.add_argument("--exe", type=Path, help="override ann_benchmark path")
    parser.add_argument("--base", type=Path, required=True, help="raw row-major FP32 base file")
    parser.add_argument("--queries", type=Path, required=True, help="raw row-major FP32 query file")
    parser.add_argument("--ground-truth", type=Path, required=True, help="raw row-major int32 top-10 IDs")
    parser.add_argument("--n", type=int, default=100_000)
    parser.add_argument("--d", type=int, default=128)
    parser.add_argument("--nq", type=int, default=200)
    parser.add_argument("--nlist", type=int, default=256)
    parser.add_argument("--nprobe", type=int, default=16)
    parser.add_argument("--indexes", default="flat,hnsw,ivfflat,flatpq,ivfpq")
    parser.add_argument("--trials", type=int, default=3, help="independent index-build/search trials (default: 3)")
    parser.add_argument("--warmup-queries", type=int, default=None, help="unmeasured queries before each trial (default: all NQ queries once); 0 disables explicit query warm-up")
    parser.add_argument("--timeout-seconds", type=int, default=7200)
    parser.add_argument("--output-root", type=Path, default=Path("results/cpu_benchmarks"))
    parser.add_argument("--min-recall", type=float, default=0.95,
                        help="fail if any trial falls below this recall@10 (default: 0.95)")
    parser.add_argument("--source-archive", type=Path,
                        help="source provenance for a preserved baseline binary built before working-tree edits")
    args = parser.parse_args()
    if not 0.0 <= args.min_recall <= 1.0:
        parser.error("--min-recall must be in [0, 1].")

    if min(args.n, args.d, args.nq, args.nlist, args.nprobe, args.trials, args.timeout_seconds) <= 0:
        parser.error("N, D, NQ, NLIST, NPROBE, trials and timeout must be positive.")
    warmup_queries = args.nq if args.warmup_queries is None else args.warmup_queries
    if warmup_queries < 0:
        parser.error("--warmup-queries cannot be negative.")
    if args.nprobe > args.nlist:
        parser.error("--nprobe must not exceed --nlist.")
    if args.nq <= 0:
        parser.error("--nq must be positive.")

    script_path = Path(__file__).resolve()
    project_root = script_path.parent.parent
    build_dir = args.build_dir if args.build_dir.is_absolute() else (project_root / args.build_dir)
    executable = args.exe if args.exe else build_dir / ("ann_benchmark.exe" if os.name == "nt" else "ann_benchmark")
    if not executable.is_absolute():
        executable = project_root / executable
    if not executable.exists():
        parser.error(f"Benchmark executable not found: {executable}. Build ann_benchmark first.")

    def resolve_input(path: Path, label: str) -> Path:
        resolved = path if path.is_absolute() else project_root / path
        if not resolved.is_file():
            parser.error(f"{label} file not found: {resolved}")
        return resolved.resolve()

    base = resolve_input(args.base, "Base")
    queries = resolve_input(args.queries, "Queries")
    ground_truth = resolve_input(args.ground_truth, "Ground-truth")
    expected_bytes = {
        "base": args.n * args.d * 4,
        "queries": args.nq * args.d * 4,
        "ground_truth": args.nq * 10 * 4,
    }
    actual_paths = {"base": base, "queries": queries, "ground_truth": ground_truth}
    for name, path in actual_paths.items():
        if path.stat().st_size != expected_bytes[name]:
            parser.error(f"{name} file size mismatch: expected {expected_bytes[name]} bytes, found {path.stat().st_size} ({path})")

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = args.output_root if args.output_root.is_absolute() else project_root / args.output_root
    output_dir = output_dir / f"run_{timestamp}"
    suffix = 1
    base_output_dir = output_dir
    while output_dir.exists():
        output_dir = base_output_dir.with_name(f"{base_output_dir.name}_{suffix}")
        suffix += 1
    output_dir.mkdir(parents=True, exist_ok=False)

    cache = parse_cmake_cache(build_dir / "CMakeCache.txt")
    cmake_version = "unknown"
    try:
        cmake_version = subprocess.run(["cmake", "--version"], capture_output=True, text=True, check=False).stdout.splitlines()[0]
    except (OSError, IndexError):
        pass

    environment = os.environ.copy()
    environment.update({
        "MSE_WHICH": args.indexes,
        "NLIST": str(args.nlist),
        "NPROBE": str(args.nprobe),
        "MSE_TRIALS": str(args.trials),
        "MSE_WARMUP_QUERIES": str(warmup_queries),
        "MSE_LATENCIES_FILE": str(output_dir / "query_latencies.csv"),
    })
    executable_sha256 = sha256_file(executable)
    source_paths = [project_root / "CMakeLists.txt"]
    for directory in ("src", "include", "benchmarks", "tests", "scripts", "cmake"):
        source_paths.extend(path for path in (project_root / directory).rglob("*")
                            if path.is_file() and path.suffix in {".cpp", ".hpp", ".h", ".cu", ".py", ".in"})
    source_hashes = {path.relative_to(project_root).as_posix(): sha256_file(path)
                     for path in sorted(source_paths)}
    source_archive = None
    if args.source_archive:
        with zipfile.ZipFile(args.source_archive) as archive:
            cmake_name = next(name for name in archive.namelist() if name.endswith("CMakeLists.txt"))
            prefix = cmake_name[:-len("CMakeLists.txt")]
            source_hashes = {name[len(prefix):]: hashlib.sha256(archive.read(name)).hexdigest()
                             for name in archive.namelist() if name.startswith(prefix) and
                             not name.endswith("/") and Path(name).suffix in
                             {".cpp", ".hpp", ".h", ".cu", ".py", ".in", ".txt"}}
        source_archive = {"path": str(args.source_archive), "sha256": sha256_file(args.source_archive)}
    command = [str(executable), str(base), str(queries), str(ground_truth), str(args.n), str(args.d), str(args.nq)]
    started = datetime.now(timezone.utc).isoformat()
    timed_out = False
    try:
        print(f"Running benchmark; live logs: {output_dir}", flush=True)
        with (output_dir / "benchmark_stdout.txt").open("w", encoding="utf-8") as out, \
             (output_dir / "benchmark_stderr.txt").open("w", encoding="utf-8") as err:
            completed = subprocess.run(
                command, cwd=project_root, env=environment, stdout=out, stderr=err,
                timeout=args.timeout_seconds, check=False,
            )
        return_code = completed.returncode
        stdout = (output_dir / "benchmark_stdout.txt").read_text(encoding="utf-8")
        stderr = (output_dir / "benchmark_stderr.txt").read_text(encoding="utf-8")
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        return_code = 124
        stdout = (output_dir / "benchmark_stdout.txt").read_text(encoding="utf-8")
        stderr = (output_dir / "benchmark_stderr.txt").read_text(encoding="utf-8")
        stderr += f"\nBenchmark exceeded timeout of {args.timeout_seconds} seconds.\n"
    finished = datetime.now(timezone.utc).isoformat()

    trial_recalls = []
    measured_indexes = set()
    for line in stdout.splitlines():
        if not line.startswith("TRIAL,"):
            continue
        parts = line.split(",")
        fields = dict(item.split("=", 1) for item in parts[2:] if "=" in item)
        trial_recalls.append(float(fields["recall10"]))
        measured_indexes.add(parts[1])
    recall_passed = (len(trial_recalls) == args.trials * len(args.indexes.split(",")) and
                     len(measured_indexes) == len(args.indexes.split(",")) and
                     all(value >= args.min_recall for value in trial_recalls))
    if return_code == 0 and not recall_passed:
        return_code = 5
        stderr += f"\nRecall gate failed: every requested trial must have recall@10 >= {args.min_recall}.\n"

    (output_dir / "benchmark_stdout.txt").write_text(stdout, encoding="utf-8")
    (output_dir / "benchmark_stderr.txt").write_text(stderr, encoding="utf-8")
    dataset_manifest_path = base.parent / "data_manifest.json"
    dataset_manifest = None
    if dataset_manifest_path.is_file():
        try:
            dataset_manifest = json.loads(dataset_manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            dataset_manifest = {"path": str(dataset_manifest_path), "warning": "Could not parse data_manifest.json"}
    manifest = {
        "schema_version": 1,
        "started_at_utc": started,
        "finished_at_utc": finished,
        "exit_code": return_code,
        "timed_out": timed_out,
        "success": return_code == 0 and not timed_out,
        "recall_gate": {"minimum": args.min_recall, "passed": recall_passed,
                        "trial_recalls": trial_recalls},
        "executable_sha256": executable_sha256,
        "declared_binary_source_sha256": source_hashes,
        "source_archive": source_archive,
        "environment": {key: value for key, value in environment.items()
                        if key.startswith("MSE_") or key in ("NLIST", "NPROBE", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
        "command": command,
        "working_directory": str(project_root),
        "benchmark_parameters": {
            "n": args.n, "d": args.d, "nq": args.nq, "k": 10,
            "nlist": args.nlist, "nprobe": args.nprobe, "indexes": args.indexes.split(","),
            "trials": args.trials, "warmup_queries_per_trial": min(warmup_queries, args.nq),
            "warmup_policy": "first queries in deterministic order, separately before each trial",
            "query_timing": "search call only; query-vector construction and recall calculation excluded",
            "candidate_coverage_diagnostic": "separate pass after all timed queries per trial",
            "index_build_timing": "index training or graph build only; repository loading excluded",
            "flat_build_time": "not applicable: Flat has no separate index-construction phase",
        },
        "inputs": {
            name: {"path": str(path), "size_bytes": path.stat().st_size, "sha256": sha256_file(path)}
            for name, path in actual_paths.items()
        },
        "dataset_generator_manifest": dataset_manifest,
        "host": {
            "platform": platform.platform(), "system": platform.system(), "release": platform.release(),
            "machine": platform.machine(), "processor": platform.processor(), "cpu_model": cpu_model(),
            "logical_cpu_count": os.cpu_count(), "python": sys.version.split()[0],
            "cmake_version": cmake_version,
        },
        "cmake_cache": {
            key: cache.get(key) for key in (
                "CMAKE_BUILD_TYPE", "CMAKE_GENERATOR", "CMAKE_CXX_COMPILER", "CMAKE_CXX_COMPILER_ID",
                "CMAKE_CXX_COMPILER_VERSION", "CMAKE_CXX_FLAGS", "CMAKE_CXX_FLAGS_RELEASE",
                "CMAKE_CXX_FLAGS_RELWITHDEBINFO", "CMAKE_CXX_FLAGS_DEBUG", "ENABLE_CUDA", "ENABLE_NATIVE_SIMD",
            ) if key in cache
        },
        "representative_compile_commands": representative_compile_commands(build_dir / "compile_commands.json"),
        "benchmark_stdout_file": "benchmark_stdout.txt",
        "benchmark_stderr_file": "benchmark_stderr.txt",
        "stdout": stdout,
        "stderr": stderr,
    }
    (output_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(stdout, end="")
    if stderr:
        print(stderr, file=sys.stderr, end="")
    print(f"\nReproducibility record: {output_dir / 'run_manifest.json'}")
    print(f"Benchmark exit code: {return_code}")
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
