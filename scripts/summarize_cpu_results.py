#!/usr/bin/env python3
"""Recompute raw percentiles and produce the CPU benchmark comparison report."""
import argparse
import csv
import json
import math
import statistics
from pathlib import Path


def read_run(directory, require_raw=False):
    directory = Path(directory)
    manifest = json.loads((directory / "run_manifest.json").read_text(encoding="utf-8"))
    trials, summaries = {}, {}
    for line in (directory / "benchmark_stdout.txt").read_text(encoding="utf-8").splitlines():
        if not line.startswith(("TRIAL,", "SUMMARY,")):
            continue
        parts = line.split(",")
        fields = dict(item.split("=", 1) for item in parts[2:] if "=" in item)
        if parts[0] == "TRIAL":
            trials[(parts[1], int(fields["trial"]))] = fields
        else:
            summaries[parts[1]] = fields
    settings = manifest["benchmark_parameters"]
    if len(trials) != settings["trials"] * len(settings["indexes"]):
        raise ValueError(f"Missing trials: {directory}")
    for name, summary in summaries.items():
        group = [row for (index, _), row in trials.items() if index == name]
        for field in ("p50_ms", "p95_ms", "p99_ms", "serial_qps"):
            actual = statistics.median(float(row[field]) for row in group)
            if not math.isclose(actual, float(summary[field + "_median"]), rel_tol=0, abs_tol=1e-6):
                raise ValueError(f"Summary median mismatch: {name}/{field}")
        actual_recall = statistics.mean(float(row["recall10"]) for row in group)
        if not math.isclose(actual_recall, float(summary["recall10_mean"]), rel_tol=0, abs_tol=1e-6):
            raise ValueError(f"Summary recall mismatch: {name}")
    raw = directory / "query_latencies.csv"
    verified = False
    if raw.exists():
        grouped, seen = {}, set()
        with raw.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                key = (row["index"], int(row["trial"]))
                qi, value = int(row["query"]), float(row["latency_ms"])
                if key not in trials or not 0 <= qi < settings["nq"] or (key, qi) in seen:
                    raise ValueError("Invalid/duplicate raw query")
                if not math.isfinite(value) or value < 0:
                    raise ValueError("Invalid raw latency")
                seen.add((key, qi))
                grouped.setdefault(key, []).append(value)
        for key, trial in trials.items():
            values = sorted(grouped.get(key, []))
            if len(values) != settings["nq"]:
                raise ValueError("Wrong raw query count")
            mean = statistics.fmean(values)
            if (not math.isclose(mean, float(trial["mean_query_ms"]), rel_tol=0, abs_tol=1e-6) or
                    not math.isclose(1000 / mean, float(trial["serial_qps"]), rel_tol=0, abs_tol=1e-6)):
                raise ValueError(f"Mean/QPS mismatch: {directory}/{key}")
            for field, p in (("p50_ms", .50), ("p95_ms", .95), ("p99_ms", .99)):
                position = (len(values) - 1) * p
                lo, hi = math.floor(position), math.ceil(position)
                actual = values[lo] + (values[hi] - values[lo]) * (position - lo)
                if not math.isclose(actual, float(trial[field]), rel_tol=0, abs_tol=1e-6):
                    raise ValueError(f"Percentile mismatch: {directory}/{key}/{field}")
        verified = True
    if require_raw and not verified:
        raise ValueError(f"Missing raw latency evidence: {directory}")
    return {"directory": str(directory), "manifest": manifest, "summaries": summaries,
            "minimum_trial_recall": min(float(trial["recall10"]) for trial in trials.values()),
            "raw_percentiles_verified": verified}


def table(run):
    lines = ["| Index | Recall@10 | p50 ms | p95 ms | p99 ms |",
             "|---|---:|---:|---:|---:|"]
    for name, row in run["summaries"].items():
        lines.append(f"| {name} | {float(row['recall10_mean']):.5f} | " +
                     " | ".join(f"{float(row[field]):.4f}" for field in
                                ("p50_ms_median", "p95_ms_median", "p99_ms_median")) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--optimized", required=True)
    parser.add_argument("--additional", nargs="*", default=[])
    parser.add_argument("--code-only", default=None)
    parser.add_argument("--output", type=Path, default=Path("CPU_BENCHMARK_REPORT.md"))
    args = parser.parse_args()
    baseline = read_run(args.baseline)
    optimized = read_run(args.optimized, require_raw=True)
    additional = [read_run(path, require_raw=True) for path in args.additional]
    code_only = read_run(args.code_only, require_raw=True) if args.code_only else None
    for run in [optimized, *additional] + ([code_only] if code_only else []):
        if run["minimum_trial_recall"] < .95 or not run["manifest"]["success"]:
            raise ValueError(f"Unacceptable optimized result: {run['directory']}")
    old_inputs, new_inputs = baseline["manifest"]["inputs"], optimized["manifest"]["inputs"]
    if any(old_inputs[key]["sha256"] != new_inputs[key]["sha256"] for key in old_inputs):
        raise ValueError("Baseline and optimized workloads do not match")
    accepted = [optimized, *additional]
    total_queries = sum(run["manifest"]["benchmark_parameters"]["nq"] *
                        run["manifest"]["benchmark_parameters"]["trials"] *
                        len(run["manifest"]["benchmark_parameters"]["indexes"]) for run in accepted)
    total_trials = sum(run["manifest"]["benchmark_parameters"]["trials"] *
                       len(run["manifest"]["benchmark_parameters"]["indexes"]) for run in accepted)
    lines = ["# CPU benchmark results", "",
             f"All {total_trials} accepted CPU index trials satisfy recall@10 >= 0.95, covering {total_queries:,} timed searches. GPU/CUDA files and legacy GPU routines are unchanged; see `results/source_audit/audit.json`.", "",
             "## Original implementation", "", table(baseline), "",
             f"Evidence: `{baseline['directory']}`. Minimum trial recall: {baseline['minimum_trial_recall']:.5f}.", "",
             "The original HNSW does not meet the recall requirement. Its latency is reported transparently and is not a quality-matched baseline.", "",
             "## Final calibrated implementation", "", table(optimized), "",
             f"Evidence: `{optimized['directory']}`. Minimum trial recall: {optimized['minimum_trial_recall']:.5f}. Raw query percentiles independently recomputed and verified.", "",
             "Main workload: 100,000 normalized FP32 base vectors, 128 dimensions, 2,000 held-out queries, exact FAISS top-10 ground truth, three independently rebuilt index trials and 200 warmup queries per trial. Summary percentiles are medians of trial percentiles. Repository storage/scoring uses FP16 vectors.", "",
             "Baseline IVF settings: nlist=256, nprobe=64, minimum scan fraction=0.85. Calibrated IVF settings: nlist=256, nprobe=8, minimum scan fraction=0.05. HNSW M=16, efConstruction=100 and efSearch=128 are unchanged; its construction algorithm changes. PQ training and shortlist budgets are unchanged. The 5% profile was selected with 500 separately seeded calibration queries sharing the same base corpus, not the 2,000 evaluation queries.", "",
             "### Latency ratios", "", "| Index | p50 speedup | p95 speedup | p99 speedup |", "|---|---:|---:|---:|"]
    for name, row in optimized["summaries"].items():
        old = baseline["summaries"][name]
        lines.append(f"| {name} | " + " | ".join(f"{float(old[field])/float(row[field]):.2f}x"
                     for field in ("p50_ms_median", "p95_ms_median", "p99_ms_median")) + " |")
    if code_only:
        lines += ["", "## Code changes with original IVF settings", "", table(code_only), "",
                  f"Evidence: `{code_only['directory']}`. This separates code improvements from the larger gain obtained by reducing the calibrated scan budget."]
    for run in additional:
        settings = run["manifest"]["benchmark_parameters"]
        distribution = run["manifest"]["dataset_generator_manifest"]["parameters"]["distribution"]
        lines += ["", f"## Validation: {distribution}, N={settings['n']}, D={settings['d']}, queries={settings['nq']}", "",
                  table(run), "", f"Evidence: `{run['directory']}`. Minimum trial recall: {run['minimum_trial_recall']:.5f}. All raw percentiles verified.",
                  f"Settings: nlist={settings['nlist']}, nprobe={settings['nprobe']}, "
                  f"HNSW efSearch={run['manifest']['environment'].get('MSE_HNSW_EF_SEARCH', '128')}, "
                  f"IVF minimum scan fraction={run['manifest']['environment'].get('MSE_IVF_SCAN_FRACTION', '0.85')}."]
    lines += ["", "## Rejected profiles retained as evidence", "",
              "Uniform data at HNSW efSearch=128 failed at recall 0.8218. Independent uniform calibration (500 queries, query seed 79) also rejected efSearch=256 at 0.9494; efSearch=384 achieved 0.9814 and was chosen for the held-out rerun. These failures remain in the logs and are excluded from accepted final results. A single search breadth does not meet the recall target on every distribution."]
    lines += ["", "## Changes and reproduction", "",
              "See `CPU_OPTIMIZATION.md` for source changes, exact generation/build/run commands, runtime profile settings, and snapshot compatibility. Native and portable CPU regression tests cover scalar/SIMD scoring, PQ scan tails, concurrent Flat workers, sparse IDs, tombstones, duplicate membership and snapshot reloads. SQ8 is a quantizer utility rather than a searchable ANN index; BM25/hybrid engine functionality is covered by smoke tests.", "",
              "## Interpretation", "",
              "Measurements were collected on Windows with an Intel Core Ultra 5 125H, GCC 14.2.0 Release (-O3, native SIMD), CUDA disabled, and Balanced power mode. Flat uses up to eight internal participants; other index query loops are serial. No CPU affinity or exclusive-machine isolation was imposed. Scheduling, thermal state and other activity can change tail latency; inspect per-trial values and raw records rather than treating small differences as universal speedups.", "",
              "The initial exploratory benchmark was collected while development continued. The clean reference repeat and the final validation sequence were run without concurrent compilation or another benchmark. The frozen original executable is identified by SHA-256 and its source archive; optimized executables have their own hashes. Calibration/ablation runs remain separate from final results.", "",
              "Recall compliance applies to the evaluated workloads. It does not guarantee recall on unseen embeddings. Conservative IVF defaults remain 0.85 for uncalibrated data. Rebuild HNSW indexes to obtain the improved graph; loading a legacy snapshot retains its original edges. The results do not measure embedding generation, crawling, hybrid relevance, serving throughput under concurrency, GPU behavior or million-row/4,096-dimensional production scale.", ""]
    args.output.write_text("\n".join(lines), encoding="utf-8")
    machine = {"baseline": baseline, "optimized": optimized, "additional": additional, "code_only": code_only}
    args.output.with_suffix(".json").write_text(json.dumps(machine, indent=2) + "\n", encoding="utf-8")
    print(f"Verified and wrote {args.output}")


if __name__ == "__main__":
    main()
