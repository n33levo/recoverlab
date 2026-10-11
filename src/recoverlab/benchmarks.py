"""Isolated compact-row gather measurements against a row-slice reference."""

import time
from pathlib import Path

import numpy as np
import pyarrow as pa
from datasets import load_from_disk

from .experiment import provenance, write_json


def benchmark_replay(dataset_path, output, *, rounds=40, batch_size=128, seed=31, columns=None):
    if type(rounds) is not int or rounds < 2 or type(batch_size) is not int or batch_size < 1:
        raise ValueError("Need at least two rounds and a positive integer batch size")
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    dataset = load_from_disk(str(dataset_path))
    if not len(dataset):
        raise ValueError("Cannot benchmark an empty dataset")
    if dataset._indices is not None:
        raise ValueError("Benchmark expects a physical replay table without a logical index")
    if columns is not None:
        dataset = dataset.select_columns(columns)
    table = dataset.data

    def reference(indices):
        batches = np.searchsorted(table._offsets, indices, side="right") - 1
        return pa.Table.from_batches(
            [
                table._batches[b].slice(int(i - table._offsets[b]), 1)
                for b, i in zip(batches, indices, strict=True)
            ],
            schema=table.schema,
        )

    rng = np.random.default_rng(seed)
    operations = {"patched_gather": table.fast_gather, "row_slice_reference": reference}
    times = {name: [] for name in operations}
    total_times = {name: [] for name in operations}
    batches = {name: [] for name in operations}
    for round_index in range(rounds + 2):
        indices = rng.integers(0, len(dataset), size=batch_size)
        order = list(operations) if round_index % 2 == 0 else list(reversed(operations))
        results = {}
        for name in order:
            started = time.perf_counter()
            results[name] = operations[name](indices)
            elapsed = (time.perf_counter() - started) * 1000
            results[name].to_pydict()
            total = (time.perf_counter() - started) * 1000
            if round_index >= 2:
                times[name].append(elapsed)
                total_times[name].append(total)
                batches[name].append(len(results[name].to_batches()))
        if not results["patched_gather"].equals(results["row_slice_reference"]):
            raise AssertionError("Gather output differs from ordered row-slice reference")
    metrics = {
        name: {
            "median_ms": float(np.median(values)),
            "p95_ms": float(np.quantile(values, 0.95)),
            "median_batches": float(np.median(batches[name])),
            "samples_ms": values,
            "median_read_and_format_ms": float(np.median(total_times[name])),
            "read_and_format_samples_ms": total_times[name],
        }
        for name, values in times.items()
    }
    report = {
        "comparison": "row-slice reference, not a separate upstream installation",
        "rows": len(dataset),
        "columns": dataset.column_names,
        "batch_size": batch_size,
        "rounds": rounds,
        "warmup_rounds": 2,
        "all_outputs_equal": True,
        "metrics": metrics,
        "median_time_ratio_reference_over_patched": metrics["row_slice_reference"]["median_ms"]
        / metrics["patched_gather"]["median_ms"],
        "provenance": provenance(
            {"seed": seed, "rounds": rounds, "batch_size": batch_size, "columns": columns}
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, report)
    return report
