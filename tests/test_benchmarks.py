import pytest
from datasets import Dataset

from recoverlab.benchmarks import benchmark_replay


def test_replay_benchmark_validates_identical_rows_and_preserves_output(tmp_path):
    data = tmp_path / "dataset"
    Dataset.from_dict({"id": list(range(200)), "value": ["abc"] * 200}).save_to_disk(str(data))
    output = tmp_path / "benchmark.json"
    report = benchmark_replay(data, output, rounds=3)
    assert report["all_outputs_equal"]
    assert report["metrics"]["row_slice_reference"]["median_batches"] == 128
    assert report["metrics"]["patched_gather"]["median_batches"] == 1
    assert len(report["metrics"]["patched_gather"]["samples_ms"]) == 3
    with pytest.raises(FileExistsError):
        benchmark_replay(data, output)
