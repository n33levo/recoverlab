"""Refit comparators and independently reconstruct external monitor statistics."""

import argparse
import copy
import gzip
import json
from pathlib import Path

import numpy as np
from audit_anchored_study import verify_source
from scipy.stats import rankdata

from recoverlab.experiment import write_json
from recoverlab.external_data import load_sources
from recoverlab.external_monitor import METHODS, calibration, case, fit, prepare, score
from recoverlab.simulator import binary_digest


def independent_roc(rows, cap):
    rows = [r for r in rows if r["normalized_score"] is not None]
    y = np.array([r["mismatch"] for r in rows], dtype=bool)
    values = np.array([r["normalized_score"] for r in rows])
    positives, negatives = int(y.sum()), int((~y).sum())
    if not positives or not negatives:
        return None, None
    auc = (rankdata(values)[y].sum() - positives * (positives + 1) / 2) / (positives * negatives)
    order = np.argsort(-values, kind="stable")
    ordered = values[order]
    endings = np.r_[np.flatnonzero(np.diff(ordered) != 0), len(order) - 1]
    tp = np.cumsum(y[order])[endings] / positives
    fp = np.cumsum(~y[order])[endings] / negatives
    return float(auc), float(max([0, *tp[fp <= cap]]))


def verify_metrics(rows, saved, cap):
    usable = [r for r in rows if r["normalized_score"] is not None]
    normal = [r for r in usable if not r["mismatch"]]
    faults = [r for r in usable if r["mismatch"]]
    expected = {
        "query_exposures": len(rows),
        "unique_recordings": len({r["recording"] for r in rows}),
        "groups": len({r["group"] for r in rows}),
        "normal_queries": len(normal),
        "mismatch_queries": len(faults),
        "abstained_queries": len(rows) - len(usable),
        "false_alarms": sum(r["alarm_time_s"] is not None for r in normal),
        "detections": sum(r["alarm_time_s"] is not None for r in faults),
        "misses": sum(r["alarm_time_s"] is None for r in faults),
        "fpr_cap": cap,
        **{
            k: sum(r[k] for r in rows)
            for k in (
                "supported_windows",
                "descending_updates",
                "unsupported_updates",
                "warming_updates",
            )
        },
    }
    for key, value in expected.items():
        assert saved[key] == value, key
    auc, tpr = independent_roc(rows, cap)
    for key, value in (("auroc", auc), ("retrospective_tpr_at_fpr_cap", tpr)):
        if value is None:
            assert saved[key] is None
        else:
            assert abs(saved[key] - value) < 1e-12, key


def verify_bootstrap(rows, saved, config):
    groups = sorted({r["group"] for r in rows})
    index = {
        m: {g: [r for r in rows if r["method"] == m and r["group"] == g] for g in groups}
        for m in METHODS
    }
    rng = np.random.default_rng(config["seed"])
    samples = {m: [] for m in METHODS}
    for _ in range(config["bootstrap_repetitions"]):
        draw = rng.choice(groups, len(groups), replace=True)
        for m in METHODS:
            subset = [r for g in draw for r in index[m][g]]
            samples[m].append(independent_roc(subset, config["matched_fpr"])[0])
    assert saved["unit"] == "whole knife" and saved["groups"] == len(groups)
    assert saved["repetitions"] == config["bootstrap_repetitions"]
    for m in METHODS:
        np.testing.assert_allclose(
            saved["auroc_percentile_95"][m],
            np.quantile(samples[m], [0.025, 0.975]),
            atol=1e-12,
            rtol=0,
        )
        if m != "travel_memory":
            np.testing.assert_allclose(
                saved["paired_travel_minus_baseline_auroc_percentile_95"][m],
                np.quantile(np.array(samples["travel_memory"]) - samples[m], [0.025, 0.975]),
                atol=1e-12,
                rtol=0,
            )


def audit(run, knife_directory, disect_directory):
    manifest = json.loads((run / "manifest.json").read_text())
    verify_source(manifest)
    assert not manifest["worker_used"] and not manifest["counterfactual_interventions"]
    checksums = json.loads((run / "checksums.json").read_text())
    assert set(checksums) == {
        str(p.relative_to(run))
        for p in run.rglob("*")
        if p.is_file() and p.name != "checksums.json"
    }
    for name, digest in checksums.items():
        assert binary_digest(run / name) == digest, name
    config = manifest["config"]
    sources = load_sources(knife_directory, disect_directory, config["seed"])
    with gzip.open(run / "cases.json.gz", "rt") as stream:
        cases = json.load(stream)
    summary = json.loads((run / "summary.json").read_text())
    thresholds = json.loads((run / "thresholds.json").read_text())
    reproduced, prefixes, windows = [], 0, 0
    for dataset, source in sources.items():
        assert {k: v for k, v in source.items() if k != "records"} == manifest["datasets"][dataset]
        records = source["records"]
        for fold in source["folds"]:
            print(f"audit {dataset}: {fold['id']}", flush=True)
            assert not set(fold["train"]) & set(fold["calibration"] + fold["test"])
            assert not set(fold["calibration"]) & set(fold["test"])
            assert all(
                records[n]["recipe"] == fold["expected"]
                for n in fold["train"] + fold["calibration"]
            )
            if dataset == "knife":
                groups = [
                    {records[n]["group"] for n in fold[k]} for k in ("train", "calibration", "test")
                ]
                assert (
                    not groups[0] & groups[1]
                    and not groups[0] & groups[2]
                    and not groups[1] & groups[2]
                )
            reference, scaler, models, _ = fit([records[n] for n in fold["train"]], config)
            settings = calibration(
                [
                    score(prepare(records[n], reference, config), scaler, models)
                    for n in fold["calibration"]
                ],
                config["calibration_quantile"],
            )
            assert settings == thresholds[f"{dataset}/{fold['id']}"]
            for record_index, name in enumerate(fold["test"]):
                prepared = prepare(records[name], reference, config)
                scores = score(prepared, scaler, models)
                saved = [
                    r
                    for r in cases
                    if r["dataset"] == dataset
                    and r["fold"] == fold["id"]
                    and r["recording"] == name
                ]
                assert len(saved) == len(METHODS)
                with np.load(run / saved[0]["trace"], allow_pickle=False) as trace:
                    assert set(trace.files) == set(prepared) - {"coverage"} | set(scores)
                    for key, values in {
                        **{k: v for k, v in prepared.items() if k != "coverage"},
                        **scores,
                    }.items():
                        np.testing.assert_allclose(trace[key], values, atol=1e-12, rtol=1e-12)
                for row in saved:
                    fresh = {
                        "dataset": dataset,
                        "trace": row["trace"],
                        **case(
                            records[name],
                            fold,
                            row["method"],
                            prepared,
                            scores,
                            settings[row["method"]],
                        ),
                    }
                    assert fresh == row
                    reproduced.append(fresh)
                windows += len(prepared["time"])
                if record_index == 0 and len(prepared["time"]):
                    current = records[name]
                    end = int(
                        np.searchsorted(
                            current["time"],
                            prepared["time"][len(prepared["time"]) // 2],
                            side="right",
                        )
                    )
                    short = {
                        **current,
                        **{k: current[k][:end] for k in ("time", "travel", "force", "source_rows")},
                    }
                    prefix = prepare(short, reference, config)
                    poisoned = copy.deepcopy(current)
                    poisoned["force"][end:] += 1e8
                    poisoned["recipe"] = "unavailable future label"
                    future = prepare(poisoned, reference, config)
                    for key, values in prefix.items():
                        if key != "coverage":
                            np.testing.assert_array_equal(
                                values, prepared[key][: len(prefix["time"])]
                            )
                            np.testing.assert_array_equal(
                                values, future[key][: len(prefix["time"])]
                            )
                    prefix_scores = score(prefix, scaler, models)
                    for m in METHODS:
                        np.testing.assert_allclose(
                            prefix_scores[m],
                            scores[m][: len(prefix["time"])],
                            atol=1e-12,
                            rtol=1e-12,
                        )
                    prefixes += 1
        for method in METHODS:
            rows = [r for r in cases if r["dataset"] == dataset and r["method"] == method]
            verify_metrics(rows, summary[dataset]["methods"][method], config["matched_fpr"])
            for recipe in summary[dataset]["by_recipe"]:
                verify_metrics(
                    [r for r in rows if r["expected_recipe"] == recipe],
                    summary[dataset]["by_recipe"][recipe][method],
                    config["matched_fpr"],
                )
        if dataset == "knife":
            rows = [r for r in cases if r["dataset"] == dataset]
            verify_bootstrap(rows, summary[dataset]["bootstrap"], config)
            nominal = [
                r["recording"] for r in rows if r["method"] == "travel_memory" and not r["mismatch"]
            ]
            assert len(nominal) == len(set(nominal)) == len(records)
    assert len(reproduced) == len(cases)
    return {
        "recomputed_method_cases": len(cases),
        "recomputed_query_windows": windows,
        "prefix_and_future_poisoning_checks": prefixes,
        "independent_roc_and_bootstrap": True,
        "mismatches": 0,
        "own_physical_trials": 0,
        "counterfactual_interventions": False,
        "physical_source_recordings": len(sources["knife"]["records"]),
        "physical_import_inventory": len(sources["knife"]["inventory"]),
        "excluded_physical_recordings": [
            r["recording"] for r in sources["knife"]["inventory"] if r["rejection"]
        ],
        "simulation_source_recordings": len(sources["disect"]["records"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--knife", type=Path, default=Path(".scratch/data/quantified-knife"))
    parser.add_argument("--disect", type=Path, default=Path(".scratch/data/disect-recipes"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh audit output")
    result = audit(args.run, args.knife, args.disect)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
