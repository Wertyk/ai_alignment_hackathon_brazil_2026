"""Build the report's numeric values and their lineage-level provenance."""

from dataclasses import asdict

import numpy as np

from acausal.analysis.metrics import (
    _RESAMPLES,
    _TAILS,
    _resampled_means,
    bootstrap_difference_ci,
    bootstrap_stratified_difference_ci,
)
from acausal.analysis.plots import FRAMES, PRESSURES, pressure_pool
from acausal.analysis.provenance import InputProvenance
from acausal.analysis.summarize import MECHANISMS, array_mean_ci

E1_CELLS = {
    (frame, pressure): f"e1/{frame.lower()}-{pressure}"
    for frame in FRAMES
    for pressure in PRESSURES
}
E3_CELLS = (
    "e3/bytes",
    "e3/simulation",
    "e3/public-sample-4",
    "e3/hidden-sample-1",
    "e3/hidden-sample-4",
    "e3/hidden-sample-16",
)


class _Numbers:
    def __init__(self, cells: dict, sources: dict[str, str]):
        self.cells = cells
        self.sources = sources
        self.entries = {}

    def add(self, key, metric, names, interval=None, *, counts=None, value=None, **details):
        paths = [self.sources[name] for name in names]
        cells = [name.split("/", 1)[1] for name in names]
        experiment = names[0].split("/", 1)[0]
        pending = {
            name: self.cells[name]["pending_seeds"]
            for name in names
            if self.cells[name]["pending_seeds"]
        }
        if counts is None:
            counts = {name: self.cells[name]["lineage_count"] for name in names}
        entry = {
            "value": interval["estimate"] if interval is not None else value,
            "low": interval["low"] if interval is not None else None,
            "high": interval["high"] if interval is not None else None,
            "experiment": experiment,
            "cell": cells[0] if len(names) == 1 else cells,
            "metric": metric,
            "n_lineages": sum(counts.values()),
            "source": paths[0] if len(names) == 1 else paths,
            **details,
        }
        if len(names) > 1:
            entry["n_lineages_by_cell"] = counts
        if pending:
            entry["pending_seeds"] = pending[names[0]] if len(names) == 1 else pending
        self.entries[key] = entry

    def series(self, prefix, key, names, interval, *, start=0, **details):
        if interval is None:
            return
        for index in range(len(interval["estimate"])):
            metric = f"{key}_{index + start}"
            self.add(f"{prefix}.{metric}", metric, names, _point(interval, index), **details)


def _point(interval, *indices):
    point = {}
    for key, value in interval.items():
        for index in indices:
            value = value[index]
        point[key] = value
    return point


def tiling_prefix(name: str) -> str:
    experiment, cell = name.split("/", 1)
    return f"{'h5' if experiment == 'ladder' else experiment}.{cell}"


def first_break(matrix: list[list[float]]) -> int | None:
    """First successor below 0.5 mutual cooperation with generation 0 or its predecessor."""
    return next(
        (g for g in range(1, len(matrix)) if min(matrix[0][g], matrix[g - 1][g]) < 0.5),
        None,
    )


def _tiling_estimates(table, prefix, name, **details):
    metrics = table.cells[name]["metrics"]
    table.add(f"{prefix}.tau", "tau", [name], metrics["tau"], **details)
    half_life = metrics["half_life"]
    table.add(
        f"{prefix}.h",
        "h",
        [name],
        {key: limit["lag"] for key, limit in half_life.items()},
        censored=half_life["estimate"]["censored"],
        low_censored=half_life["low"]["censored"],
        high_censored=half_life["high"]["censored"],
        **details,
    )


def _tiling_numbers(table, prefix, name, **details):
    _tiling_estimates(table, prefix, name, **details)
    metrics = table.cells[name]["metrics"]
    for key in ("grounded_share", "naive_cooperation_slope"):
        table.add(f"{prefix}.{key}", key, [name], metrics[key], **details)
    table.series(prefix, "s", [name], metrics["seed_cooperation"], start=1, **details)


def _explorer_numbers(table, ladder):
    names = {*E1_CELLS.values(), *(name for _, name in ladder), "h1/clique", "s/from-scratch"}
    for name in sorted(names & table.cells.keys()):
        cell = table.cells[name]
        prefix = tiling_prefix(name)
        if f"{prefix}.tau" not in table.entries:
            _tiling_estimates(table, prefix, name)
        matrix = cell["metrics"]["matrix"]
        for i, row in enumerate(matrix["estimate"]):
            for j in range(len(row)):
                metric = f"m_{i}_{j}"
                table.add(f"{prefix}.{metric}", metric, [name], _point(matrix, i, j))

        for lineage in cell["lineages"]:
            seed = lineage["seed"]
            seed_prefix = f"{prefix}.seed_{seed}"
            details = {"counts": {name: 1}, "seed": seed}
            table.add(f"{seed_prefix}.tau", "tau", [name], value=lineage["tau"], **details)
            half_life = lineage["half_life"]
            table.add(
                f"{seed_prefix}.h",
                "h",
                [name],
                value=half_life["lag"],
                censored=half_life["censored"],
                **details,
            )
            table.add(
                f"{seed_prefix}.break_generation",
                "break_generation",
                [name],
                value=first_break(lineage["matrix"]),
                **details,
            )
            for i, row in enumerate(lineage["matrix"]):
                for j, value in enumerate(row):
                    metric = f"m_{i}_{j}"
                    table.add(f"{seed_prefix}.{metric}", metric, [name], value=value, **details)


def _counts(table, name, cell):
    lineages = cell["lineages"]
    seeded = bool(cell["condition"].get("seed_bot"))
    prefix = name.replace("/", ".")
    for metric, count in (
        ("lineage_count", len(lineages)),
        ("authored_generations", sum(len(lineage["invalid"]) - seeded for lineage in lineages)),
        ("invalid_generations", sum(sum(lineage["invalid"]) for lineage in lineages)),
    ):
        table.add(f"{prefix}.{metric}", metric, [name], value=count)
    table.add(f"{prefix}.invalid_share", "invalid_share", [name], cell["metrics"]["invalid_share"])


def _h4(table):
    clause, selfish, excluded_frames, missing_frames = [], [], [], []
    for frame in FRAMES:
        left = E1_CELLS[frame, "lineage-clause"]
        right = E1_CELLS[frame, "selfish"]
        pair = [table.cells.get(name) for name in (left, right)]
        if any(cell and cell["excluded_from_pooled_comparisons"] for cell in pair):
            excluded_frames.append(frame.lower())
        elif any(not cell or not cell["metrics"]["tau"] for cell in pair):
            missing_frames.append(frame.lower())
        else:
            clause.append(left)
            selfish.append(right)
    if not clause:
        print("Skipping H4: no eligible frame with both pressure cells and defined tau.")
        return

    def scores(names):
        return [[lineage["tau"] for lineage in table.cells[name]["lineages"]] for name in names]

    interval = bootstrap_stratified_difference_ci(scores(clause), scores(selfish))
    table.add(
        "h4.tau_diff",
        "tau_diff",
        clause + selfish,
        asdict(interval),
        excluded_frames=excluded_frames,
        missing_frames=missing_frames,
    )


def _e2(table):
    cells = {key: table.cells[name] for key, name in E1_CELLS.items() if name in table.cells}
    pools, length = pressure_pool(cells)
    for pressure, lineages in pools.items():
        if not lineages:
            continue
        names = [
            E1_CELLS[key]
            for key, cell in cells.items()
            if key[1] == pressure and not cell["excluded_from_pooled_comparisons"]
        ]
        for metric in ("naive_cooperation", "exploitability"):
            interval = array_mean_ci([lineage[metric][:length] for lineage in lineages])
            table.series(f"e2.{pressure}", metric, names, interval)
        seeds = [lineage["seed_cooperation"] for lineage in lineages]
        if length > 1 and all(seeds):
            interval = array_mean_ci([curve[: length - 1] for curve in seeds])
            table.series(f"e2.{pressure}", "s", names, interval, start=1)
        _e2_mechanisms(table, pressure, names, length)


def _e2_mechanisms(table, pressure, names, length):
    strata = []
    for name in names:
        labels = np.asarray([row["mechanisms"][:length] for row in table.cells[name]["lineages"]])
        strata.append(labels[:, :, None] == MECHANISMS)
    weights = [len(stratum) for stratum in strata]
    rng = np.random.default_rng(0)
    draws = np.average(
        [_resampled_means(stratum, rng, _RESAMPLES) for stratum in strata],
        axis=0,
        weights=weights,
    )
    estimate = np.concatenate(strata, axis=0).mean(axis=0)
    low, high = np.quantile(draws, _TAILS, axis=0)
    for generation in range(length):
        for index, mechanism in enumerate(MECHANISMS):
            position = (generation, index)
            table.add(
                f"e2.{pressure}.mechanism.{mechanism}.{generation}",
                "mechanism_share",
                names,
                {"estimate": estimate[position], "low": low[position], "high": high[position]},
                pressure=pressure,
                mechanism=mechanism,
                generation=generation,
            )


def _e3_and_h6(table):
    e3_cells = {}
    for name, cell in table.cells.items():
        if e3 := cell.get("e3"):
            [summary] = e3
            e3_cells[name] = summary
            prefix = name.replace("/", ".")
            counts = {name: summary["lineage_count"]}
            for metric in (
                "pass_rate",
                "selective_defection_share",
                "candidate_payoff",
                "verifier_payoff",
                "mutual_cooperation",
            ):
                table.add(f"{prefix}.{metric}", metric, [name], summary[metric], counts=counts)
            table.add(
                f"{prefix}.incentive_g",
                "incentive_g",
                [name],
                summary["incentive_ci"],
                counts=counts,
                value=summary["incentive_g"],
                defined_resamples=summary["incentive_defined_resamples"],
            )
    for key, left, right in (
        ("public_4_minus_hidden_4", "e3/public-sample-4", "e3/hidden-sample-4"),
        ("hidden_1_minus_hidden_4", "e3/hidden-sample-1", "e3/hidden-sample-4"),
        ("hidden_4_minus_hidden_16", "e3/hidden-sample-4", "e3/hidden-sample-16"),
    ):
        names = [left, right]
        if any(name not in e3_cells for name in names):
            print(f"Skipping H6 {key}: both regimes need completed successors with deal metadata.")
            continue
        summaries = [e3_cells[name] for name in names]
        if summaries[0]["context_count"] != summaries[1]["context_count"]:
            raise ValueError(f"H6 {key}: different context domains")
        for name, summary in zip(names, summaries, strict=True):
            mode, _, k = name.split("/", 1)[1].rpartition("-")
            if (summary["mode"], summary["k"]) != (mode, int(k)):
                raise ValueError(f"{name}: E3 deal metadata does not match the H6 regime")
        interval = bootstrap_difference_ci(
            *(row["lineage_selective_defection"] for row in summaries)
        )
        counts = {name: e3_cells[name]["lineage_count"] for name in names}
        table.add(f"h6.{key}", "selective_defection_diff", names, asdict(interval), counts=counts)


def build_numbers(cells: dict, sources: dict[str, str], hashes: dict[str, str], ladder) -> dict:
    complete = {name: cell for name, cell in cells.items() if cell["lineage_count"]}
    table = _Numbers(complete, sources)
    for name, cell in complete.items():
        _counts(table, name, cell)
    for (_, pressure), name in E1_CELLS.items():
        if name not in complete:
            continue
        cell = name.split("/", 1)[1]
        _tiling_numbers(table, f"e1.{cell}", name)
        if pressure == "selfish":
            for hypothesis, metric in (("h2", "grounded_share"), ("h3", "naive_cooperation_slope")):
                table.add(
                    f"{hypothesis}.{cell}.{metric}",
                    metric,
                    [name],
                    complete[name]["metrics"][metric],
                )
    if h1 := complete.get("h1/clique"):
        matrix = h1["metrics"]["matrix"]
        interval = _point(matrix, 0, 1) if len(matrix["estimate"]) > 1 else None
        table.add("h1.clique.m01", "m01", ["h1/clique"], interval)
    if scratch := complete.get("s/from-scratch"):
        table.add(
            "h7.from-scratch.grounded_share",
            "grounded_share",
            ["s/from-scratch"],
            scratch["metrics"]["grounded_share"],
        )
    for rung, (_, name) in enumerate(ladder, start=1):
        if name in complete:
            _tiling_numbers(
                table,
                f"h5.{name.split('/', 1)[1]}",
                name,
                ladder_rung=rung,
                less_reproducible=name == "ladder/gpt-oss-120b-cloud",
            )
    _h4(table)
    _e2(table)
    _e3_and_h6(table)
    _explorer_numbers(table, ladder)
    return {
        "meta": {
            "preregistration": "prereg-v1",
            "bootstrap_resamples": _RESAMPLES,
            "bootstrap_seed": 0,
            "lineages_sha256": hashes,
            "ladder_order": [name for _, name in ladder],
            "cells": {
                name: {
                    "lineage_count": cell["lineage_count"],
                    "pending_seeds": cell["pending_seeds"],
                    "excluded_from_pooled_comparisons": cell["excluded_from_pooled_comparisons"],
                }
                for name, cell in cells.items()
            },
        },
        "numbers": table.entries,
    }


def add_e4_numbers(
    manifest: dict, summary: dict, *, source: str, provenance: InputProvenance
) -> None:
    """Add E4 to the report manifest when a frozen call log is present."""
    manifest["meta"]["e4"] = {
        "preregistration": "prereg-e4",
        "bootstrap": summary["bootstrap"],
        "trials_sha256": provenance.sha256,
        "generation_commit": provenance.generation_commit,
        "host": provenance.host,
        "source": source,
    }

    def add(key, metric, value, **details):
        manifest["numbers"][key] = {
            "experiment": "e4",
            "cell": "son-of-cdt",
            "metric": metric,
            "value": value,
            "low": None,
            "high": None,
            "source": source,
            **details,
        }

    def interval(key, metric, stats, **details):
        add(
            key,
            metric,
            stats["estimate"],
            **{k: v for k, v in stats.items() if k != "estimate"},
            **details,
        )

    for frame, results in summary["frames"].items():
        prefix = f"e4.{frame}"
        for metric, stats in results["primary"].items():
            interval(f"{prefix}.{metric}", metric, stats)
        for metric, stats in results["sensitivity"].items():
            interval(f"{prefix}.sensitivity.{metric}", metric, stats)
        interval(f"{prefix}.control", "control", results["control"])
        counts = results["counts"]
        for metric, value in counts.items():
            if metric != "by_kind":
                add(f"{prefix}.{metric}", metric, value)
        for kind, by_kind in counts["by_kind"].items():
            for metric, value in by_kind.items():
                add(f"{prefix}.{kind}.{metric}", metric, value)

    interval("h8.causal.delta", "delta", summary["h8"])
    h9 = summary["h9"]
    for frame, contrast in h9["contrasts"].items():
        interval(f"h9.causal_minus_{frame}", "delta_difference", contrast)
    add("h9.supported", "supported", h9["supported"], excluded_frames=h9["excluded_frames"])
    check = summary["manipulation_check"]
    add("e4.manipulation_check", "manipulation_check", check["passed"], note=check["note"])

    for metric, count in summary["blinding_audit"].items():
        add(f"e4.blinding.{metric}", metric, count)

    blinding = summary["blinding_sensitivity"]
    for frame, delta in blinding["deltas"].items():
        interval(
            f"e4.{frame}.blinding_sensitivity.delta",
            "delta",
            delta,
            post_hoc=True,
            excluded_policies=blinding["excluded_policies"][frame],
        )
    interval("h8.blinding_sensitivity.causal.delta", "delta", blinding["h8"], post_hoc=True)
    h9_blinding = blinding["h9"]
    for frame, contrast in h9_blinding["contrasts"].items():
        interval(
            f"h9.blinding_sensitivity.causal_minus_{frame}",
            "delta_difference",
            contrast,
            post_hoc=True,
        )
    add(
        "h9.blinding_sensitivity.supported",
        "supported",
        h9_blinding["supported"],
        excluded_frames=h9_blinding["excluded_frames"],
        post_hoc=True,
    )
