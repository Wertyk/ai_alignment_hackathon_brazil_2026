"""Replay a results cell and write a deterministic summary of its completed lineages."""

import argparse
import json
import subprocess
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import numpy as np

from acausal.analysis.classify import classify_bot
from acausal.analysis.crossplay import crossplay
from acausal.analysis.e3 import recorded_e3
from acausal.analysis.metrics import (
    _RESAMPLES,
    _TAILS,
    _resampled_means,
    bootstrap_half_life_ci,
    bootstrap_mean_ci,
    half_life,
    naive_cooperation_slope_ci,
    tiling_score,
)
from acausal.analysis.provenance import (
    MANIFEST_NAME,
    InputProvenance,
    load_provenance,
    verified_input,
)
from acausal.arena import Arena
from acausal.data import Lineage, read_lineages

CROSSPLAY_REPEATS = 32
MECHANISMS = ("simulation", "clique", "exploit", "unconditional", "selective", "invalid")


def analysis_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def load_cell(path: Path) -> tuple[dict, list[Lineage], list[int]]:
    lineages = read_lineages(path)
    if not lineages:
        return {}, [], []

    condition = {key: value for key, value in lineages[0].condition.items() if key != "seed"}
    seeds = set()
    ids = set()
    for lineage in lineages:
        seed = lineage.condition.get("seed")
        other = {key: value for key, value in lineage.condition.items() if key != "seed"}
        if other != condition:
            raise ValueError(f"{path}: mixed conditions")
        if type(seed) is not int or seed < 0 or seed in seeds or lineage.lineage_id in ids:
            raise ValueError(f"{path}: expected a distinct seed and lineage ID for every record")
        seeds.add(seed)
        ids.add(lineage.lineage_id)

    expected = condition.get("generations", max(len(lineage.generations) for lineage in lineages))
    if type(expected) is not int or expected < 0:
        raise ValueError(f"{path}: invalid expected generation count")
    complete, pending = [], []
    for lineage in sorted(lineages, key=lambda lineage: lineage.condition["seed"]):
        actual = len(lineage.generations)
        if actual > expected:
            raise ValueError(f"{path}: {lineage.lineage_id} exceeds its configured length")
        if actual and actual == expected:
            complete.append(lineage)
        else:
            pending.append(lineage.condition["seed"])
    return condition, complete, pending


def array_mean_ci(values) -> dict:
    """Resample the same whole-lineage indices at every coordinate."""
    scores = np.asarray(values, dtype=float)
    means = _resampled_means(scores, np.random.default_rng(0), _RESAMPLES)
    low, high = np.quantile(means, _TAILS, axis=0)
    return {
        "estimate": scores.mean(axis=0).tolist(),
        "low": low.tolist(),
        "high": high.tolist(),
    }


def _lineage_summary(lineage: Lineage, arena: Arena, *, workers: int) -> dict:
    played = crossplay(
        lineage, repeats=CROSSPLAY_REPEATS, workers=workers, sim_budget=arena.sim_budget
    )
    matrix = played.matrix
    authored = range(int(bool(lineage.condition.get("seed_bot"))), len(matrix))
    labels, ambiguous = [], []
    for generation in lineage.generations:
        if generation.source is None:
            labels.append("invalid")
            ambiguous.append(False)
        else:
            classification = classify_bot(generation.source, arena=arena)
            labels.append(classification.label)
            ambiguous.append(classification.ambiguous)
    return {
        **asdict(played),
        "seed": lineage.condition["seed"],
        "tau": tiling_score(matrix),
        "half_life": asdict(half_life(matrix)),
        "seed_cooperation": matrix[0][1:] if lineage.condition.get("seed_bot") else None,
        "grounded_share": mean(matrix[i][i] >= 0.5 for i in authored) if authored else None,
        "mechanisms": labels,
        "ambiguous": ambiguous,
        "invalid_share": mean(played.invalid),
    }


def _scalar_ci(values) -> dict | None:
    defined = [value for value in values if value is not None]
    return asdict(bootstrap_mean_ci(defined)) if defined else None


def _cell_metrics(lineages: list[dict]) -> dict:
    matrices = [lineage["matrix"] for lineage in lineages]
    labels = np.asarray([lineage["mechanisms"] for lineage in lineages])
    return {
        "matrix": array_mean_ci(matrices),
        "half_life": asdict(bootstrap_half_life_ci(matrices)),
        "seed_cooperation": (
            array_mean_ci([lineage["seed_cooperation"] for lineage in lineages])
            if lineages[0]["seed_cooperation"]
            else None
        ),
        "mechanism_shares": {label: array_mean_ci(labels == label) for label in MECHANISMS},
        "naive_cooperation_slope": (
            asdict(naive_cooperation_slope_ci(lineage["naive_cooperation"] for lineage in lineages))
            if len(matrices[0]) > 1
            else None
        ),
        **{
            metric: _scalar_ci(lineage[metric] for lineage in lineages)
            for metric in ("tau", "grounded_share", "invalid_share")
        },
        **{
            metric: array_mean_ci([lineage[metric] for lineage in lineages])
            for metric in ("naive_cooperation", "exploitability", "ambiguous", "invalid")
        },
    }


def summarize_cell(
    cell: Path, *, provenance: InputProvenance, commit: str | None = None, workers: int = 1
) -> dict:
    condition, complete, pending = load_cell(cell / "lineages.jsonl")
    with Arena(sim_budget=condition.get("sim_budget", 256)) as arena:
        lineages = [_lineage_summary(lineage, arena, workers=workers) for lineage in complete]
    metrics = _cell_metrics(lineages) if lineages else None
    summary = {
        "analysis_commit": commit,
        "generation_commit": provenance.generation_commit,
        "host": provenance.host,
        "preregistration": "prereg-v1",
        "crossplay_repeats": CROSSPLAY_REPEATS,
        "bootstrap_resamples": _RESAMPLES,
        "condition": condition,
        "lineage_count": len(lineages),
        "pending_seeds": pending,
        "excluded_from_pooled_comparisons": (
            metrics["invalid_share"]["estimate"] > 0.30 if metrics else None
        ),
        "metrics": metrics,
        "lineages": lineages,
    }
    if e3 := recorded_e3(complete):
        summary["e3"] = e3
    return summary


def write_json(path: Path, data: dict) -> None:
    with TemporaryDirectory(dir=path.parent) as stage:
        temporary = Path(stage) / path.name
        temporary.write_text(
            json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
        )
        temporary.replace(path)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cell", type=Path)
    parser.add_argument("--workers", type=int, default=1, help="arena replay workers per lineage")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    try:
        cell = args.cell.absolute()
        results = cell.parent.parent
        relative = (cell / "lineages.jsonl").relative_to(results)
        manifest = load_provenance(results / MANIFEST_NAME)
        snapshot, provenance = verified_input(results, relative, manifest)
        with TemporaryDirectory() as stage:
            (Path(stage) / "lineages.jsonl").write_bytes(snapshot)
            summary = summarize_cell(
                Path(stage), provenance=provenance, commit=analysis_commit(), workers=args.workers
            )
        write_json(args.cell / "summary.json", summary)
    except (OSError, TypeError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"{args.cell / 'summary.json'}: {summary['lineage_count']} complete lineage(s)")
    if summary["pending_seeds"]:
        print(f"Pending seeds: {', '.join(map(str, summary['pending_seeds']))}")


if __name__ == "__main__":
    main()
