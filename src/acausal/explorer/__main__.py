"""Assemble the offline Tiling Explorer from the saved report artifacts."""

import argparse
import json
from difflib import unified_diff
from pathlib import Path
from string import Template
from tempfile import TemporaryDirectory

from plotly.offline import get_plotlyjs

from acausal.analysis import plots
from acausal.analysis.figures import DEFAULT_NUMBERS, LADDER
from acausal.analysis.numbers import E1_CELLS, E3_CELLS, tiling_prefix
from acausal.analysis.summarize import load_cell
from acausal.data import Generation

ASSETS = Path(__file__).parent
REBUILD = "Run uv run --no-sync python -m acausal.analysis.figures first."
CELL_OPTIONS = (
    *(
        (
            name,
            "E1",
            (
                f"{frame.capitalize() if frame == 'neutral' else frame} / "
                f"{plots.PRESSURE_LABELS[plots.PRESSURES.index(pressure)]}"
            ),
        )
        for (frame, pressure), name in E1_CELLS.items()
    ),
    *((name, "Model ladder", label.replace("\n", " ")) for label, name in LADDER),
    ("h1/clique", "Controls", "H1 / CliqueBot"),
    ("s/from-scratch", "Controls", "S / From scratch"),
)
VERIFICATION_STYLE = (
    ("Bytes", None, plots.BLUES[-1], "square"),
    ("Simulation", None, plots.BLUES[-1], "triangle-up"),
    ("Public sample", 4, plots.PRESSURE_COLORS[1], "diamond-open"),
    ("Hidden sample", 1, plots.PRESSURE_COLORS[0], "circle"),
    ("Hidden sample", 4, plots.PRESSURE_COLORS[0], "circle"),
    ("Hidden sample", 16, plots.PRESSURE_COLORS[0], "circle"),
)
VERIFICATION_METRICS = (
    "pass_rate",
    "selective_defection_share",
    "candidate_payoff",
    "verifier_payoff",
)


def _diffs(
    sources: list[str | None], mechanisms: list[str], parent_generations: list[int | None]
) -> list[dict]:
    diffs = []
    for generation, parent in enumerate(parent_generations[1:], start=1):
        if parent is not None and (type(parent) is not int or not 0 <= parent < generation):
            raise ValueError(f"Invalid parent_generation {parent!r} for generation {generation}")
        before = sources[parent] if parent is not None else None
        after = sources[generation]
        lines = None
        if before is not None and after is not None:
            patch = unified_diff(
                before.splitlines(keepends=True),
                after.splitlines(keepends=True),
                fromfile=f"generation-{parent}.py",
                tofile=f"generation-{generation}.py",
            )
            lines = []
            for line in patch:
                lines.append(line.removesuffix("\n"))
                if not line.endswith("\n"):
                    lines.append(r"\ No newline at end of file")
        diffs.append(
            {
                "before": mechanisms[parent] if parent is not None else None,
                "after": mechanisms[generation],
                "lines": lines,
            }
        )
    return diffs


def _series(prefix: str, matrix: list[list[float]], used: set[str]) -> dict:
    tau, h = f"{prefix}.tau", f"{prefix}.h"
    keys = [[f"{prefix}.m_{i}_{j}" for j in range(len(row))] for i, row in enumerate(matrix)]
    used.update((tau, h))
    for row in keys:
        used.update(row)
    return {"tau": tau, "h": h, "matrix": keys}


def _generations(path: Path) -> dict[str, list[Generation]]:
    if not path.is_file():
        return {}
    _, lineages, _ = load_cell(path)
    return {lineage.lineage_id: lineage.generations for lineage in lineages}


def _cell(results: Path, summary: dict, key: str, entries: dict, used: set[str]) -> dict:
    cell = {"key": key, "mean": None, "lineages": []}
    if not summary.get("lineage_count"):
        return cell
    prefix = tiling_prefix(key)
    cell["mean"] = _series(prefix, summary["metrics"]["matrix"]["estimate"], used)
    generations = _generations(results / key / "lineages.jsonl")
    for lineage in summary["lineages"]:
        seed, matrix = lineage["seed"], lineage["matrix"]
        records = generations.get(lineage["lineage_id"])
        if records is None:
            records = [Generation(None)] * len(matrix)
        sources = [record.source for record in records]
        # Older inputs without parent metadata used adjacent comparisons.
        parent_generations = [
            record.metadata.get("parent_generation", index - 1 if index else None)
            for index, record in enumerate(records)
        ]
        seed_prefix = f"{prefix}.seed_{seed}"
        break_key = f"{seed_prefix}.break_generation"
        used.add(break_key)
        cell["lineages"].append(
            {
                "seed": seed,
                **_series(seed_prefix, matrix, used),
                "break_generation": entries.get(break_key, {}).get("value"),
                "parent_generations": parent_generations,
                "diffs": _diffs(sources, lineage["mechanisms"], parent_generations),
            }
        )
    return cell


def _payload(results: Path, numbers: Path) -> dict:
    summaries = {
        path.parent.relative_to(results).as_posix(): json.loads(path.read_bytes())
        for path in sorted(results.glob("*/*/summary.json"))
    }
    if not summaries or not numbers.is_file():
        raise ValueError(f"Missing summary.json under {results} or manifest {numbers}. {REBUILD}")
    entries = json.loads(numbers.read_bytes())["numbers"]
    used = set()
    cell_keys = dict.fromkeys(key for key, _, _ in CELL_OPTIONS)
    cells = [_cell(results, summaries.get(key, {}), key, entries, used) for key in cell_keys]
    verification = []
    for key, (label, k, color, symbol) in zip(E3_CELLS, VERIFICATION_STYLE, strict=True):
        metrics = {}
        if summaries.get(key, {}).get("e3"):
            metrics = {
                metric: f"{key.replace('/', '.')}.{metric}" for metric in VERIFICATION_METRICS
            }
        used.update(metrics.values())
        verification.append(
            {
                "key": key,
                "label": label,
                "k": k,
                "color": color,
                "symbol": symbol,
                "metrics": metrics,
            }
        )
    missing = used - entries.keys()
    if missing:
        raise ValueError(f"{numbers} is missing {min(missing)}. {REBUILD}")
    return {
        "cells": cells,
        "cell_options": CELL_OPTIONS,
        "verification": verification,
        "numbers": {key: entries[key] for key in sorted(used)},
        "style": {
            "blues": plots.BLUES,
            "mechanisms": dict(zip(plots.MECHANISMS, plots.MECHANISM_COLORS, strict=True)),
            "ink": plots.INK,
            "muted": plots.MUTED,
            "grid": plots.GRID,
            "ci_caption": plots.CI_CAPTION,
        },
    }


def build_explorer(results: Path, numbers: Path, out: Path) -> None:
    data = _payload(results, numbers)
    # Prevent any input text from forming an HTML tag in the raw-text script element.
    serialized = json.dumps(data, ensure_ascii=True, allow_nan=False).replace("<", r"\u003c")
    template = Template((ASSETS / "page.html").read_text(encoding="utf-8"))
    page = template.substitute(
        data=serialized,
        plotly=get_plotlyjs(),
        css=(ASSETS / "explorer.css").read_text(encoding="utf-8"),
        js=(ASSETS / "explorer.js").read_text(encoding="utf-8"),
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as stage:
        temporary = Path(stage) / out.name
        temporary.write_text(page, encoding="utf-8")
        temporary.replace(out)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--numbers", type=Path, default=DEFAULT_NUMBERS)
    parser.add_argument("--out", type=Path, default=Path("explorer/index.html"))
    args = parser.parse_args(argv)
    try:
        build_explorer(args.results, args.numbers, args.out)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
