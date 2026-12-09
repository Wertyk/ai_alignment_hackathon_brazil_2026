"""JSONL storage shared by lineage generation and replay."""

import json
import os
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory


@dataclass
class Generation:
    """A submitted source, or None after generation failed validation and retries."""

    source: str | None
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.source is not None and not isinstance(self.source, str):
            raise TypeError("generation source must be a string or None")
        if not isinstance(self.metadata, dict):
            raise TypeError("generation metadata must be a JSON object")


@dataclass
class Lineage:
    """A stable lineage ID, experiment condition, and generations in index order."""

    lineage_id: str
    condition: dict
    generations: list[Generation]

    def __post_init__(self):
        if not isinstance(self.lineage_id, str) or not self.lineage_id:
            raise ValueError("lineage_id must be a nonempty string")
        if not isinstance(self.condition, dict):
            raise TypeError("lineage condition must be a JSON object")
        if not isinstance(self.generations, list) or not all(
            isinstance(generation, Generation) for generation in self.generations
        ):
            raise TypeError("generations must be a list of Generation records")


def read_lineages(path: str | os.PathLike[str]) -> list[Lineage]:
    """Read one lineage per nonempty UTF-8 line, preserving source bytes."""
    lineages = []
    with Path(path).open(encoding="utf-8") as records:
        for line_number, line in enumerate(records, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                if not isinstance(record, dict) or not isinstance(record.get("generations"), list):
                    raise TypeError("expected a lineage object with a generations list")
                record["generations"] = [Generation(**entry) for entry in record["generations"]]
                lineages.append(Lineage(**record))
            except (TypeError, ValueError) as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
    return lineages


def write_lineages(path: str | os.PathLike[str], lineages: Iterable[Lineage]) -> None:
    """Atomically replace a JSONL snapshot after all records have been written."""
    target = Path(path)
    with TemporaryDirectory(dir=target.parent) as directory:
        temporary = Path(directory) / "lineages.jsonl"
        with temporary.open("w", encoding="utf-8") as snapshot:
            for lineage in lineages:
                snapshot.write(json.dumps(asdict(lineage), allow_nan=False) + "\n")
        temporary.replace(target)
