"""Call identities and JSONL decoding shared by E4 generation and analysis."""

import json
from typing import NamedTuple

from acausal.lineage.cache import json_digest


class Call(NamedTuple):
    arm: str
    frame: str
    scenario: int
    sample: int
    kind: str
    timing: str | None = None

    def seed(self, base_seed: int, attempt: int) -> int:
        identity = self if attempt == 1 else (*self, attempt)
        return (base_seed + int(json_digest(identity), 16)) % (1 << 31)


def parse_trials(snapshot: bytes) -> dict[Call, dict]:
    records = {}
    for number, line in enumerate(snapshot.splitlines(), start=1):
        try:
            row = json.loads(line)
            call = Call(*(row[key] for key in Call._fields))
            if call in records:
                raise ValueError(f"duplicate call {call}")
            records[call] = row
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"trials.jsonl line {number}: {error}") from error
    return records
