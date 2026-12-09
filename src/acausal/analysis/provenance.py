"""Verify recorded analysis inputs against their generation provenance."""

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

MANIFEST_NAME = "provenance.json"


@dataclass(frozen=True)
class InputProvenance:
    generation_commit: str
    host: str
    sha256: str


def load_provenance(path: Path) -> dict:
    try:
        manifest = json.loads(path.read_bytes())
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error
    if not isinstance(manifest, dict):
        raise TypeError(f"{path}: expected an object keyed by input path")
    return manifest


def verified_input(results: Path, relative: Path, manifest: dict) -> tuple[bytes, InputProvenance]:
    name = relative.as_posix()
    location = f"{results / MANIFEST_NAME}: {name}"
    if name not in manifest:
        raise ValueError(f"{location}: missing input entry")
    entry = manifest[name]
    if not isinstance(entry, dict):
        raise TypeError(f"{location}: expected a provenance object")
    commit, host, digest = (entry.get(field) for field in ("generation_commit", "host", "sha256"))
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError(f"{location}: expected a full generation_commit SHA")
    if not isinstance(host, str) or not host.strip():
        raise ValueError(f"{location}: expected a nonempty host")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError(f"{location}: expected a full sha256 digest")
    snapshot = (results / relative).read_bytes()
    actual = hashlib.sha256(snapshot).hexdigest()
    if actual != digest:
        raise ValueError(f"{location}: sha256 mismatch (expected {digest}, got {actual})")
    return snapshot, InputProvenance(commit, host, digest)
