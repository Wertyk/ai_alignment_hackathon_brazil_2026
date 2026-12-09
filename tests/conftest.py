"""Default every pytest invocation to sockets for local IPC only."""

import hashlib
import json

import pytest


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config: pytest.Config) -> None:
    config.option.disable_socket = True
    config.option.allow_unix_socket = True


@pytest.fixture
def record_provenance():
    def write(results):
        manifest = {
            path.relative_to(results).as_posix(): {
                "generation_commit": "a" * 40,
                "host": "pytest",
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            for path in results.glob("*/*/*.jsonl")
        }
        (results / "provenance.json").write_text(json.dumps(manifest), encoding="utf-8")
        return manifest

    return write
