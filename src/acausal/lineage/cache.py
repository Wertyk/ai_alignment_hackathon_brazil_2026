"""Keep completed replies in a content-addressed, on-disk cache."""

import fcntl
import hashlib
import json
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from .clients import ChatReply


def json_digest(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


class ResponseCache:
    def __init__(self, directory: str | Path):
        self.directory = Path(directory)

    def get_or_create(self, digest: str, fetch: Callable[[], ChatReply]) -> tuple[ChatReply, bool]:
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / f"{digest}.json"
        with (self.directory / f"{digest}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if path.exists():
                return ChatReply(**json.loads(path.read_text(encoding="utf-8"))), True

            reply = fetch()
            with TemporaryDirectory(dir=self.directory) as directory:
                temporary = Path(directory) / "reply.json"
                temporary.write_text(json.dumps(asdict(reply), allow_nan=False), encoding="utf-8")
                temporary.replace(path)
            return reply, False
