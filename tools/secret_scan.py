"""Scan Git project files without printing secret values or matched content."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

from tools.secret_filter import SecretFilter

REPO_ROOT = Path(__file__).resolve().parents[1]
TOKEN_ASSIGNMENT_PATTERN = re.compile(
    rb"""(?i)\b(?:[a-z][a-z0-9_]*_)?(?:token|secret|password|api_key|private_key)['"]?"""
    rb"""[ \t]*[:=][ \t]*['"]?[A-Za-z0-9_./+=-]{32,}"""
)
# Assemble the prefix at runtime to keep it out of the scan of our own bytecode.
SLACK_INVITE_PREFIX = b"".join((b"https://join.slack.com", b"/t/"))
SLACK_INVITE_PATTERN = re.compile(re.escape(SLACK_INVITE_PREFIX) + rb"[A-Za-z0-9-]")
SOURCE_DOCS = Path("docs/source")
BROWSER_ENV_NAMES = frozenset(
    json.loads((REPO_ROOT / "tests/fixtures/browser-env.json").read_text(encoding="utf-8"))
)
SECRET_FIELD_PATTERN = re.compile(r"TOKEN|SECRET|KEY|PASSWORD", re.IGNORECASE)
QUANTITY_KEY_PATTERN = re.compile(r"[a-z][A-Za-z0-9]{0,31}")
TOKEN_COUNT_FIELDS = {"promptTokens", "completionTokens", "cachedTokens"}
CONFORM_KEY_FLAGS = {"keyInTrace", "keyInPrompt"}


def _git(root: Path, *args: str) -> bytes:
    return subprocess.run(["git", *args], cwd=root, capture_output=True, check=True).stdout


def _unsafe_report_field(key: str, value: object) -> bool:
    # Published reports also use these names for non-credential evidence.
    if key in TOKEN_COUNT_FIELDS and type(value) is int and value >= 0:
        return False
    if key in CONFORM_KEY_FLAGS and isinstance(value, bool):
        return False
    if key == "cycleKey" and value == "<site base>::<network name>":
        return False
    # Parse results name physics quantities as {"key": "height", ...}; a short
    # identifier is not a credential, anything longer is still flagged.
    if key == "key" and isinstance(value, str) and QUANTITY_KEY_PATTERN.fullmatch(value):
        return False
    if SECRET_FIELD_PATTERN.search(key) and value not in (None, "", [], {}):
        return True

    if key.casefold() in {"env", "environment"}:
        if isinstance(value, dict):
            return not value.keys() <= BROWSER_ENV_NAMES or any(
                not isinstance(item, str) for item in value.values()
            )
        if isinstance(value, list):
            return True
    return (
        key == "launchOptions"
        and isinstance(value, dict)
        and "env" in value
        and not isinstance(value["env"], dict)
    )


def _report_contains_secret(content: bytes) -> bool:
    found = False

    def inspect_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
        nonlocal found
        if any(_unsafe_report_field(key, value) for key, value in pairs):
            found = True
        return dict(pairs)

    json.loads(content, object_pairs_hook=inspect_fields)
    return found


def _is_json_report(path: Path) -> bool:
    return path.parts[0] in {"reports", "orchestra"} and path.suffix.lower() == ".json"


def _contains_private_value(content: bytes, values: tuple[bytes, ...], *, scan_slack: bool) -> bool:
    return any(value in content for value in values) or (
        scan_slack and SLACK_INVITE_PATTERN.search(content) is not None
    )


def _unsafe_file(path: Path, content: bytes, redact: SecretFilter) -> bool:
    return bool(
        _contains_private_value(
            content, redact.dotenv_values, scan_slack=SOURCE_DOCS not in path.parents
        )
        or TOKEN_ASSIGNMENT_PATTERN.search(content)
        or (content and _is_json_report(path) and _report_contains_secret(content))
    )


def _working_bytes(path: Path) -> bytes:
    if path.is_symlink():
        return os.fsencode(os.readlink(path))
    return path.read_bytes() if path.is_file() else b""


def _contains_private_file(
    path: Path, values: tuple[bytes, ...], overlap: int, *, scan_slack: bool
) -> bool:
    if not values and not scan_slack:
        return False
    if path.is_symlink():
        target = os.fsencode(os.readlink(path))
        return _contains_private_value(target, values, scan_slack=scan_slack)
    if not path.is_file():
        return False
    with path.open("rb") as file:
        tail = b""
        while chunk := file.read(65536):
            window = tail + chunk
            if _contains_private_value(window, values, scan_slack=scan_slack):
                return True
            tail = window[-overlap:] if overlap else b""
    return False


def has_secret(root: Path, *, include_candidates=False) -> bool:
    """Check the index and working copies, including ignored files in a full scan."""
    redact = SecretFilter.for_project(root)
    entries = _git(root, "ls-files", "--stage", "-z").split(b"\0")
    for entry in filter(None, entries):
        metadata, relative_path = entry.split(b"\t", maxsplit=1)
        mode, object_id, _ = metadata.split()
        if mode == b"160000":  # The index stores a commit ID for submodules.
            continue

        path = Path(os.fsdecode(relative_path))
        if _unsafe_file(path, _working_bytes(root / path), redact):
            return True

        staged = _git(root, "cat-file", "blob", object_id.decode("ascii"))
        if _unsafe_file(path, staged, redact):
            return True
    if include_candidates:
        candidates = _git(root, "ls-files", "--others", "--exclude-standard", "-z")
        for relative_path in filter(None, candidates.split(b"\0")):
            path = Path(os.fsdecode(relative_path))
            if _unsafe_file(path, _working_bytes(root / path), redact):
                return True
        values = redact.dotenv_values
        # Retain enough bytes to catch a literal or invite prefix across chunks.
        overlap = max(len(SLACK_INVITE_PREFIX), max(map(len, values), default=1) - 1)
        ignored = _git(root, "ls-files", "--others", "--ignored", "--exclude-standard", "-z")
        for relative_path in filter(None, ignored.split(b"\0")):
            path = Path(os.fsdecode(relative_path))
            if path == Path(".env"):
                # The ignored root dotenv is the source of the values being scanned.
                continue
            if _is_json_report(path):
                if _unsafe_file(path, _working_bytes(root / path), redact):
                    return True
                continue
            if _contains_private_file(
                root / path, values, overlap, scan_slack=SOURCE_DOCS not in path.parents
            ):
                return True
    return False


def main(root: Path = REPO_ROOT) -> int:
    try:
        found = has_secret(root, include_candidates=True)
    except (OSError, subprocess.CalledProcessError, ValueError):
        print("Secret scan could not complete. Details are hidden.", file=sys.stderr)
        return 2
    if found:
        print("Secret found in project files. Matched content is hidden.", file=sys.stderr)
        return 1
    print("Secret scan passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
