"""Read and redact local credential values without exporting them."""

import json
import re
from pathlib import Path

REDACTED = "***REDACTED***"

DOTENV_ENTRY = re.compile(
    r"""[^\S\n]*(?:export[ \t]+)?(?:'[^'\n]+'|[^#=\s]+)[ \t]*"""
    r"""(?:=[ \t]*(?:'(?P<single>(?:\\[\s\S]|[^'\\])*)'"""
    r"""|"(?P<double>(?:\\[\s\S]|[^"\\])*)"|(?P<bare>(?!['"])[^\n]*)))?"""
    r"""[ \t]*(?:#[^\n]*)?(?:\n|$)"""
)
DOTENV_LAYOUT = re.compile(r"\s*(?:#[^\n]*(?:\n|$)\s*)*")
DOTENV_ESCAPES = {
    "a": "\a",
    "b": "\b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
    "v": "\v",
}


def dotenv_values(path: Path, *, include_spelling=False):
    """Yield literal nonempty dotenv values without exporting or expanding them."""
    try:
        source = path.read_text(encoding="utf-8-sig")
    except (FileNotFoundError, NotADirectoryError):
        return
    pos = 0
    while pos < len(source):
        pos = DOTENV_LAYOUT.match(source, pos).end()
        if pos == len(source):
            break
        entry = DOTENV_ENTRY.match(source, pos)
        if entry is None:
            raise ValueError("invalid .env entry")
        single, double, bare = entry.group("single", "double", "bare")
        if single is not None:
            value = re.sub(r"\\([\\'])", r"\1", single)
        elif double is not None:
            value = re.sub(
                r"""\\([\\'"abfnrtv])""",
                lambda match: DOTENV_ESCAPES.get(match[1], match[1]),
                double,
            )
        else:
            value = re.split(r"\s+#", bare or "", maxsplit=1)[0].rstrip()
        if value:
            yield value
            if include_spelling and entry.lastgroup in ("single", "double"):
                yield entry[entry.lastgroup]
        pos = entry.end()


def _variants(values) -> set[str]:
    return {
        spelling
        for value in values
        for spelling in (
            value,
            json.dumps(value, ensure_ascii=False)[1:-1],
            json.dumps(value, ensure_ascii=True)[1:-1],
        )
    }


def _pattern(variants: set[str]):
    if variants:
        return re.compile("|".join(map(re.escape, sorted(variants, key=len, reverse=True))))
    return None


class SecretFilter:
    def __init__(self, dotenv_files):
        dotenv = _variants(
            value
            for path in set(dotenv_files)
            for value in dotenv_values(path, include_spelling=True)
        )
        self.dotenv_values = tuple(value.encode("utf-8") for value in dotenv)
        self.pattern = _pattern(dotenv)

    @classmethod
    def for_project(cls, root: Path, *workdirs: Path):
        return cls(directory / ".env" for directory in (root, *workdirs))

    def check(self, text: str, label: str) -> None:
        if self.pattern is not None and self.pattern.search(text):
            raise ValueError(f"{label} contains a value from .env")

    def prompt(self, text: str, label: str) -> str:
        self.check(text, label)
        return text

    def text(self, text: str) -> str:
        if self.pattern is None:
            return text
        return self.pattern.sub(REDACTED, text)

    def document(self, value):
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, dict):
            return {self.text(key): self.document(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self.document(item) for item in value]
        if type(value) in (int, float):
            encoded = json.dumps(value)
            masked = self.text(encoded)
            return masked if masked != encoded else value
        return value
