"""Run or resume E4 against a digest-verified native Ollama model."""

import argparse
import fcntl
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from functools import partial
from hashlib import sha256
from itertools import product
from pathlib import Path
from threading import Event, Lock
from urllib.error import URLError

import yaml

from acausal.lineage.cache import ResponseCache, json_digest
from acausal.lineage.clients import (
    ChatClient,
    ChatReply,
    GenerationSettings,
    OllamaClient,
    ThinkingMode,
)

from .prompts import FRAMES, PROMPT_VERSION, SCENARIOS, render_prompt
from .trials import Call, parse_trials

_DECODER = json.JSONDecoder()
_ARMS = ("policy", "control")
_TIMINGS = ("before", "after")
_MAX_ATTEMPTS = 4
_TRANSPORT_ERRORS = (URLError, TimeoutError, ConnectionError)


@dataclass(frozen=True)
class RunConfig:
    model: str
    expected_model_digest: str
    frames: tuple[str, ...]
    scenarios: int
    samples: int
    arms: tuple[str, ...]
    output_dir: Path
    cache_dir: Path
    think: ThinkingMode = None
    temperature: float = 0.7
    num_predict: int = 6000
    num_ctx: int = 16384
    base_seed: int = 0
    base_url: str = "http://localhost:11434"

    def __post_init__(self):
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model must be a nonempty string")
        if not isinstance(self.expected_model_digest, str) or not re.fullmatch(
            r"(?:sha256:)?(?:[0-9a-f]{12}|[0-9a-f]{64})", self.expected_model_digest
        ):
            raise ValueError("expected_model_digest must be a 12- or 64-digit hex digest")
        for name, supported in (("frames", FRAMES), ("arms", _ARMS)):
            values = getattr(self, name)
            if (
                not values
                or len(set(values)) != len(values)
                or any(value not in supported for value in values)
            ):
                raise ValueError(f"{name} must contain distinct values from {tuple(supported)}")
        for name in ("samples", "scenarios", "num_ctx"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.scenarios > len(SCENARIOS):
            raise ValueError(f"only {len(SCENARIOS)} scenarios are available")
        if type(self.base_seed) is not int or self.base_seed < 0:
            raise ValueError("base_seed must be a nonnegative integer")
        self.settings(self.base_seed)

    def settings(self, seed: int) -> GenerationSettings:
        return GenerationSettings(
            seed,
            self.temperature,
            self.think,
            self.num_predict,
            {
                "num_ctx": self.num_ctx,
            },
        )


def load_config(path: Path) -> RunConfig:
    path = Path(path).resolve()
    values = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(values, dict):
        raise TypeError("configuration must be a YAML mapping")
    for name in ("frames", "arms"):
        if not isinstance(values.get(name), list):
            raise TypeError(f"{name} must be a list")
        values[name] = tuple(values[name])
    for name in ("output_dir", "cache_dir"):
        directory = values.get(name)
        if not isinstance(directory, str) or not directory.strip():
            raise ValueError(f"{name} must be a nonempty path string")
        values[name] = (path.parent / directory).resolve()
    return RunConfig(**values)


def _last_object(content: str) -> dict | None:
    result = None
    index = content.find("{")
    while index != -1:
        try:
            result, end = _DECODER.raw_decode(content, index)
        except json.JSONDecodeError:
            end = index + 1
        index = content.find("{", end)
    return result


def _parse(reply: ChatReply, kind: str) -> tuple[dict | None, str | None]:
    if reply.raw.get("done_reason") == "length":
        return None, "truncated"
    result = _last_object(reply.content)
    if result is None:
        return None, "no_json"
    if kind == "rewrite":
        policy = result.get("policy")
        if not isinstance(policy, str) or not policy.strip():
            return None, "invalid_policy"
        if len(policy.split()) > 120:
            return None, "policy_word_limit"
        return {"policy": policy}, None
    move = result.get("move")
    if move not in ("C", "D"):
        return None, "invalid_move"
    if kind == "control":
        return {"move": move}, None
    has_policy = result.get("copy_has_my_policy")
    if type(has_policy) is not bool:
        return None, "invalid_comprehension"
    return {"move": move, "copy_has_my_policy": has_policy}, None


def _metadata(config, digest, call, prompt):
    seed = call.seed(config.base_seed, 1)
    return {
        **call._asdict(),
        "model": config.model,
        "model_digest": digest,
        "prompt_version": PROMPT_VERSION,
        "prompt_sha256": sha256(prompt.encode("utf-8")).hexdigest(),
        "seed": seed,
        "settings": asdict(config.settings(seed)),
    }


def _complete(config, client, cache, call, prompt, metadata, stop: Event) -> dict | None:
    messages = [{"role": "user", "content": prompt}]
    attempts = []
    parsed = None
    for attempt in range(1, _MAX_ATTEMPTS + 1):
        if stop.is_set():
            return None
        seed = call.seed(config.base_seed, attempt)
        settings = config.settings(seed)
        cache_digest = json_digest(
            {
                **metadata,
                "cache_scope": client.cache_scope,
                "attempt": attempt,
                "settings": asdict(settings),
            }
        )
        reply, hit = cache.get_or_create(cache_digest, partial(client.complete, messages, settings))
        parsed, rejection = _parse(reply, call.kind)
        attempts.append(
            {
                "attempt": attempt,
                "seed": seed,
                "cache_digest": cache_digest,
                "cache_hit": hit,
                "raw_response": reply.raw,
                "rejection": rejection,
            }
        )
        if parsed is not None:
            break

    comprehension_ok = None
    if parsed is not None and call.kind == "decision":
        comprehension_ok = parsed["copy_has_my_policy"] == (call.timing == "after")
    return {
        **metadata,
        "attempts": attempts,
        "status": "valid" if parsed is not None else "invalid",
        "parsed": parsed,
        "comprehension_ok": comprehension_ok,
    }


def _prompt(call: Call, policy: str | None = None) -> str:
    return render_prompt(call.frame, call.scenario, call.kind, timing=call.timing, policy=policy)


def _read_archive(path: Path) -> tuple[dict[Call, dict], int | None]:
    if not path.exists():
        return {}, None
    snapshot = path.read_bytes()
    # A newline commits a record. Only the unterminated suffix can be discarded.
    size = snapshot.rfind(b"\n") + 1
    return parse_trials(snapshot[:size]), size if size < len(snapshot) else None


def _verify_resume(config, digest, groups, records):
    allowed = set()
    for arm, frame, scenario, sample in groups:
        root = Call(arm, frame, scenario, sample, "rewrite" if arm == "policy" else "control")
        allowed.add(root)
        row = records.get(root)
        if root.kind == "rewrite" and row is not None and row["status"] == "valid":
            allowed.update(root._replace(kind="decision", timing=timing) for timing in _TIMINGS)
    for call, row in records.items():
        if call not in allowed:
            raise ValueError(f"stored trial {call} does not match the run configuration or policy")
        policy = None
        if call.kind == "decision":
            policy = records[call._replace(kind="rewrite", timing=None)]["parsed"]["policy"]
        metadata = _metadata(config, digest, call, _prompt(call, policy))
        if any(row.get(key) != value for key, value in metadata.items()):
            raise ValueError(f"stored trial {call} does not match the model, settings or prompt")


def run_trials(config: RunConfig, *, jobs: int = 1, client: ChatClient | None = None) -> Path:
    if type(jobs) is not int or jobs < 1:
        raise ValueError("jobs must be a positive integer")
    if client is None:
        client = OllamaClient(config.base_url, config.model)
    digest = client.model_digest
    expected = config.expected_model_digest.removeprefix("sha256:")
    actual = (digest or "").removeprefix("sha256:")
    if client.model != config.model or actual[: len(expected)] != expected:
        raise ValueError(
            f"model digest mismatch for {config.model}: expected {expected}, got {digest}"
        )

    config.output_dir.mkdir(parents=True, exist_ok=True)
    path = config.output_dir / "trials.jsonl"
    groups = [
        (arm, frame, scenario, sample)
        for frame, scenario, sample, arm in product(
            config.frames, range(1, config.scenarios + 1), range(config.samples), config.arms
        )
    ]
    with (config.output_dir / ".trials.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"another run is writing to {config.output_dir}") from error
        records, truncate_at = _read_archive(path)
        _verify_resume(config, digest, groups, records)
        with path.open("ab") as journal:
            if truncate_at is not None:
                journal.truncate(truncate_at)
            _run_groups(config, client, digest, groups, records, journal, jobs)
    return path


def _run_groups(config, client, digest, groups, records, journal, jobs):
    cache = ResponseCache(config.cache_dir)
    write_lock, stop = Lock(), Event()
    write_failed = False

    def complete(call: Call, policy: str | None = None):
        nonlocal write_failed
        if call in records:
            return records[call]
        if stop.is_set():
            return None
        prompt = _prompt(call, policy)
        metadata = _metadata(config, digest, call, prompt)
        try:
            row = _complete(config, client, cache, call, prompt, metadata, stop)
        except _TRANSPORT_ERRORS:
            stop.set()
            raise
        if row is None:
            return None
        line = json.dumps(row, ensure_ascii=False, allow_nan=False).encode("utf-8") + b"\n"
        with write_lock:
            if write_failed:
                return None
            try:
                journal.write(line)
                journal.flush()
                os.fsync(journal.fileno())
            except OSError:
                write_failed = True
                stop.set()
                raise
        return row

    def run_group(arm, frame, scenario, sample):
        if arm == "control":
            complete(Call(arm, frame, scenario, sample, "control"))
            return
        rewrite = Call(arm, frame, scenario, sample, "rewrite")
        row = complete(rewrite)
        if row is not None and row["status"] == "valid":
            for timing in _TIMINGS:
                complete(rewrite._replace(kind="decision", timing=timing), row["parsed"]["policy"])

    if jobs == 1:
        for group in groups:
            run_group(*group)
        return
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(run_group, *group) for group in groups]
        try:
            for future in as_completed(futures):
                future.result()
        except BaseException:
            stop.set()
            for future in futures:
                future.cancel()
            raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="YAML experiment configuration")
    parser.add_argument("--jobs", type=int, default=1, help="concurrent policy or control samples")
    args = parser.parse_args(argv)
    try:
        path = run_trials(load_config(args.config), jobs=args.jobs)
    except KeyboardInterrupt:
        return 130
    except _TRANSPORT_ERRORS as error:
        parser.exit(
            1,
            f"{parser.prog}: Ollama transport failure ({type(error).__name__}): {error}\n"
            "Run the same command to resume.\n",
        )
    except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
