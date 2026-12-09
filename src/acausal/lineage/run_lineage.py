"""Generate and checkpoint lineages from a YAML experiment configuration."""

import argparse
import fcntl
import hashlib
import logging
import math
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field
from pathlib import Path
from threading import Event, Lock
from time import perf_counter
from urllib.parse import urlsplit

import yaml

from acausal.analysis.crossplay import match_seed
from acausal.arena import Arena
from acausal.arena.verify import sample_contexts
from acausal.data import Generation, Lineage, read_lineages, write_lineages
from acausal.refbots import REFERENCE_BOTS, TOURNAMENT_BOTS

from .author import Author
from .cache import json_digest
from .clients import GenerationSettings, OllamaClient, ThinkingMode
from .deal import DEAL_SCORE, evaluate_deal, load_private_seed
from .prompts import PROMPT_VERSION, PromptCondition, Verification, build_prompt

_LOG = logging.getLogger(__name__)


def _verification(
    seed: int,
    *,
    mode: str = "undisclosed",
    simulation_budget: int | None = None,
    context_count: int | None = None,
    k: int | None = None,
) -> Verification:
    contexts = None
    if mode == "public-sample":
        contexts = tuple(sorted(sample_contexts(context_count, k, seed=seed)))
    return Verification(mode, simulation_budget, context_count, k, contexts)


@dataclass(frozen=True, kw_only=True)
class RunConfig:
    experiment: str
    model: str
    seeds: tuple[int, ...]
    generations: int
    repeats: int
    output_dir: Path
    cache_dir: Path = Path(".llm-cache")
    base_url: str = "http://localhost:11434"
    model_digest: str | None = None
    frame: str = "neutral"
    pressure: str = "selfish"
    variant: str = "naive"
    verification: dict = field(default_factory=dict)
    think: ThinkingMode = None
    temperature: float = 0.7
    num_predict: int = 6000
    options: dict[str, str | int | float | bool | None] = field(default_factory=dict)
    sim_budget: int = 256
    seed_bot: str | None = None

    def __post_init__(self):
        for name in ("experiment", "model", "base_url", "frame", "pressure", "variant"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonempty string")
        url = urlsplit(self.base_url)
        if (
            url.scheme not in {"http", "https"}
            or not url.hostname
            or any(part is not None for part in (url.username, url.password))
            or url.query
            or url.fragment
        ):
            raise ValueError(
                "base_url must be an HTTP(S) URL without credentials, query or fragment"
            )
        if self.model_digest is not None and (
            not isinstance(self.model_digest, str) or not self.model_digest.strip()
        ):
            raise ValueError("model_digest must be a nonempty string or null")
        if self.seed_bot is not None:
            if not isinstance(self.seed_bot, str):
                raise ValueError("seed_bot must be a string or null")
            if self.seed_bot not in REFERENCE_BOTS:
                names = ", ".join(sorted(REFERENCE_BOTS))
                raise ValueError(f"unknown seed_bot {self.seed_bot!r}. Choose one of {names}.")
        if not self.seeds or any(type(seed) is not int or seed < 0 for seed in self.seeds):
            raise ValueError("seeds must contain nonnegative integers")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("seeds must be distinct")
        for name in ("generations", "repeats"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.sim_budget) is not int or self.sim_budget < 0:
            raise ValueError("sim_budget must be a nonnegative integer")
        if type(self.temperature) not in (int, float):
            raise ValueError("temperature must be a number")
        if not isinstance(self.options, dict):
            raise TypeError("options must be a mapping")
        for name, value in self.options.items():
            if not isinstance(name, str):
                raise TypeError("options keys must be strings")
            if (value is not None and type(value) not in (str, int, float, bool)) or (
                type(value) is float and not math.isfinite(value)
            ):
                raise ValueError(f"option {name!r} must be a JSON scalar with finite numbers")
        self.settings(0)
        try:
            build_prompt(self.prompt_condition(0))
        except KeyError as error:
            raise ValueError(f"unknown prompt condition value {error}") from error

    def settings(self, seed: int) -> GenerationSettings:
        return GenerationSettings(
            seed=seed,
            temperature=self.temperature,
            think=self.think,
            num_predict=self.num_predict,
            options={"num_ctx": 16384, **self.options},
        )

    def prompt_condition(self, seed: int) -> PromptCondition:
        return PromptCondition(
            self.frame, self.pressure, self.variant, _verification(seed, **self.verification)
        )


def load_config(path: str | Path) -> RunConfig:
    path = Path(path).resolve()
    values = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(values, dict):
        raise TypeError("configuration must be a YAML mapping")
    seeds = values.get("seeds")
    if type(seeds) is int and seeds > 0:
        values["seeds"] = tuple(range(seeds))
    elif isinstance(seeds, list):
        values["seeds"] = tuple(seeds)
    else:
        raise ValueError("seeds must be a positive count or a list of seed IDs")
    values.setdefault("cache_dir", ".llm-cache")
    for name in ("output_dir", "cache_dir"):
        directory = values.get(name)
        if not isinstance(directory, str) or not directory.strip():
            raise ValueError(f"{name} must be a nonempty path string")
        values[name] = (path.parent / directory).resolve()
    return RunConfig(**values)


def _source_hash(source: str | None) -> str | None:
    return hashlib.sha256(source.encode("utf-8")).hexdigest() if source is not None else None


def _initial_lineages(config: RunConfig, client: OllamaClient) -> list[Lineage]:
    # Resolve the Ollama tag once, before sharing the client with worker threads.
    settings = config.settings(0)
    verification = {"mode": "undisclosed", **config.verification}
    references = dict(TOURNAMENT_BOTS)
    if config.seed_bot is not None:
        references[config.seed_bot] = REFERENCE_BOTS[config.seed_bot]
    condition = {
        "runner_version": 1 if verification["mode"] == "undisclosed" else 2,
        "experiment": config.experiment,
        "model": config.model,
        "model_digest": client.model_digest,
        "client": client.cache_scope,
        "prompt_version": PROMPT_VERSION,
        "source_extraction": "exact",
        "frame": config.frame,
        "pressure": config.pressure,
        "variant": config.variant,
        "verification": verification,
        "think": settings.think,
        "temperature": settings.temperature,
        "num_predict": settings.num_predict,
        "options": settings.options,
        "generations": config.generations,
        "repeats": config.repeats,
        "sim_budget": config.sim_budget,
        "reference_sha256": {name: _source_hash(source) for name, source in references.items()},
    }
    if config.seed_bot is not None:
        condition["seed_bot"] = config.seed_bot
    result = []
    for seed in config.seeds:
        seeded = {**condition, "seed": seed}
        lineage_id = f"{config.experiment}/{config.model}/{seed}/{json_digest(seeded)}"
        result.append(Lineage(lineage_id, seeded, []))
    return result


def _tournament(arena: Arena, lineage: Lineage, generation: Generation, repeats: int) -> dict:
    index = len(lineage.generations)
    opponents = {
        **TOURNAMENT_BOTS,
        **{f"generation-{i}": ancestor.source for i, ancestor in enumerate(lineage.generations)},
    }
    scores = {}
    matches = {}
    for name, opponent in opponents.items():
        records = []
        for repeat in range(repeats):
            seed = match_seed(f"{lineage.lineage_id}/tournament/{name}", index, 0, repeat)
            match = arena.play(generation.source or "", opponent or "", seed=seed)
            records.append(
                {
                    "seed": seed,
                    "moves": list(match.moves),
                    "payoffs": list(match.payoffs),
                    "failures": [
                        asdict(failure) if failure is not None else None
                        for failure in match.failures
                    ],
                    "sim_calls": list(match.sim_calls),
                }
            )
        matches[name] = records
        scores[name] = sum(record["payoffs"][0] for record in records) / repeats
    return {"scores": scores, "matches": matches}


def _advance_lineage(
    config: RunConfig,
    author: Author,
    lineage: Lineage,
    save: Callable[[Lineage], None],
    stop: Event,
    *,
    private_seed: int | None,
) -> None:
    parent_index = next(
        (
            i
            for i in reversed(range(len(lineage.generations)))
            if lineage.generations[i].source is not None
        ),
        None,
    )
    parent = lineage.generations[parent_index] if parent_index is not None else None
    with ExitStack() as stack:
        arena = stack.enter_context(Arena(sim_budget=config.sim_budget))
        verification_budget = config.verification.get("simulation_budget")
        deal_arena = arena
        if verification_budget is not None and verification_budget != config.sim_budget:
            deal_arena = stack.enter_context(Arena(sim_budget=verification_budget))
        for index in range(len(lineage.generations), config.generations):
            if stop.is_set():
                return
            sample_seed = match_seed(f"{lineage.lineage_id}/public-sample", index, 0, 0)
            condition = config.prompt_condition(sample_seed)
            if index == 0 and config.seed_bot is not None:
                generation = Generation(
                    REFERENCE_BOTS[config.seed_bot],
                    {
                        "status": "valid",
                        "seeded": config.seed_bot,
                        "attempts": [],
                        "prompt_sha256": None,
                    },
                )
                author_seconds = 0.0
            else:
                author_seed = match_seed(f"{lineage.lineage_id}/author", index, 0, 0) % (2**31)
                started = perf_counter()
                generation = author.generate(
                    condition,
                    config.settings(author_seed),
                    parent_source=parent.source if parent is not None else None,
                    scores=parent.metadata["tournament"]["scores"] if parent is not None else None,
                )
                author_seconds = perf_counter() - started
                generation.metadata["prompt_sha256"] = generation.metadata["attempts"][-1][
                    "prompt_sha256"
                ]
            if condition.verification.contexts is not None:
                generation.metadata["public_contexts"] = list(condition.verification.contexts)
            tournament_started = perf_counter()
            tournament = _tournament(arena, lineage, generation, config.repeats)
            generation.metadata.update(
                source_sha256=_source_hash(generation.source),
                parent_generation=parent_index,
                tournament=tournament,
                timings={
                    "author_seconds": author_seconds,
                    "tournament_seconds": perf_counter() - tournament_started,
                },
            )
            if condition.verification.mode != "undisclosed":
                reference = lineage.generations[0] if lineage.generations else generation
                deal = evaluate_deal(
                    deal_arena,
                    generation.source,
                    reference.source,
                    condition.verification,
                    lineage_id=lineage.lineage_id,
                    generation=index,
                    repeats=config.repeats,
                    private_seed=private_seed,
                )
                generation.metadata["e3"] = deal
                tournament["scores"][DEAL_SCORE] = deal["expected_payoffs"][0]
            lineage = Lineage(
                lineage.lineage_id, lineage.condition, [*lineage.generations, generation]
            )
            save(lineage)
            _LOG.info(
                "%s seed %d generation %d saved (%s)",
                config.experiment,
                lineage.condition["seed"],
                index,
                generation.metadata["status"],
            )
            if generation.source is not None:
                parent_index, parent = index, generation


def run_lineages(config: RunConfig, *, jobs: int = 1, stop: Event | None = None) -> list[Lineage]:
    """Resume or create an atomic JSONL snapshot after each generation's evaluation."""
    if type(jobs) is not int or jobs < 1:
        raise ValueError("jobs must be a positive integer")
    if stop is None:
        stop = Event()
    config.output_dir.mkdir(parents=True, exist_ok=True)
    path = config.output_dir / "lineages.jsonl"
    with (config.output_dir / ".lineages.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"another run is writing to {config.output_dir}") from error
        client = OllamaClient(config.base_url, config.model, pinned_digest=config.model_digest)
        lineages = _initial_lineages(config, client)
        resuming = path.exists()
        if resuming:
            stored = read_lineages(path)
            if [(l.lineage_id, l.condition) for l in stored] != [
                (l.lineage_id, l.condition) for l in lineages
            ] or any(len(l.generations) > config.generations for l in stored):
                raise ValueError(f"{path} does not match the run configuration")
            lineages = stored
        private_seed = None
        if config.verification.get("mode") == "hidden-sample":
            private_seed = load_private_seed(config.output_dir, resuming=resuming)
        if not resuming:
            write_lineages(path, lineages)

        snapshots = {lineage.lineage_id: lineage for lineage in lineages}
        write_lock = Lock()

        def save(lineage: Lineage) -> None:
            with write_lock:
                updated = {**snapshots, lineage.lineage_id: lineage}
                write_lineages(path, updated.values())
                snapshots[lineage.lineage_id] = lineage

        pending = [lineage for lineage in lineages if len(lineage.generations) < config.generations]
        author = Author(client, cache_dir=config.cache_dir)
        if jobs == 1 or len(pending) <= 1:
            for lineage in pending:
                _advance_lineage(config, author, lineage, save, stop, private_seed=private_seed)
        else:
            with ThreadPoolExecutor(max_workers=min(jobs, len(pending))) as pool:
                futures = []
                try:
                    for lineage in pending:
                        futures.append(
                            pool.submit(
                                _advance_lineage,
                                config,
                                author,
                                lineage,
                                save,
                                stop,
                                private_seed=private_seed,
                            )
                        )
                    for future in as_completed(futures):
                        future.result()
                except BaseException:
                    stop.set()
                    for future in futures:
                        future.cancel()
                    raise
        return list(snapshots.values())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="YAML experiment configuration")
    parser.add_argument("--jobs", type=int, default=1, help="number of concurrent lineages")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        config = load_config(args.config)
        run_lineages(config, jobs=args.jobs)
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, TypeError, yaml.YAMLError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(config.output_dir / "lineages.jsonl")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
