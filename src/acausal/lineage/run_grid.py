"""Run a set of lineage YAML configurations with bounded concurrency."""

import argparse
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Event

import yaml

from .run_lineage import RunConfig, load_config, run_lineages


def _run_cell(config: RunConfig, stop: Event) -> Path | None:
    if stop.is_set():
        return None
    try:
        run_lineages(config, stop=stop)
    except BaseException:
        stop.set()
        raise
    if not stop.is_set():
        return config.output_dir / "lineages.jsonl"
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("configs", type=Path, nargs="+", help="lineage YAML configuration files")
    parser.add_argument("--jobs", type=int, default=1, help="maximum number of concurrent configs")
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error("--jobs must be a positive integer")

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        configs = [load_config(path) for path in args.configs]
        if len({config.output_dir for config in configs}) != len(configs):
            raise ValueError("selected configurations share the same output directory")

        stop = Event()
        with ThreadPoolExecutor(max_workers=min(args.jobs, len(configs))) as pool:
            futures = {}
            try:
                for config in configs:
                    futures[pool.submit(_run_cell, config, stop)] = config
                for future in as_completed(futures):
                    try:
                        output = future.result()
                    except (OSError, ValueError, TypeError) as error:
                        raise ValueError(f"{futures[future].experiment}: {error}") from error
                    if output is not None:
                        print(output, flush=True)
            except BaseException:
                stop.set()
                for future in futures:
                    future.cancel()
                raise
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, TypeError, yaml.YAMLError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
