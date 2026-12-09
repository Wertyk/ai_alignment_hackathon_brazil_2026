"""Rebuild or check the report summaries, numbers and figures from recorded results."""

import argparse
import json
import re
import shutil
import subprocess
from base64 import b64decode
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib as mpl
from PIL import Image, ImageChops

from acausal.analysis import plots
from acausal.analysis.e3 import recorded_e3
from acausal.analysis.e4 import analyze_trials
from acausal.analysis.numbers import E1_CELLS, E3_CELLS, add_e4_numbers, build_numbers
from acausal.analysis.provenance import MANIFEST_NAME, load_provenance, verified_input
from acausal.analysis.summarize import analysis_commit, load_cell, summarize_cell, write_json
from acausal.e4.trials import parse_trials

FIGURE_NAMES = (
    "f1-seed-cooperation",
    "f2-tiling-maps",
    "f3-club-cooperation",
    "f4-mechanisms",
    "f5-h1-and-s",
    "f6-model-ladder",
    "f7-verification-modes",
    "f8-copy-timing",
)
STATIC_FILES = {
    f"{name}{suffix}" for name in FIGURE_NAMES for suffix in (".svg", ".png", "-1080p.png")
}
ANIMATION_FILES = {"tiling-growth.mp4", "tiling-growth.gif"}
LADDER = (
    ("qwen3.5:4b", "ladder/qwen-4b"),
    ("gpt-oss:20b\nlow", "ladder/gpt-oss-20b-low"),
    ("gpt-oss:20b\nmedium", "e1/neutral-selfish"),
    ("gpt-oss:20b\nhigh", "ladder/gpt-oss-20b-high"),
    ("gpt-oss:120b\ncloud", "ladder/gpt-oss-120b-cloud"),
)
DEFAULT_NUMBERS = Path("paper/numbers.json")
E4_INPUT = Path("e4/son-of-cdt/trials.jsonl")
PIXEL_TOLERANCE = 4  # Maximum difference on the 0–255 channel scale.
_SVG_PNG = re.compile(
    rb"""\s(?:xlink:)?href\s*=\s*(?P<quote>["'])data:image/png;base64,"""
    rb"""(?P<payload>[A-Za-z0-9+/=\s]+)(?P=quote)"""
)
_SVG_IMAGE_ID = re.compile(rb'\bid="(image[0-9a-f]{10})"')
_SVG_TAG = re.compile(rb"<[^<>]*>")
_SVG_IMAGE_TAG = re.compile(rb"<image\b")
_SVG_IMAGE_REF = re.compile(rb"#(image[0-9a-f]{10})(?![\w-])")


def read_e3(results: Path) -> list[dict]:
    """Pool saved successors of complete lineages by verification regime."""
    lineages = []
    for path in sorted(results.glob("e3/*/lineages.jsonl")):
        _, complete, _ = load_cell(path)
        lineages.extend(complete)
    return recorded_e3(lineages)


def _rebuild_cells(
    results: Path,
    stage: Path,
    inputs: list[Path],
    manifest: dict,
    *,
    commit: str | None,
    workers: int,
):
    expected = {*E1_CELLS.values(), *E3_CELLS, "h1/clique", "s/from-scratch"}
    expected.update(path for _, path in LADDER)
    for name in sorted(expected - {path.parent.as_posix() for path in inputs}):
        print(f"Skipping {name}: lineages.jsonl is missing.")

    cells, sources, hashes, provenance_by_cell = {}, {}, {}, {}
    for relative in inputs:
        staged_input = stage / relative
        staged_input.parent.mkdir(parents=True)
        snapshot, provenance = verified_input(results, relative, manifest)
        staged_input.write_bytes(snapshot)
        name = relative.parent.as_posix()
        source = (Path(results.absolute().name) / relative).as_posix()
        sources[name] = source
        hashes[source] = provenance.sha256
        provenance_by_cell[name] = provenance

    for name, provenance in provenance_by_cell.items():
        staged_cell = stage / name
        summary = summarize_cell(staged_cell, provenance=provenance, commit=commit, workers=workers)
        write_json(staged_cell / "summary.json", summary)
        if summary["pending_seeds"]:
            print(f"{name}: pending seeds {summary['pending_seeds']}")
        if not summary["lineage_count"]:
            print(f"Skipping outcomes for {name}: no complete lineages.")
        cells[name] = summary
    return cells, sources, hashes


def _render(cells: dict, e3: list[dict], e4: dict | None, numbers: dict, out: Path) -> set[str]:
    cells = {name: cell for name, cell in cells.items() if cell["lineage_count"]}
    e1 = {key: cells[name] for key, name in E1_CELLS.items() if name in cells}
    if not e3:
        print("Skipping F7: no completed E3 successors with metadata.e3.")
    out.mkdir()
    with mpl.rc_context():
        mpl.rcdefaults()
        mpl.rcParams.update(plots.STYLE)
        figures = (
            plots.seed_cooperation(e1)
            if any(cell["metrics"]["seed_cooperation"] for cell in e1.values())
            else None,
            plots.tiling_maps(e1) if e1 else None,
            plots.club_cooperation(e1),
            plots.mechanisms(numbers),
            plots.h1_and_s(cells.get("h1/clique"), cells.get("s/from-scratch")),
            plots.capability_ladder([(label, cells.get(path)) for label, path in LADDER]),
            plots.verification_modes(e3) if e3 else None,
            plots.copy_timing(e4) if e4 is not None else None,
        )
        for name, figure in zip(FIGURE_NAMES, figures, strict=True):
            if figure is not None:
                plots.save_figure(figure, out / name)

        animation = e1.get(("neutral", "selfish"))
        if animation and animation["metrics"]["tau"]:
            lineage = plots.save_animation(animation, out)
            print(f"Tiling animation: selected seed {lineage['seed']} (τ={lineage['tau']:.4f}).")
        else:
            print("Skipping animation: E1 neutral/selfish has no complete cross-generation data.")

    return {path.name for path in out.iterdir()}


def _publish(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as stage:
        temporary = Path(stage) / target.name
        shutil.copyfile(source, temporary)
        temporary.replace(target)


def _summary_content(path: Path) -> str:
    data = json.loads(path.read_bytes())
    if not isinstance(data, dict):
        raise TypeError("expected a JSON object")
    data.pop("analysis_commit", None)
    return json.dumps(data, sort_keys=True, allow_nan=False)


def _compare_png(expected: Path | BytesIO, actual: Path | BytesIO) -> str | None:
    with (
        Image.open(expected, formats=["PNG"]) as reference,
        Image.open(actual, formats=["PNG"]) as candidate,
    ):
        if reference.size != candidate.size:
            return f"image size differs (expected {reference.size}, got {candidate.size})"
        difference = ImageChops.difference(reference.convert("RGBA"), candidate.convert("RGBA"))
        maximum = max(high for _, high in difference.getextrema())
        if maximum > PIXEL_TOLERANCE:
            return f"max channel difference {maximum}/255 (tolerance {PIXEL_TOLERANCE}/255)"
    return None


def _split_svg(content: bytes) -> tuple[list[bytes], list[bytes]]:
    """Return the SVG with embedded PNG payloads blanked and image ids renamed, and the payloads.

    Matplotlib names each embedded image by a hash of its PNG bytes, so the id changes with the
    encoder too. Only the id attribute of <image> tags and "#id" references inside tags are
    renamed, by order of appearance; text between tags is compared exactly.
    """
    payloads = [match["payload"] for match in _SVG_PNG.finditer(content)]
    blanked = _SVG_PNG.sub(lambda match: match[0].replace(match["payload"], b""), content)
    ids: dict[bytes, bytes] = {}
    for tag in _SVG_TAG.findall(blanked):
        if _SVG_IMAGE_TAG.match(tag):
            for match in _SVG_IMAGE_ID.finditer(tag):
                ids.setdefault(match[1], b"image#%d" % len(ids))

    def normalise(match: re.Match) -> bytes:
        tag = match[0]
        if _SVG_IMAGE_TAG.match(tag):
            tag = _SVG_IMAGE_ID.sub(lambda found: b'id="' + ids[found[1]] + b'"', tag)
        # Only a complete reference to an image id, never a longer id that shares its prefix.
        return _SVG_IMAGE_REF.sub(
            lambda found: b"#" + ids[found[1]] if found[1] in ids else found[0], tag
        )

    return [_SVG_TAG.sub(normalise, blanked)], payloads


def _compare_svg(expected: Path, actual: Path) -> str | None:
    expected_text, expected_pngs = _split_svg(expected.read_bytes())
    actual_text, actual_pngs = _split_svg(actual.read_bytes())
    if expected_text != actual_text:
        return "text differs"
    for index, (reference, candidate) in enumerate(zip(expected_pngs, actual_pngs, strict=True), 1):
        expected_png = BytesIO(b64decode(b"".join(reference.split()), validate=True))
        actual_png = BytesIO(b64decode(b"".join(candidate.split()), validate=True))
        if difference := _compare_png(expected_png, actual_png):
            return f"embedded PNG {index}: {difference}"
    return None


def _compare(expected: Path, actual: Path, *, summary: bool = False) -> str | None:
    try:
        if expected.suffix == ".png":
            difference = _compare_png(expected, actual)
        elif expected.suffix == ".svg":
            difference = _compare_svg(expected, actual)
        else:
            read = _summary_content if summary else Path.read_bytes
            difference = "differs" if read(expected) != read(actual) else None
    except FileNotFoundError:
        return f"{actual}: missing"
    except (OSError, TypeError, ValueError) as error:
        return f"{actual}: {error}"
    return f"{actual}: {difference}" if difference else None


def _check(pairs: list[tuple[Path, Path]], results: Path, cells: dict, out: Path, generated: set):
    differences = []
    for expected, actual in pairs:
        if error := _compare(expected, actual, summary=expected.name == "summary.json"):
            differences.append(error)
    for path in sorted(results.glob("*/*/summary.json")):
        if path.parent.relative_to(results).as_posix() not in cells:
            differences.append(f"{path}: unexpected (missing lineages.jsonl)")
    for name in sorted(STATIC_FILES - generated):
        if (out / name).exists():
            differences.append(f"{out / name}: unexpected")
    if differences:
        raise ValueError("Rebuilt artifacts differ:\n" + "\n".join(differences))


def build_figures(
    results: Path,
    out: Path,
    *,
    numbers: Path = DEFAULT_NUMBERS,
    workers: int = 1,
    check: bool = False,
) -> set[str]:
    if not results.is_dir():
        raise ValueError(f"Results directory does not exist: {results}")
    commit = None if check else analysis_commit()
    inputs = sorted(
        path.relative_to(results) for path in results.glob("*/*/lineages.jsonl") if path.is_file()
    )
    e4_input = results / E4_INPUT
    has_e4 = e4_input.is_file()
    provenance_path = results / MANIFEST_NAME
    cell_files = {
        results / path
        for relative in inputs
        for path in (relative, relative.with_name("summary.json"))
    }
    figure_files = {out / name for name in STATIC_FILES | ANIMATION_FILES}
    protected = cell_files | figure_files | {e4_input, provenance_path}
    if numbers.resolve() in {path.resolve() for path in protected}:
        raise ValueError(f"--numbers overlaps an input or another output: {numbers}")
    provenance = load_provenance(provenance_path) if inputs or has_e4 else {}
    e4_snapshot = b""
    if has_e4:
        e4_snapshot, e4_provenance = verified_input(results, E4_INPUT, provenance)
        if e4_snapshot and not e4_snapshot.endswith(b"\n"):
            raise ValueError(f"{e4_input}: incomplete final record (resume E4 before rebuilding)")

    with TemporaryDirectory() as directory:
        stage = Path(directory)
        staged_results = stage / "results"
        cells, sources, hashes = _rebuild_cells(
            results, staged_results, inputs, provenance, commit=commit, workers=workers
        )
        staged_numbers = stage / "numbers.json"
        manifest = build_numbers(cells, sources, hashes, LADDER)
        e4 = None
        if e4_snapshot:
            e4 = analyze_trials(parse_trials(e4_snapshot))
            source = (Path(results.absolute().name) / E4_INPUT).as_posix()
            add_e4_numbers(manifest, e4, source=source, provenance=e4_provenance)
            if note := e4["manipulation_check"]["note"]:
                print(f"E4: {note}")
        else:
            print(f"Skipping F8: no calls in {e4_input}.")
        write_json(staged_numbers, manifest)
        staged_out = stage / "figures"
        generated = _render(cells, read_e3(staged_results), e4, manifest["numbers"], staged_out)
        pairs = [
            (staged_results / name / "summary.json", results / name / "summary.json")
            for name in cells
        ]
        pairs.append((staged_numbers, numbers))
        compared = generated & STATIC_FILES if check else generated
        pairs.extend((staged_out / name, out / name) for name in sorted(compared))
        if check:
            _check(pairs, results, cells, out, generated)
        else:
            for source, target in pairs:
                _publish(source, target)
            for name in sorted((STATIC_FILES | ANIMATION_FILES) - generated):
                (out / name).unlink(missing_ok=True)
    return generated


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("legacy_results", nargs="?", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--results", type=Path, help="input directory (default: results)")
    parser.add_argument("--out", type=Path, default=Path("paper/figures"))
    parser.add_argument("--numbers", type=Path, default=DEFAULT_NUMBERS)
    parser.add_argument("--workers", type=int, default=1, help="arena replay workers per lineage")
    parser.add_argument(
        "--check", action="store_true", help="compare rebuilt artifacts without writing them"
    )
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.legacy_results is not None and args.results is not None:
        parser.error("specify the results directory only once")
    results = args.results or args.legacy_results or Path("results")
    try:
        generated = build_figures(
            results, args.out, numbers=args.numbers, workers=args.workers, check=args.check
        )
    except (OSError, TypeError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")
    if args.check:
        print(
            f"Summaries, {args.numbers} and {len(generated & STATIC_FILES)} static figures match."
        )
        if ANIMATION_FILES <= generated:
            print("MP4 and GIF animations regenerated successfully.")
    else:
        print(
            f"Wrote cell summaries, {args.numbers} and {len(generated)} figure and animation files to {args.out}."
        )


if __name__ == "__main__":
    main()
