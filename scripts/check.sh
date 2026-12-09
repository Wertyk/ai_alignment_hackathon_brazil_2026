#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

uv sync --locked
uv run --no-sync ruff check src tools tests scripts
uv run --no-sync ruff format --check src tools tests scripts
uv run --no-sync pytest

figure_input=
for candidate in results/*/*/summary.json results/e4/son-of-cdt/trials.jsonl; do
    if [[ -f "$candidate" ]]; then
        figure_input="$candidate"
        break
    fi
done
if [[ -f src/acausal/analysis/figures.py && -n "$figure_input" ]]; then
    uv run --no-sync python -m acausal.analysis.figures --check
else
    echo "Skipping figures check (requires the figures module and frozen lineage summaries or E4 trials)."
fi

if [[ -f paper/writeup.typ ]]; then
    scratch="$(mktemp -d "${TMPDIR:-/tmp}/acausal-check-XXXXXXXX")"
    trap 'rm -rf -- "$scratch"' EXIT
    pdf="$scratch/writeup.pdf"
    typst_options=(--root . --ignore-system-fonts)
    if [[ ! -f paper/numbers.json ]]; then
        typst_options+=(--input numbers=/tests/fixtures/paper/numbers.synthetic.json)
    fi
    typst compile paper/writeup.typ "$pdf" "${typst_options[@]}"
    metadata="$(LC_ALL=C pdfinfo "$pdf")"
    pages="$(awk '/^Pages:/ { print $2 }' <<< "$metadata")"
    case "$pages" in
        1|2) echo "PDF check passed ($pages pages)." ;;
        *) echo "PDF check failed (expected 1 or 2 pages, got ${pages:-no page count})." >&2
           exit 1 ;;
    esac
else
    echo "Skipping PDF check (paper/writeup.typ is missing)."
fi

uv run --no-sync python -m tools.secret_scan
