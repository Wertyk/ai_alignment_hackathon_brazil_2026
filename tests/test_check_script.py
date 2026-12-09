import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def check_project(tmp_path, monkeypatch):
    project = tmp_path / "project"
    (project / "scripts").mkdir(parents=True)
    shutil.copyfile(ROOT / "scripts/check.sh", project / "scripts/check.sh")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    trace = tmp_path / "trace"
    for name, body in {
        "uv": "",
        "typst": '[[ $1 == compile && -f $2 ]] || exit 99\ntouch "$3"\n',
        "pdfinfo": '[[ -f $1 ]] || exit 99\nprintf "Pages: %s\\n" "$PAGES"\n',
    }.items():
        tool = bin_dir / name
        tool.write_text(
            "#!/usr/bin/env bash\n" + f'printf "%s\\n" "{name} $*" >> "$TRACE"\n' + body
        )
        tool.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("TRACE", str(trace))
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    return project, trace


@pytest.mark.parametrize(
    ("module", "summary", "trials", "pages", "numbers", "code"),
    [
        (False, False, False, None, False, 0),
        (False, True, False, None, False, 0),
        (True, False, False, None, False, 0),
        (True, False, True, None, False, 0),
        (True, True, False, "2", False, 0),
        (True, True, False, "2", True, 0),
        (True, True, False, "3", False, 1),
        (True, True, False, "invalid", True, 1),
    ],
)
def test_check_runs_optional_steps_only_with_inputs(
    check_project, monkeypatch, module, summary, trials, pages, numbers, code
):
    project, trace = check_project
    for create, name in (
        (module, "src/acausal/analysis/figures.py"),
        (summary, "results/e1/neutral-selfish/summary.json"),
        (trials, "results/e4/son-of-cdt/trials.jsonl"),
        (pages is not None, "paper/writeup.typ"),
        (pages is not None, "tests/fixtures/paper/numbers.synthetic.json"),
        (numbers, "paper/numbers.json"),
    ):
        if create:
            path = project / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
    monkeypatch.setenv("PAGES", pages or "")
    published_pdf = project / "paper/writeup.pdf"
    if pages is not None:
        published_pdf.write_bytes(b"published PDF")
    result = subprocess.run(
        ["bash", str(project / "scripts/check.sh")],
        cwd=project.parent,
        check=False,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == code, result.stderr
    calls = trace.read_text().splitlines()
    assert calls[:4] == [
        "uv sync --locked",
        "uv run --no-sync ruff check src tools tests scripts",
        "uv run --no-sync ruff format --check src tools tests scripts",
        "uv run --no-sync pytest",
    ]
    assert ("uv run --no-sync python -m acausal.analysis.figures --check" in calls) == (
        module and (summary or trials)
    )
    assert ("Skipping figures" in result.stdout) == (not (module and (summary or trials)))
    assert ("Skipping PDF" in result.stdout) == (pages is None)
    assert any(call.startswith("typst compile paper/writeup.typ ") for call in calls) == (
        pages is not None
    )
    assert any(call.startswith("pdfinfo ") for call in calls) == (pages is not None)
    if pages is not None:
        compile_call = next(call for call in calls if call.startswith("typst compile "))
        assert "--root . --ignore-system-fonts" in compile_call
        assert ("--input numbers=/tests/fixtures/paper/numbers.synthetic.json" in compile_call) == (
            not numbers
        )
        pdf = Path(
            next(call.removeprefix("pdfinfo ") for call in calls if call.startswith("pdfinfo "))
        )
        assert pdf.parent.name.startswith("acausal-")
        assert not pdf.parent.exists()
        assert published_pdf.read_bytes() == b"published PDF"
    if code == 0:
        assert calls[-1] == "uv run --no-sync python -m tools.secret_scan"
