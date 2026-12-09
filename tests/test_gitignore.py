import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "path",
    [
        ".env",
        ".env.local",
        ".llm-cache/",
        "results/e1/scratch/output.json",
        ".venv/",
        "orchestra/runs/x",
        "acausal-partial.tmp",
        "__pycache__/x.pyc",
        ".pytest_cache/",
        ".ruff_cache/",
    ],
)
def test_project_ignores_sensitive_and_generated_paths(path):
    result = subprocess.run(
        ["git", "-c", "core.excludesFile=/dev/null", "check-ignore", "-v", "--", path],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr or f"Git не игнорирует {path}"
    rule = result.stdout.split("\t", 1)[0]
    source, _, pattern = rule.split(":", 2)
    assert Path(source).name == ".gitignore", result.stdout
    assert not pattern.startswith("!"), result.stdout


def test_project_does_not_ignore_agents():
    # Git обычно пропускает отслеживаемые файлы при проверке правил игнорирования.
    result = subprocess.run(
        [
            "git",
            "-c",
            "core.excludesFile=/dev/null",
            "check-ignore",
            "--no-index",
            "--quiet",
            "--",
            "AGENTS.md",
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 1, result.stderr or "Git игнорирует AGENTS.md"
