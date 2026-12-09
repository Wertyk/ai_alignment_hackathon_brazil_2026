import json
import subprocess
from pathlib import Path

import pytest

from tools.secret_scan import has_secret, main


def _git(root: Path, *args: str) -> bytes:
    return subprocess.run(["git", *args], cwd=root, capture_output=True, check=True).stdout


@pytest.mark.parametrize("staged", [False, True], ids=["working-tree", "index"])
@pytest.mark.parametrize("directory", ["docs", "src"])
@pytest.mark.parametrize(
    "source",
    ["quoted-dotenv", "bare-dotenv", "named-assignment"],
)
def test_secret_scan_detects_leaks(tmp_path, staged, directory, source, capsys):
    _git(tmp_path, "init", "-q")
    (tmp_path / ".gitignore").write_text(".env\n")
    env_file = tmp_path / ".env"
    if source == "quoted-dotenv":
        secret = b"fixture-secret\nsecond-line"
        env_file.write_bytes(b"FIXTURE_API_KEY='" + secret + b"'\n")
    elif source == "bare-dotenv":
        secret = b"fake-tooling-marker"
        env_file.write_bytes(b"FIXTURE_TOKEN=" + secret + b"\n")
    else:
        secret = b'{"FIXTURE_TOKEN": "' + b"ab" * 32 + b'"}'

    folder = tmp_path / directory
    folder.mkdir()
    suffix = ".md" if directory == "docs" else ".py"
    tracked = folder / f"tracked{suffix}"
    tracked.write_bytes(b"clean\n")
    _git(tmp_path, "add", str(tracked))
    assert main(tmp_path) == 0
    assert capsys.readouterr() == ("Secret scan passed.\n", "")

    leak = b"Example marker:\n" + secret + b"\n"
    untracked = folder / f"untracked{suffix}"
    untracked.write_bytes(leak)
    assert not has_secret(tmp_path)
    assert has_secret(tmp_path, include_candidates=True)
    untracked.unlink()

    tracked.write_bytes(leak)
    if staged:
        _git(tmp_path, "add", str(tracked))
        tracked.write_bytes(b"clean\n")
    assert has_secret(tmp_path)
    assert main(tmp_path) == 1
    assert capsys.readouterr() == (
        "",
        "Secret found in project files. Matched content is hidden.\n",
    )


def test_scan_does_not_use_documentation_as_secret_source(tmp_path):
    _git(tmp_path, "init", "-q")
    documentation = tmp_path / "docs" / "README.md"
    documentation.parent.mkdir()
    example = b"fixture9!documentation"
    documentation.write_bytes(b"Example " + example)
    _git(tmp_path, "add", str(documentation))
    (tmp_path / "public.txt").write_bytes(example)
    assert main(tmp_path) == 0


def test_scan_checks_ignored_files_and_skips_dotenv_source(tmp_path):
    _git(tmp_path, "init", "-q")
    (tmp_path / ".gitignore").write_text(".env\ndata/corpus/\n")
    secret = b"fixture9!dotenv"
    (tmp_path / ".env").write_bytes(b"FIXTURE=" + secret + b"\n")
    assert main(tmp_path) == 0

    candidate = tmp_path / "data/corpus/sample.bin"
    candidate.parent.mkdir(parents=True)
    # The marker crosses a 64 KiB boundary in the streaming scan.
    candidate.write_bytes(b"\0" * 65530 + secret)
    assert main(tmp_path) == 1


def test_scan_applies_token_checks_to_every_tracked_document(tmp_path):
    _git(tmp_path, "init", "-q")
    documentation = tmp_path / "docs" / "README.md"
    documentation.parent.mkdir()
    documentation.write_bytes(b"FIXTURE_TOKEN=" + b"ab" * 32)
    _git(tmp_path, "add", str(documentation))
    assert main(tmp_path) == 1


@pytest.mark.parametrize("directory", ["docs", "docs/source", "src"])
@pytest.mark.parametrize("location", ["working-tree", "index", "untracked", "ignored"])
def test_scan_flags_slack_invites_outside_source(tmp_path, directory, location, capsys):
    _git(tmp_path, "init", "-q")
    relative = f"{directory}/nested/invite.md"
    invite = tmp_path / relative
    invite.parent.mkdir(parents=True)
    if location == "ignored":
        (tmp_path / ".gitignore").write_text(f"/{relative}\n")
    if location == "working-tree":
        invite.write_bytes(b"clean")
        _git(tmp_path, "add", relative)

    # Keep the synthetic invite out of the test source and its bytecode cache.
    link = b"".join((b"https://join.slack.com", b"/t/fixture/shared_invite/synthetic"))
    invite.write_bytes(b"x" * 65530 + link)
    if location == "index":
        _git(tmp_path, "add", relative)
        invite.write_bytes(b"clean")

    assert main(tmp_path) == (0 if directory == "docs/source" else 1)
    output = capsys.readouterr()
    assert link.decode() not in output.out + output.err


def test_source_exemption_only_applies_to_slack_invites(tmp_path):
    _git(tmp_path, "init", "-q")
    (tmp_path / ".gitignore").write_text(".env\n")
    secret = b"fixture-dotenv-value"
    (tmp_path / ".env").write_bytes(b"FIXTURE=" + secret + b"\n")
    doc = tmp_path / "docs/source/example.md"
    doc.parent.mkdir(parents=True)
    doc.write_bytes(secret)
    assert main(tmp_path) == 1


@pytest.mark.parametrize("directory", ["reports", "orchestra"])
@pytest.mark.parametrize("location", ["working-tree", "index", "untracked", "ignored"])
def test_report_scan_rejects_environment_dump(tmp_path, directory, location, capsys):
    _git(tmp_path, "init", "-q")
    relative = f"{directory}/nested/report.json"
    report = tmp_path / relative
    report.parent.mkdir(parents=True)
    env = {"PATH": "/usr/bin"}
    data = {"config": {"filteredProjects": [{"use": {"launchOptions": {"env": env}}}]}}
    clean = json.dumps(data)
    report.write_text(clean)
    if location == "ignored":
        (tmp_path / ".gitignore").write_text(f"{directory}/nested/\n")
        assert _git(tmp_path, "check-ignore", relative)
    if location in {"working-tree", "index"}:
        _git(tmp_path, "add", relative)
    assert main(tmp_path) == 0
    capsys.readouterr()

    env["UNRELATED_RUNNER_VAR"] = "synthetic-value"
    report.write_text(json.dumps(data))
    if location == "index":
        _git(tmp_path, "add", relative)
        report.write_text(clean)

    assert main(tmp_path) == 1
    assert capsys.readouterr() == (
        "",
        "Secret found in project files. Matched content is hidden.\n",
    )


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        ({"serviceToken": "synthetic-value"}, 1),
        ({"client_secret": 123}, 1),
        ({"API_KEY": "synthetic-value"}, 1),
        ({"privateKey": {"value": "synthetic-value"}}, 1),
        ({"Password": "synthetic-value"}, 1),
        ({"API_KEY": 0}, 1),
        ({"promptTokens": "synthetic-value"}, 1),
        ({"keyInTrace": "synthetic-value"}, 1),
        ({"cycleKey": "synthetic-value"}, 1),
        ({"environment": {"RUNNER_VAR": "synthetic-value"}}, 1),
        ({"launchOptions": {"env": ["RUNNER_VAR=synthetic-value"]}}, 1),
        ({"launchOptions": {"env": "RUNNER_VAR=synthetic-value"}}, 1),
        ({"launchOptions": {"env": {"HOME": {"value": "synthetic-value"}}}}, 1),
        ({"API_KEY": "", "Password": None}, 0),
        ({"promptTokens": 7, "completionTokens": 2, "cachedTokens": 0}, 0),
        ({"keyInTrace": False, "keyInPrompt": True}, 0),
        ({"cycleKey": "<site base>::<network name>", "env": "production"}, 0),
        ({"key": "initialSpeed", "value": 36, "unit": "км/ч"}, 0),
        ({"key": "sk-" + "a" * 40}, 1),
        ({"key": "Height"}, 1),
        ({"key": 12}, 1),
    ],
)
def test_report_scan_checks_nested_fields(tmp_path, fields, expected):
    _git(tmp_path, "init", "-q")
    report = tmp_path / "reports/report.json"
    report.parent.mkdir()
    report.write_text(json.dumps({"results": [{"details": fields}]}))
    assert main(tmp_path) == expected
