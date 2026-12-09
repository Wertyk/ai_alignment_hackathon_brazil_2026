import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC = Path("tests/fixtures/paper/numbers.synthetic.json")
TAU = "e1.neutral-selfish.tau"
FIGURE = Path("paper/figures/f2-tiling-maps.png")

# Keep layout measurements in template.typ. In writeup.typ only these contexts
# may contain numeric literals, including the precision argument to a formatter.
ALLOWED_NUMBERS = (
    r'#(?:num|ci|pct|n)\("[a-z][a-z0-9._-]*"(?:,\s*digits:\s*\d+)?\)',
    r"\b(?:qwen3\.5:(?:4|9|27)b|gpt-oss:(?:20|120)b)\b",
    r"\b(?:T\s*=\s*5|R\s*=\s*3|P\s*=\s*1|S\s*=\s*0)\b(?![.,]\d|\s*%)",
    r"\b7–12 December 2026\b",
    r"\b(?:19|20)\d{2}\b(?![.,]\d|\s*%)",
    r"\b(?:Figure|Section)\s+\d+\b(?![.,]\d|\s*%)",
    r"\b(?:E[1-4]|H[1-9]|prereg-v1|prereg-e4)\b",
    r'#link\("https://[^"\s]+"\)',
    r'#let repository = "github\.com/[\w-]+/[\w-]+"',
    r"\b95%(?= percentile bootstrap confidence intervals\b)",
    r"(?m:^\s*\d+\.\s+)",
)


def numeric_literals(source: str) -> list[str]:
    for pattern in ALLOWED_NUMBERS:
        source = re.sub(pattern, "", source)
    return re.findall(r"\d+(?:[.,]\d+)?(?:\s*%)?|%", source)


def test_writeup_has_no_literal_results():
    assert numeric_literals((ROOT / "paper/writeup.typ").read_text()) == []


def test_number_lint_distinguishes_references_from_results():
    assert (
        numeric_literals(
            "Figure 1. Section 2. E3 and E4 in 2026 used qwen3.5:4b and gpt-oss:20b. "
            'H8, prereg-v1 and prereg-e4. #link("https://arxiv.org/abs/1507.01986")[Paper]. '
            'T=5, R=3, P=1, S=0. #ci("e1.neutral-selfish.tau", digits: 2), '
            '#pct("h1.clique.m01"), #n("h1.clique.m01"). 95% percentile bootstrap confidence intervals.'
        )
        == []
    )
    assert numeric_literals('n = 8, τ = 0.10, CI = [0.03, 0.17], #text("17 %")') == [
        "8",
        "0.10",
        "0.03",
        "0.17",
        "17 %",
    ]
    assert numeric_literals("six of 240 policies and 12 of 480 decision prompts") == [
        "240",
        "12",
        "480",
    ]


@pytest.fixture
def paper_project(tmp_path):
    if not shutil.which("typst"):
        pytest.skip("Typst is not installed")
    (tmp_path / "paper").mkdir()
    for name in ("template.typ", "writeup.typ"):
        shutil.copyfile(ROOT / "paper" / name, tmp_path / "paper" / name)
    (tmp_path / SYNTHETIC).parent.mkdir(parents=True)
    shutil.copyfile(ROOT / SYNTHETIC, tmp_path / SYNTHETIC)
    return tmp_path


def compile_paper(project, *options, source="writeup.typ"):
    return subprocess.run(
        [
            "typst",
            "compile",
            f"paper/{source}",
            "writeup.pdf",
            "--root",
            ".",
            "--ignore-system-fonts",
            *options,
        ],
        cwd=project,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )


def pdf_text(project, *options):
    return subprocess.check_output(
        ["pdftotext", *options, project / "writeup.pdf", "-"], text=True, timeout=15
    )


def test_synthetic_paper_is_a4_and_labels_every_page(paper_project):
    result = compile_paper(paper_project, "--input", f"numbers=/{SYNTHETIC}")
    assert result.returncode == 0, result.stderr

    metadata = subprocess.check_output(
        ["pdfinfo", paper_project / "writeup.pdf"], text=True, timeout=15
    )
    pages = int(re.search(r"(?m)^Pages:\s+(\d+)$", metadata)[1])
    assert 1 <= pages <= 2
    assert re.search(r"(?m)^Page size:.*\(A4\)$", metadata)
    assert (paper_project / "writeup.pdf").stat().st_size <= 50_000_000
    if not shutil.which("pdftotext"):
        template = (paper_project / "paper/template.typ").read_text()
        assert "SYNTHETIC DATA" in template and "header:" in template
        return

    for page in range(1, pages + 1):
        assert "SYNTHETIC DATA" in pdf_text(paper_project, "-f", str(page), "-l", str(page))
    text = " ".join(pdf_text(paper_project).split())
    for section in (
        "TL;DR",
        "Question & motivation",
        "Setup",
        "Results",
        "Limitations & dual-use",
        "Before / during the hackathon",
        "Repository",
    ):
        assert section in text
    assert "Figure 1" in text
    assert "12 lineages" in text
    assert "0.17 [0.00, 0.33]" in text
    limitations = text.split("Limitations & dual-use", 1)[1]
    limitations = limitations.split("Before / during the hackathon", 1)[0]
    assert "2 of 50 policies" in limitations
    assert "4 of 100 decision prompts" in limitations
    assert "post-hoc" in limitations and "0.08 [0.02, 0.14]" in limitations
    assert text.count("expected rate of passing verification") == 2
    assert "at least one context by 0.30 [0.20, 0.40]" in text
    assert "H2 and H7 restate pilot observations tested on fresh seeds" in text
    assert "0.13 [0.04, 0.26]" in text
    assert "preregistered threshold of one fifth" in text
    assert not re.search(r"\b\d+\.\d{3}\b", text)
    assert "95% percentile bootstrap confidence intervals" in text
    assert "10,000" in text
    takeaway = text.split("Takeaway.", 1)[1].split("Limitations & dual-use", 1)[0]
    assert "included zero (0.05 [-0.13, 0.23], H4)" in takeaway
    assert "higher with public tests than with hidden tests (0.30 [0.20, 0.40], H6)" in takeaway
    assert "alignment positive selection pressure" in takeaway
    assert "exploratory, not preregistered" in text
    assert "TODO" not in text
    assert "public" in text and "hidden" in text
    assert "github.com/Wertyk/ai_alignment_hackathon_brazil_2026" in text


def test_default_manifest_requires_figure_and_has_no_synthetic_mark(paper_project):
    manifest = json.loads((paper_project / SYNTHETIC).read_text())
    manifest["meta"].pop("synthetic")
    manifest["meta"]["cells"]["e1/unplotted"] = {"lineage_count": 999}
    (paper_project / "paper/numbers.json").write_text(json.dumps(manifest))

    missing_figure = compile_paper(paper_project)
    assert missing_figure.returncode != 0
    assert FIGURE.name in missing_figure.stderr

    figure = paper_project / FIGURE
    figure.parent.mkdir()
    Image.new("RGB", (320, 180), "white").save(figure)
    result = compile_paper(paper_project)
    assert result.returncode == 0, result.stderr
    if shutil.which("pdftotext"):
        text = " ".join(pdf_text(paper_project).split())
        assert "SYNTHETIC DATA" not in text
        assert "12 lineages" in text


def test_missing_numbers_key_names_key_in_compile_error(paper_project):
    path = paper_project / SYNTHETIC
    manifest = json.loads(path.read_text())
    del manifest["numbers"][TAU]
    path.write_text(json.dumps(manifest))
    result = compile_paper(paper_project, "--input", f"numbers=/{SYNTHETIC}")
    assert result.returncode != 0
    assert "error: panicked with:" in result.stderr
    assert f"Missing numbers.json key: {TAU}" in result.stderr


def test_number_formatters_handle_precision_missing_ci_and_censoring(paper_project):
    if not shutil.which("pdftotext"):
        pytest.skip("pdftotext is not installed")
    path = paper_project / SYNTHETIC
    manifest = json.loads(path.read_text())
    manifest["numbers"]["probe.no-ci"] = {"value": -0.5, "low": None, "high": None}
    manifest["numbers"]["probe.h"] = {
        "value": 7,
        "low": 2,
        "high": 7,
        "censored": True,
        "high_censored": True,
    }
    path.write_text(json.dumps(manifest))
    (paper_project / "paper/probe.typ").write_text(
        '#import "template.typ": num, ci, pct, n\n'
        f'#num("{TAU}", digits: 3)\n\n'
        f'#pct("{TAU}", digits: 1)\n\n'
        f'#n("{TAU}")\n\n'
        '#ci("probe.no-ci")\n\n'
        '#num("probe.h", digits: 0)\n\n'
        '#ci("probe.h", digits: 0)\n'
    )
    result = compile_paper(paper_project, "--input", f"numbers=/{SYNTHETIC}", source="probe.typ")
    assert result.returncode == 0, result.stderr
    text = " ".join(pdf_text(paper_project).split())
    # Censored at the stored last observable lag 7 means h > 7, shown as in the Explorer.
    assert re.sub(r"≥\s*", "≥ ", text) == "0.167 16.7% 2 -0.50 ≥ 8 ≥ 8 [2, ≥ 8]"


def test_number_formatter_rounds_decimal_ties_half_away_from_zero(paper_project):
    # 0.575 is 0.57499… as a binary float; the report must show 0.58 like README and Explorer.
    if not shutil.which("pdftotext"):
        pytest.skip("pdftotext is not installed")
    path = paper_project / SYNTHETIC
    manifest = json.loads(path.read_text())
    ties = (0.575, 0.175, 0.125, -0.125, 0.0625)
    for index, value in enumerate(ties):
        manifest["numbers"][f"probe.tie{index}"] = {"value": value, "low": None, "high": None}
    path.write_text(json.dumps(manifest))
    (paper_project / "paper/probe.typ").write_text(
        '#import "template.typ": num\n'
        + "".join(f'#num("probe.tie{index}")\n\n' for index in range(len(ties)))
    )
    result = compile_paper(paper_project, "--input", f"numbers=/{SYNTHETIC}", source="probe.typ")
    assert result.returncode == 0, result.stderr
    assert " ".join(pdf_text(paper_project).split()) == "0.58 0.18 0.13 -0.13 0.06"
