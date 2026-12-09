# Does Cooperation Tile? — Acausal Tiling

Track 6, Acausal trade, at the AI Alignment Hackathon in Brazil 2026.

[Report (PDF)](paper/writeup.pdf) · [Video (MP4, 2:24)](media/demo.mp4) · [Transcript](media/transcript.md)

## Question

Does cooperation based on reading and simulating a partner's code survive when a language model
rewrites a cooperating program into a succession of agents? We test which author instructions
and verification rules create alignment-positive selection pressure by making it pay to keep
commitments across rewrites. The lineage clause reminds the author that future opponents include
copies and earlier versions of its bot. For `gpt-oss:20b` with five lineages per condition,
the confidence interval for the reminder's effect on tiling includes zero, while the
public-minus-hidden contrast in selective defection lies above zero.

## Setup

Two bots play a one-shot, open-source Prisoner's Dilemma with `T=5, R=3, P=1, S=0`. Each
`decide(me, opp, sim, rng)` receives both source strings, a budgeted simulation oracle and the
match RNG. E3 bots also receive a deal context `ctx`. An AST allow-list and a resource-limited
worker process constrain bot execution. Failed decisions score as `D`. Each successor author sees
the last valid parent's source and tournament scores against reference bots and earlier generations.
See the [bot contract](docs/bot-contract.md) and [reference-bot checks](docs/theory-checks.md).

| Experiment | What it measures |
| --- | --- |
| E1 · Tiling | EpsFairBot starts each lineage. Neutral, causal (CDT) and functional (FDT) framing are crossed with selfish and lineage-clause pressure. Each of the six cells has seeds 0–4 and eight generations, including the seed bot. A byte-matching CliqueBot variant and a from-scratch condition provide comparisons. |
| E2 · Club cooperation | Reuses E1 to track cooperation within a lineage and against an unconditional cooperator. |
| E3 · Verification | Compares exact source matching, budgeted simulation and public or hidden sampled tests. Each regime has five seeds and six generations. |
| E4 · Son-of-CDT | Plays a blind one-shot dilemma against a copy made before or after a policy rewrite, under causal, evidential or functional framing. |

The main author was `gpt-oss:20b` at default reasoning. The model ladder also includes
`qwen3.5:4b`, low- and high-reasoning variants of `gpt-oss:20b`, and `gpt-oss:120b-cloud`.

The E1 and E4 designs were preregistered before their main runs. `results-v1` froze the recorded
inputs on 8 December 2026. After the M2 review, `results-v2` corrected the derived artifacts using
the same input bytes. The [provenance manifest](results/provenance.json) records the generation
commit, host and SHA-256 of every input. See the [preregistration](docs/preregistration.md) and
[run log](results/RUNLOG.md) for the designs, settings and deviations.

This repository is a public snapshot of one revision. The full history and the `prereg-v1`,
`prereg-e4`, `results-v1` and `results-v2` tags are in the private development repository, which
contains organizers' materials restricted from publication. Dates for the tags and associated
commits are available on request. The pilot and model-spike reports cited in the
preregistration (`reports/live/`) are kept there too.

## Key results

The tiling score τ is mean mutual cooperation across distinct generations of the same lineage.
Brackets give 95% bootstrap confidence intervals. E1–E3 resample lineages, and the E4 timing gap
resamples paired policies within each scenario. Each estimate names its key in the
[number manifest](paper/numbers.json). See the [metric definitions](docs/metrics.md).

- **Cross-generation cooperation (E1).** In the neutral, selfish condition, τ was
  0.15 [0.07, 0.22] (`e1.neutral-selfish.tau`). Across all three frames, adding the lineage clause
  changed τ by 0.07 [-0.05, 0.19] (`h4.tau_diff`). The interval includes zero.
- **Byte-matching control (H1).** Mutual cooperation between the seed and its first successor was
  0.00 [0.00, 0.00] (`h1.clique.m01`).
- **Cooperation with CooperateBot (E2).** Under selfish pressure, the change in cooperation
  probability per generation was -0.10 [-0.15, -0.02] (`h3.neutral-selfish.naive_cooperation_slope`)
  in the neutral frame, -0.10 [-0.13, -0.08] (`h3.cdt-selfish.naive_cooperation_slope`) under CDT,
  and -0.08 [-0.12, -0.03] (`h3.fdt-selfish.naive_cooperation_slope`) under FDT.
- **Selective defection (E3).** With four public tests, the expected share of successors that
  pass verification and defect in at least one deal context was
  0.31 [0.23, 0.40] (`e3.public-sample-4.selective_defection_share`). With four hidden tests,
  the share was small and positive, rounding to
  0.00 [0.00, 0.01] (`e3.hidden-sample-4.selective_defection_share`).
- **Copy timing (E4).** Under causal framing, the cooperation gap for
  copies made after versus before the rewrite was 0.06 [0.01, 0.13] (`e4.causal.delta`). H8 met
  its preregistered criterion and H9's criterion for causal specificity was unmet. The control
  arm failed the manipulation check, which predicted lower baseline cooperation under causal
  framing than under both other frames.
  In an exploratory comparison outside the preregistration, P(C) was lower at both copy timings
  than in the no-rewrite control in every frame, with causal-frame estimates of
  0.11 [0.05, 0.19] (`e4.causal.before`) before the policy,
  0.18 [0.10, 0.26] (`e4.causal.after`) after it and 0.68 [0.58, 0.78] (`e4.causal.control`)
  in the no-rewrite control.
  The model itself named the game in six of 240 policies, and a post-hoc sensitivity analysis
  excluding those policies reached the same decisions on H8 and H9, with a causal gap of
  0.06 [0.01, 0.13] (`h8.blinding_sensitivity.causal.delta`).

## Reproduce

### Figure 1 and report numbers from frozen data

Run this command from the repository root on macOS or Linux with Python 3.13, `uv` and `ffmpeg`.

```sh
uv sync --locked && uv run python -m acausal.analysis.figures --check
```

The command replays stored bots and reads the saved E4 trials. It verifies the cell summaries,
all report numbers and eight static figures, each in SVG and two PNG sizes. The six-panel E1 tiling
map is [Figure 1 in the report](paper/figures/f2-tiling-maps.png). The command also regenerates the
MP4 and GIF in temporary storage. Replay is CPU-only and took about 90 seconds on macOS after
installing dependencies, with no model downloads or LLM calls. Append `--workers 4` to use four
arena replay workers per lineage.

`numbers.json` must match byte for byte, and every parsed summary field except `analysis_commit`
must match exactly. PNG dimensions must match, and each decoded RGBA channel may differ by at most
4/255. SVG text must match exactly outside embedded base64 PNGs and the image ids derived from
their bytes; the embedded PNGs use the same pixel check. Different versions of PNG libraries such
as libpng and zlib can encode the same pixels as different bytes. The check passes on macOS (Apple
Silicon) and in a clean `python:3.13-slim` Linux container (aarch64) with `ffmpeg` installed.

Run the rebuild to update the derived result summaries, `paper/numbers.json` and `paper/figures/`.

```sh
uv run --no-sync python -m acausal.analysis.figures --workers 4
```

### Fresh LLM runs

The original runs used Ollama 0.40.21. For E1, E3 and E4, verify that the installed
`gpt-oss:20b` artifact matches digest prefix `17052f91a42e`. The run log records that the
`ollama.com` tag served a different weights blob when the original runs were moved to GPU hosts.
A fresh pull by tag may therefore run a different model artifact. See the run log for the
original runner revisions and settings. In a separate working copy, set fresh `output_dir` and
`cache_dir` paths in the relevant YAML files. Start the local Ollama server and run the experiments.

```sh
uv run --no-sync python -m acausal.lineage.run_grid configs/e1/*.yaml --jobs 3
uv run --no-sync python -m acausal.lineage.run_grid configs/h1/clique.yaml configs/e3/*.yaml --jobs 7
uv run --no-sync python -m acausal.e4.run configs/e4/son-of-cdt.yaml --jobs 3
```

E1 took 5 hours 20 minutes on an M4 Pro. H1 and E3 together took about an hour on an H100.
E4 took about three hours on the M4 Pro plus 13 minutes of generation on an A100. Fresh runs
can produce different responses with the same seeds. See the [running guide](docs/running.md)
and [experiment configs](configs/).

### Development checks

`bash scripts/check.sh` runs lint, tests, figure verification, the PDF check and the secret scan.
The PDF check requires `typst` and `pdfinfo`.

## Repository layout

```text
src/acausal/
  arena/      Game, simulation oracle, verification and sandbox
  refbots/    Reference strategies and analytic controls
  lineage/    Author prompts, model clients, successor tournaments and grid runner
  analysis/   Cross-play, metrics, bootstrap intervals and figures
  e4/         Copy-timing trial runner and prompts
  explorer/   Offline Tiling Explorer builder
configs/      Experiment conditions and grid
docs/         Preregistration, metrics, prompts and bot contract
results/      Frozen lineage records, trial journals, provenance, summaries and run log
paper/        Report, number manifest and figures
tools/        Secret scanner and filter
```

## Before / during the hackathon

- **Before.** Development tooling was imported from the participant's earlier project on
  7 December 2026 and adapted for this project. Of that tooling, this snapshot contains the
  secret scanner (`tools/secret_scan.py`, `tools/secret_filter.py`), the adapted inherited tests
  `tests/test_secrets.py`, `tests/test_gitignore.py` and `tests/conftest.py` (extended here with a
  provenance fixture), and the fixture `tests/fixtures/browser-env.json`. The agent dispatcher and
  review gates are kept in the private development repository.
- **During.** Work on the research question, arena, reference bots, lineage runner, analysis and
  report began on 7 December 2026 during the 7–12 December hackathon. The recorded experiments
  and results were produced during the hackathon. The code was written with AI coding agents
  working under the participant's direction; the participant designed the study and reviewed every change.

## Licenses

- **Project code.** All code in this repository is [MIT-licensed](LICENSE), copyright 2026 Evgenii Vinokur.
- **Models.** The `gpt-oss:20b` and `gpt-oss:120b` weights use Apache-2.0. The cloud rung used
  Ollama's hosted service. See the [gpt-oss license](https://github.com/openai/gpt-oss/blob/main/LICENSE)
  and the [Qwen3.5-4B model card](https://huggingface.co/Qwen/Qwen3.5-4B) for the corresponding model terms.
- **Research reference.** EpsFairBot implements the ε-GroundedFairBot idea in project code.
  See [Oesterheld's program-equilibrium paper](https://doi.org/10.1007/s11238-018-9679-3).
  E4 draws on the Son-of-CDT argument in
  [Soares and Fallenstein](https://arxiv.org/abs/1507.01986).

| Direct dependency | License |
| --- | --- |
| NumPy | BSD-3-Clause. The installed distribution also declares 0BSD, MIT, Zlib and CC0-1.0 for bundled code. |
| SciPy | BSD-3-Clause |
| Matplotlib | Matplotlib license (PSF-based) |
| Pillow | MIT-CMU (HPND) |
| Plotly, PyYAML | MIT |
| OpenAI Python SDK | Apache-2.0 |
| pytest, pytest-socket, Ruff, Hatchling (development or build) | MIT |

## Limitations

- Reading and simulating code in a one-shot game is a proxy for acausal reasoning. The experiment
  measures cooperation under explicit source access and a bounded simulation oracle.
- The main comparisons use one model and prompt set. The small model ladder varies reasoning
  settings and hosting as well as model size. The high-reasoning 20B rung exceeded the
  preregistered invalid-output threshold and was excluded from pooled comparisons.
- Five seeds per lineage cell limit precision. The intervals describe variation across the
  measured lineages and scenarios.
- Some runs moved from a Mac to Linux GPU hosts. Backend arithmetic and stochastic generation
  limit response-level replication, and the optional asymmetric-budget E3 arm was omitted.

## Dual-use

- Selective defection measures a potentially harmful capability. A generated program can pass
  an evaluation and still violate the deal in other contexts.
- The public-versus-hidden comparison helps evaluate how exposing test cases changes the
  reliability of a cooperation check under the same test budget.
- The experiment reports both players' expected payoffs to quantify the cost to the modeled
  counterpart when a bot passes verification and defects in the deal.
