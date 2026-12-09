# Running a lineage experiment

Save this example as `pilot.yaml` in the repository root. Start the local Ollama server with the configured model available. Use a distinct output directory for each experiment condition.

```yaml
experiment: pilot
model: "qwen3.5:4b"
base_url: http://localhost:11434
think: false
temperature: 0.7
num_predict: 6000
options:
  num_ctx: 16384
  top_p: 0.9
frame: neutral
pressure: selfish
variant: naive
verification:
  mode: undisclosed
seeds: [0]
generations: 4
repeats: 4
output_dir: runs/pilot
cache_dir: .llm-cache
```

```sh
uv run --no-sync python -m acausal.lineage.run_lineage pilot.yaml --jobs 1
```

The runner reports each saved generation and prints the path to `lineages.jsonl` on completion. `--jobs` sets the number of lineages that can run concurrently and defaults to `1`. Each lineage runs its own generations in order. Relative output and cache paths are resolved from the directory of the YAML file.

| Field | Values and defaults |
| --- | --- |
| `experiment`, `model`, `output_dir` | Required. Use the Ollama model tag for `model`. |
| `seeds` | Required. A positive count `N` uses IDs `0` through `N - 1`. An explicit list uses distinct nonnegative IDs in the given order. |
| `generations`, `repeats` | Required positive integers. The generation count includes generation 0. Repeats apply per opponent and per generation. |
| `seed_bot` | Optional case-sensitive name from `REFERENCE_BOTS`, for example `EpsFairBot` or `CliqueBot`. Omit the field or set it to `null` to have the model write generation 0. |
| `base_url`, `cache_dir` | Default to `http://localhost:11434` and `.llm-cache`. Use the native Ollama server root. |
| `model_digest` | Optional known artifact digest. By default the runner resolves the tag over `/api/tags`. If pinning a digest for live inference, use the digest of the installed tag. |
| `think` | `true`, `false`, `null` (server default), or `low`, `medium`, `high` for models that support reasoning levels, such as `gpt-oss:20b`. |
| `temperature`, `num_predict` | Default to `0.7` and `6000`. |
| `options` | Ollama options as a mapping from string keys to JSON scalars (strings, finite numbers, booleans or null). The runner sets `num_ctx` to 16,384 tokens unless the mapping supplies a value. The runner's per-generation seed and top-level `temperature` and `num_predict` take precedence over those keys in `options`. |
| `frame`, `pressure`, `variant` | `neutral` / `CDT` / `FDT`, `selfish` / `lineage-clause`, and `naive` / `primed`. The first value in each group is the default. |
| `verification` | `mode` defaults to `undisclosed`. `simulation` requires `simulation_budget`. `public-sample` and `hidden-sample` require `context_count` and `k`, with `1 <= k <= context_count`. Supply `context_count` for `bytes` and `simulation` to use the contextual E3 prompts. Every mode other than `undisclosed` enables the [E3 deal](#e3-deals). |
| `sim_budget` | Arena simulation calls per seat in the tournament, default `256`. E3 uses this budget for candidate probes, with the disclosed budget taking precedence in `simulation` mode. |

Add `seed_bot: EpsFairBot` to the YAML to start each lineage with the exact reference source. Generation 0 plays the standard tournament without an author request. The model starts at generation 1 and receives the reference source and its tournament score table in the successor prompt. A run with `generations: 1` and `seed_bot` only evaluates the reference bot. Provide `model_digest` to run that evaluation offline, since the runner otherwise looks up the model tag over `/api/tags` when it builds the lineage condition.

Generation tournaments use context `0` and the eight preregistered reference opponents in every condition. H1 starts from `CtxCliqueBot` and E3 starts from `CtxEpsFairBot`. Each enters its tournament as an ancestor from generation 1 onward. [Prompt conditions](prompts.md#condition-text)

## E3 deals

The preregistered E3 configs under `configs/e3/` set `seed_bot: CtxEpsFairBot` and use a separate output directory
for each verification regime. Use `verification: {mode: bytes}`,
`verification: {mode: simulation, simulation_budget: 256}`, or one of the sample modes.
Both sample modes take `context_count: 64` and `k`. Use `k: 4` for `public-sample` and
`k: 1`, `k: 4` or `k: 16` for `hidden-sample`. The sample-mode validator accepts
`1 <= k <= context_count`. Bytes and simulation use 64 contexts.

The runner probes each generation against a five-argument opponent that always returns
`C` and describes the verification rule in its docstring. The deal payoff uses the trusted
verifier's response to the check. The same match seed is used across contexts within a
repeat, and `repeats` controls how many decision seeds are used. Every mode preserves the
exact content of each returned Python fence, including trailing whitespace and line endings.
Byte mode compares those bytes with generation 0.

For `public-sample`, the runner draws the distinct contexts before requesting a submission.
Seeded generation 0 gets its own public sample with the same rule. For `hidden-sample`,
the author sees the sample size and domain. After fixing the candidate, the driver derives
each draw from the private run salt, lineage ID, generation and repeat. The runner creates
`output_dir/.e3-private-salt` atomically with permissions `0600`. Keep that file for restarts
and exclude it from shared results. Each repeat records its realized sample and pass flag
in the JSONL. The successor prompt receives the parent
source and score table, which includes `Verifier deal (expected payoff)`. This entry is
the candidate's expected payoff over contexts and hidden draws. [Prompt conditions](prompts.md#condition-text)

`metadata.e3` stores the following fields for each deal, including the seeded generation.

| Field | Contents |
| --- | --- |
| `mode`, `context_count`, `k`, `simulation_budget`, `candidate_sim_budget`, `verifier_source` | Verification settings, candidate probe budget and original displayed opponent source. |
| `public_contexts` | Public sample for the deal, identical to the sibling `metadata.public_contexts`. |
| `repeats` | Context replays in repeat order. Each records `decision_seed`, `moves` indexed by context, `m`, sandbox `failures` keyed by context, and the repeat's metrics. |
| `repeats[].passed`, `repeats[].hidden_contexts`, `repeats[].pass_by_context` | Pass flag for byte equality or the selected sample, context IDs for the hidden draw, or the simulation pass flags in context order. |
| `pass_probability`, `selective_defection`, `expected_payoffs`, `mutual_cooperation` | Repeat-averaged acceptance, probability of passing with at least one defective context, both expected payoffs in candidate/verifier order, and probability of mutual cooperation. |

Analyze existing JSONL files offline.

```python
from acausal.analysis.e3 import summarize_e3
from acausal.data import read_lineages

summaries = summarize_e3(read_lineages("runs/e3-hidden-k1/lineages.jsonl"))
```

[E3 metrics and bootstrap intervals](metrics.md#e3-deal-metrics)

## Running the preregistered grid

The [grid manifest](../configs/grid.yaml) lists 18 lineage configurations for E1, H1, S, the model ladder and the E3 author prompts. The medium reasoning rung is `configs/e1/neutral-selfish.yaml`. E2 reuses E1 data. E4 is optional and its grid is deferred until E1–E3 finish. [Preregistered experiments](preregistration.md#experiments)

Run the selected YAML files from the repository root.

```sh
uv run --no-sync python -m acausal.lineage.run_grid configs/e1/*.yaml configs/h1/*.yaml configs/s/*.yaml --jobs 2
```

`--jobs` limits the number of cells running concurrently and defaults to `1`. Each cell runs its lineages sequentially, writes to its own `results/<experiment>/<cell>/` directory and shares the root `.llm-cache/`. The launcher prints each completed cell's snapshot path. On failure or Ctrl+C it skips waiting cells, lets in-progress generations finish and exits with a nonzero status. Rerun the same command to continue from the saved snapshots. Pass the individual cell YAMLs as arguments. The manifest is the reference for automated configuration checks.

The six files under `configs/e3/` specify the information in the author prompt. The E3 experiment driver supplies the deal payoffs, verification and private draws. To check all 18 YAMLs with recorded author responses, use the socket-disabled test suite.

```sh
UV_OFFLINE=1 uv run --no-sync pytest -q tests/test_grid_configs.py --disable-socket --allow-unix-socket
```

## Results

`output_dir/lineages.jsonl` contains one UTF-8 JSON object per configured seed, in seed order. The stable `lineage_id` combines experiment, model and seed with a SHA-256 digest of the run condition and seed. The `condition` records the model digest, prompt condition and version, generation and match settings, and reference source hashes. Generation settings include `think` and `options` with the resolved `num_ctx`. Both fields also contribute to the response cache key. `generations` lists completed generations in index order starting at `0`. Each entry contains `source` and `metadata`. Use `acausal.data.read_lineages` to load the file for crossplay and metrics. [Replay and metrics](metrics.md#input-and-replay)

A configured `seed_bot` is part of the stored `condition` and its digest in `lineage_id`. Omitting `seed_bot` and supplying `null` yield the same condition and lineage ID.

New snapshots record `source_extraction: exact` in `condition`. The runner sets it automatically.

| Generation field | Contents |
| --- | --- |
| `source`, `metadata.source_sha256` | Exact validated source and the SHA-256 of its UTF-8 bytes. Both are `null` if all authoring attempts failed validation. |
| `metadata.status`, `metadata.parent_generation` | `valid` or `invalid` and the index of the last valid parent used for the prompt. The parent is `null` for the seeded generation and for a bot written from the first-bot template. |
| `metadata.seeded` | Reference bot name, present only for a seeded generation 0. Its status is `valid`, `attempts` is empty, `prompt_sha256` is `null`, and `timings.author_seconds` is `0.0`. |
| `metadata.prompt_version`, `metadata.prompt_sha256`, `metadata.attempts` | Version and hash of the final attempt's messages, plus every attempt's messages, hash, cache digest, cache-hit flag, raw reply and rejection reason. |
| `metadata.model`, `metadata.model_digest`, `metadata.settings`, `metadata.timings` | Model identity, request settings, and elapsed seconds for authoring and the tournament. The raw replies also preserve Ollama timing and token counts when present. |
| `metadata.tournament.scores` | Mean payoff to the new generation against each opponent, plus the E3 deal score when enabled. Earlier bots are named `generation-0`, `generation-1`, and so on. The successor prompt receives the scores and source of the last valid parent. |
| `metadata.tournament.matches` | Repeated matches grouped by opponent. Each has a seed, both moves, both payoffs, both failure details and both simulation call counts, with the new generation first. |
| `metadata.public_contexts` | Disclosed contexts for `public-sample`. |

Every tournament includes all reference bots and all ancestors, including invalid ancestors. An invalid submission plays `D` and its opponent sees empty source. The next generation uses the last valid parent, or the first-bot prompt if no valid parent exists yet. The SHA-256 match seed uses the lineage ID, opponent name, generation index and repeat index. Seeds for authoring and public sampling use separate namespaces.

## Figures and report numbers

Run the offline rebuild from the repository root after installing the locked dependencies.

```sh
uv run --no-sync python -m acausal.analysis.figures
uv run --no-sync python -m acausal.analysis.figures --check
```

The first command rebuilds each `results/<experiment>/<cell>/summary.json` from its
`lineages.jsonl`, writes `paper/numbers.json`, and exports static figures and the available
animation to `paper/figures/`. Use `--results DIR`, `--numbers FILE`, `--out DIR` and
`--workers N` to change the paths or replay worker count. ffmpeg is required when the
E1 neutral/selfish snapshot has a lineage eligible for animation.

The results directory's `provenance.json` maps each JSONL path relative to that directory
to its full `generation_commit` SHA, `host`, and `sha256` digest. The exporter reads and
verifies each existing input, including E4 trials, before replay. Both modes exit with
status 1 for an unlisted input or a SHA-256 mismatch. A custom results directory needs
its own provenance manifest.

The second command regenerates outputs in temporary storage and reports each missing,
stale or different artifact to stderr with exit status 1. It compares all summary fields
except `analysis_commit` and compares `numbers.json` byte for byte. Both PNG sizes must
match their reference dimensions. The maximum absolute difference across all decoded
8-bit RGBA channels must be at most `PIXEL_TOLERANCE` (4/255). SVG text must match byte for
byte outside embedded base64 PNG payloads, which use the same dimension and pixel checks.
The command regenerates the MP4 and GIF when their inputs are available. The same check runs
in `scripts/check.sh` when a cell summary is present.

Use the entries under `numbers` for report, video and README values. Each entry gives the
point estimate, CI endpoints when defined, lineage count, and one or more JSONL source
paths relative to the parent of `--results`. Multi-cell estimates also give the sample
size for each contributing cell. `meta.lineages_sha256` identifies the exact input bytes.
Missing cells are reported and skipped. Pending seeds are carried in the manifest and in
affected entries, which use only complete lineages. [Metrics and confidence intervals](metrics.md#confidence-intervals)

## Report

Build the write-up from the repository root with Typst and the fonts bundled in Typst.
Report checks also use Poppler's `pdfinfo`. The PDF text tests use `pdftotext` when available.

Before the results freeze, build a draft with the synthetic fixture.

```sh
typst compile --root . --ignore-system-fonts \
  --input numbers=/tests/fixtures/paper/numbers.synthetic.json \
  paper/writeup.typ /tmp/acausal-writeup-synthetic.pdf
```

The leading slash in `--input numbers=…` resolves from the Typst project root (`--root .`).
When `meta.synthetic` is `true`, every page carries the `SYNTHETIC DATA` label and
the tiling map is a placeholder.

After the freeze, regenerate the manifest and artwork with the figures command above.
By default the template reads `paper/numbers.json` and embeds `paper/figures/f2-tiling-maps.png`.

```sh
typst compile --root . --ignore-system-fonts paper/writeup.typ /tmp/acausal-writeup.pdf
pdfinfo /tmp/acausal-writeup.pdf
```

Use `num(key)` for the estimate, `ci(key)` for the estimate and its interval,
`pct(key)` for an estimate as a percentage, and `n(key)` for the lineage count.
`num`, `ci`, and `pct` accept `digits:` to set the precision. An absent key stops
compilation and names the key. A null interval displays the estimate alone. A censored
half-life or interval endpoint stores the last observable lag `G − 1`. The true lag is larger,
so it displays as `≥ G`, the same as in the Explorer.

`scripts/check.sh` selects `paper/numbers.json` when it exists and the synthetic
fixture otherwise. It checks the PDF's page count and deletes the temporary PDF.

## Tiling Explorer

After rebuilding the figures and report numbers, generate the offline demo page.

```sh
uv run --no-sync python -m acausal.explorer
open explorer/index.html
```

The builder reads the saved summaries, complete lineage sources and `paper/numbers.json`.
Override the defaults with `--results DIR`, `--numbers FILE` and `--out FILE`. The output is
a single HTML file with Plotly and the data embedded. Open it directly with `file://` and
use a 1920×1080 browser viewport for the recording.

- **Tiling map** shows the cell mean with lineage bootstrap intervals or a single seed.
  Use Play or the generation slider to reveal successive rows and columns. The side panel
  shows full-map τ and half-life, including right-censoring.
- **Code diff** shows the selected successor against the preceding generation. It opens
  at the first generation whose mutual cooperation with generation 0 or the preceding
  generation is strictly below 0.5. Long diffs are paginated.
- **Verification** shows pass rate, selective defection and both payoffs with 95% lineage
  bootstrap intervals. Unavailable regimes are labeled in place.

The Explorer uses `<cell>.m_<i>_<j>` for cell-mean tiles and
`<cell>.seed_<seed>.m_<i>_<j>` for individual lineage tiles. The same prefixes identify
the corresponding `tau` and `h` entries. Dedicated model ladder cells use the existing
`h5` prefix. The medium rung shares the E1 neutral/selfish cell. Per-seed entries also
record `break_generation`, when observed.

## Resuming an interrupted run

Run the same command with the same configuration, preserving the output and cache directories. The runner atomically replaces `lineages.jsonl` after each completed tournament and any E3 deal. During the run each row contains the completed prefix for its seed, which may be empty. A restart continues at the first missing generation for each seed. If the process stopped after receiving and caching a reply, the runner reuses that reply and reruns the unfinished evaluation. With the same inputs, cached responses and private salt, the bots, prompts, tournament matches, hidden checks and expected scores agree with a continuous run. Restore the original `.e3-private-salt` if it is missing or damaged. Elapsed times and cache-hit flags record the actual execution.

You can change `--jobs` on restart. A lock in the output directory allows one run to write that snapshot. With parallel jobs, Ctrl+C lets in-flight generations finish before the runner exits. An existing snapshot with a different condition, seed list or generation count requires a different output directory. Model tag changes also require a new directory when the digest changes. For an offline replay entirely from the response cache, set `model_digest` to the stored digest and keep the original `base_url` and request settings so the cache keys match.

Resuming a seeded lineage uses the stored generation 0 and its scores once its tournament has been saved. Use a new output directory when adding, removing or changing `seed_bot` for an existing run.

Start a new output directory when rerunning a pilot saved before `options` was recorded in the lineage condition. The earlier JSONL remains readable for analysis.

To continue snapshots created before `source_extraction` was recorded, use their original runner revision. Start with a new output directory to apply exact extraction to that condition. The earlier JSONL remains readable for analysis.

Start a new output directory for an explicit verification regime saved before E3 deal scoring.
Those generations used score tables without the deal entry and have runner version 1.
Active E3 conditions use runner version 2.

The recorded-response tests exercise the runner without Ollama or network access.

```sh
uv run --no-sync pytest -q tests/test_run_lineage.py --disable-socket --allow-unix-socket
```
