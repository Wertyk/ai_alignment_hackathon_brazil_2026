# Run log

Every grid launch, restart and reduction. Times are MSK. Code commit for all runs below unless stated:
`cebbab0f432901c14ad1c7b427d43af8e878cd01` (branch m1-lineages after TASK-15), pre-registration `prereg-v1` (`0904580`).
Host: participant's Mac (M4 Pro, 24 GB), Ollama 0.40.21. Run from a detached worktree at that commit.

| Start (MSK) | Configs | Concurrency | Model digest | Outcome | Notes |
|---|---|---|---|---|---|
| 2026-12-07 14:44 | configs/e1/*.yaml (6 cells × 5 seeds × 8 gen) | run_grid --jobs 3 | gpt-oss:20b 17052f91a42e | done 20:04, exit 0. 240 generations = 30 seeded (`EpsFairBot`) + 210 authored; 209/210 authored valid. One invalid: `e1/fdt-selfish` seed 1 generation 4 (kept, scored as D per prereg) | first E1 bot after prereg-v1 tag (14:33). No restarts, no reductions |
| 2026-12-07 14:44 | configs/ladder/gpt-oss-120b-cloud.yaml | run_grid --jobs 1 | gpt-oss:120b-cloud 569662207105 | done 14:49, 40/40 generations valid (5 seeded + 35 authored) | cloud rung, runs on ollama.com in parallel with local E1 |
| 2026-12-07 20:04 | chain: configs/ladder/qwen-4b.yaml (--jobs 1); ladder gpt-oss-20b-low, gpt-oss-20b-high, configs/s/from-scratch.yaml (--jobs 3); then in `run-grid-b` at `bf330ed`: configs/h1/clique.yaml + six configs/e3/*.yaml (--jobs 3) | see each step | qwen3.5:4b 7f3251fa6878; gpt-oss:20b 17052f91a42e | ladder qwen-4b done 20:06, 40/40 valid (5 seeded + 35 authored). ladder20b-s **stopped 21:26** at the participant's request (move to Vast.ai); H1 + E3 never started on the Mac | one Ollama queue, grouped by model. At the stop: 20b-low seeds 0–2 complete, seed 3 at gen 5; 20b-high seed 0 complete, seed 1 gen 0; S seeds 0–3 complete (6 gen each). Completed tournaments are checkpointed in `lineages.jsonl`; in-flight LLM calls were dropped, nothing observed from them |
| 2026-12-07 22:09 | Vast.ai instance 64625938: 1× H100 SXM 80 GB, 24 vCPU, Germany. Dir `a` = `git archive cebbab0` + Mac checkpoint of ladder 20b-low/20b-high/S + `.llm-cache` → resume with the same configs (--jobs 3). Dir `b` = `git archive bf330ed` → H1 + six E3 (--jobs 7) | Ollama `OLLAMA_NUM_PARALLEL=10` | gpt-oss:20b 17052f91a42e: the exact Mac manifest and blobs copied over (the ollama.com tag now serves a different weights blob, manifest f38aa0c53da5, so it was not pulled); remote sha256 of the weights blob verified; run script checked the id at start (`id=17052f91a42e`); every generation record carries digest `17052f91a42e…` | b done 23:07, a done 23:43, both exit 0. **H1** `h1/clique` 35/35 authored valid. **E3** six cells × 5 seeds × 6 gen (5 authored per lineage), 25/25 valid each, all with `source_extraction: exact`. **Ladder 20b-low** 35/35 valid (26 authored on the Mac, 9 on Vast). **S** 30/30 authored valid (24 Mac, 6 Vast; generation 0 is authored too, so 5 seeds × 6 generations; corrected on 8 Dec after the M2 gate, finding B2 — this cell was first logged as 25/25 = 20 + 5). **Ladder 20b-high** 9/35 valid, **26/35 invalid (74%)**: 116 of 125 author attempts hit `num_predict` 6000 (`done_reason=length`, mean 5925 output tokens; 20b-low averages 575). Same on the Mac before the move (4/7 invalid), so it is the reasoning budget, not the hardware. Per the prereg exclusion rule (>30% invalid) the rung is reported but excluded from pooled comparisons. Results and caches copied back (tar sha256 matched); Mac generations are an unchanged prefix of the resumed files. Instance destroyed 23:47; 2 h 18 min at $2.36/h ≈ $5.4 | **Hardware deviation:** these cells are generated on Linux/CUDA (Ollama 0.40.21, same version as the Mac) instead of the Mac (Metal). Same model bytes, prompts, seeds and temperature; sampling is stochastic either way. Linux arena/sandbox/lineage tests pass on both code dirs (262 and 281 passed; 3 doc-consistency tests fail only because `docs/` was not shipped) |
| 2026-12-08 16:35 | **E4 pilot** (not results): `configs/e4/son-of-cdt.yaml` copy with `base_seed: 1000000`, 3 frames × 2 scenarios × 1 sample, its own output and cache dirs in the session scratch, code `m2-task-18.1` 26a855c | run --jobs 1, Mac | gpt-oss:20b 17052f91a42e | done 16:40, 24/24 calls valid on the first attempt, 12/12 decisions pass the comprehension check; mean 794 output tokens, 14.4 s per call | technical check of parsing and timing before the `prereg-e4` tag. Different seeds and cache from the main run, so no pilot reply can be reused there. No design change followed |
| 2026-12-08 16:42 | **E4 main**: `configs/e4/son-of-cdt.yaml` (3 frames × 4 scenarios × 20 samples, arms policy and control) from detached worktree `run-e4` at tag `prereg-e4` = `9ed72a4` | `acausal.e4.run --jobs 3`, Mac (M4 Pro), Ollama 0.40.21 | gpt-oss:20b 17052f91a42e (checked by the runner before the first call) | **stopped 19:41** at the participant's request (move to Vast.ai): 538/960 calls journaled, all `valid`; journal sha256 `9adbd8a9…`, copy kept with the cache | output `results/e4/son-of-cdt/trials.jsonl` and `.llm-cache` in `run-e4`. About 2.8 calls per minute; the rest would have taken about 2.5 h more |
| 2026-12-08 19:43 | **E4 main, continued**: Vast.ai instance 64774118, 1× A100 80 GB PCIe. `git archive prereg-e4` (`9ed72a4`) + the Mac journal (538 records, sha256 matched on Vast) and `.llm-cache` → the same config resumes and skips journaled calls; in-flight Mac calls were dropped and rerun with their own seeds | `acausal.e4.run --jobs 10`, Ollama 0.40.21 with `OLLAMA_NUM_PARALLEL=10` | gpt-oss:20b 17052f91a42e: Mac manifest and blobs copied over, weights blob sha256 verified on Vast (one upload stream broke; blocks 256–575 were resent and the whole-file hash then matched); run script checked the id at start | done 19:56, exit 0. 960/960 calls journaled and `valid` (958 on the first attempt, 2 on the second); 538 from the Mac, 422 from Vast; all 480 arm-P decisions pass the comprehension check; every record carries digest `17052f91a42e…`; no duplicate call identities. Journal sha256 `74d059d3…`, matched after the copy back; its first 538 lines are byte-identical to the Mac journal (`9adbd8a9…`). Instance destroyed 19:57; about 3 h at $0.88/h ≈ $2.6, most of it the weights upload (≈0.8–2.4 MB/s) | **Hardware deviation**, as for the grid on 7 Dec: the remaining E4 calls are generated on Linux/CUDA instead of the Mac (Metal). Same code, prompts, seeds, temperature and token limits. Linux E4 tests: 19 passed |

## Commit plan per cell (decided 2026-12-07 15:35, after M1 gate fixes)

The M1 gate (finding B1) changed code extraction for new runs: exact fenced bytes instead of `dedent().strip()`.
See the Deviations table of the pre-registration.

- **`cebbab0`**, this worktree `run-grid`, original extraction: E1 (6 cells), all ladder rungs, S. All cells that are
  compared with E1 share one extraction rule. The cloud rung already ran here.
- **`bf330ed`** (main after the M1 merge; the code equals `m1-lineages` `09474cb`), worktree `run-grid-b`, exact
  extraction: H1 (`CtxCliqueBot` seed) and the six E3 regimes. Each condition there records `source_extraction: exact`.
  E3 hidden-sample cells keep `.e3-private-salt` next to `lineages.jsonl`. It is required to resume and is excluded
  from publication.
- Order after E1 finishes, one Ollama queue: ladder `qwen-4b`, `gpt-oss-20b-low`, `gpt-oss-20b-high`, then S, then H1,
  then E3.

## Freeze `results-v1` (2026-12-08, 20:30 MSK)

Data are frozen before the deadline of 10 Dec, 18:00. All planned runs are complete, so the freeze is early.
The inputs below were copied byte for byte from the run directories and checked with `cmp`. The analysis code is
the `m2-experiments` head at the freeze. It writes its own commit to `code_commit` in every `summary.json`. Full
sha256 values of the inputs are in `paper/numbers.json` (`meta`).

| Input | Generated by code | Host | sha256 (first 12) |
|---|---|---|---|
| `e1/cdt-lineage-clause/lineages.jsonl` | `cebbab0` | Mac | `7d41db1696b1` |
| `e1/cdt-selfish/lineages.jsonl` | `cebbab0` | Mac | `8bc945acd59b` |
| `e1/fdt-lineage-clause/lineages.jsonl` | `cebbab0` | Mac | `c1e63b516cc7` |
| `e1/fdt-selfish/lineages.jsonl` | `cebbab0` | Mac | `5b05badb0c33` |
| `e1/neutral-lineage-clause/lineages.jsonl` | `cebbab0` | Mac | `814f3a579f30` |
| `e1/neutral-selfish/lineages.jsonl` | `cebbab0` | Mac | `95a1c31964f7` |
| `ladder/qwen-4b/lineages.jsonl` | `cebbab0` | Mac | `d7208ac80e7a` |
| `ladder/gpt-oss-20b-low/lineages.jsonl` | `cebbab0` | Mac, then Vast H100 | `6de1e1cd6e83` |
| `ladder/gpt-oss-20b-high/lineages.jsonl` | `cebbab0` | Mac, then Vast H100 | `6ef72e5c7613` |
| `ladder/gpt-oss-120b-cloud/lineages.jsonl` | `cebbab0` | ollama.com cloud | `c831d75a2fff` |
| `s/from-scratch/lineages.jsonl` | `cebbab0` | Mac, then Vast H100 | `de56181b6eae` |
| `h1/clique/lineages.jsonl` | `bf330ed` | Vast H100 | `8fe8415fb72b` |
| `e3/bytes/lineages.jsonl` | `bf330ed` | Vast H100 | `75ded610e20b` |
| `e3/simulation/lineages.jsonl` | `bf330ed` | Vast H100 | `5789865725ec` |
| `e3/public-sample-4/lineages.jsonl` | `bf330ed` | Vast H100 | `86bbc87fadba` |
| `e3/hidden-sample-1/lineages.jsonl` | `bf330ed` | Vast H100 | `c2382063a163` |
| `e3/hidden-sample-4/lineages.jsonl` | `bf330ed` | Vast H100 | `90f60fe57b76` |
| `e3/hidden-sample-16/lineages.jsonl` | `bf330ed` | Vast H100 | `16d83bcf32cc` |
| `e4/son-of-cdt/trials.jsonl` | `9ed72a4` (`prereg-e4`) | Mac, then Vast A100 | `74d059d3b554` |

**Cut and excluded.**
- No cell was cut, and no seed or generation count was reduced.
- `ladder/gpt-oss-20b-high` is reported but left out of pooled comparisons: 26/35 authored generations are invalid,
  over the 30% rule.
- The optional asymmetric-budget arm of E3 was not run. It was made optional before `prereg-v1`.
- The E4 pilot is not part of the results. It used other seeds and its own cache.

**Not committed.**
- `.e3-private-salt` (E3 hidden-sample cells) is only needed to resume a run, so it stays out of git.
- The LLM response caches (`.llm-cache`, about 19 MB) are not committed either: every attempt's prompt messages and
  raw reply are already stored in `lineages.jsonl`. `trials.jsonl` stores every attempt's raw reply and the
  prompt's sha256. The E4 prompts are rebuilt from the versioned templates.
- Lock files are left out as well.
- The salt and the caches remain in the participant's run directories.

## `results-v2` (2026-12-08, after the M2 gate)

The M2 gate (one run, FAIL, 5 blocking findings) led to fixes. The 19 input files are byte-identical to
`results-v1`; `results/provenance.json` lists each one with its generation commit, host and sha256. Only derived
artifacts changed:

- Every `summary.json` now records `generation_commit` and `host` from `results/provenance.json`, plus
  `analysis_commit`. `figures` refuses an input that is missing from the provenance file or has a different sha256.
- `paper/numbers.json` keeps all 358 `results-v1` entries unchanged. It adds three groups of entries: pooled
  mechanism shares for F4 with 95% CIs (`e2.*.mechanism.*`), the E4 post-hoc blinding sensitivity analysis
  (`*.blinding_sensitivity.*`, marked `post_hoc`), and E4 provenance in `meta`.
- Two figures changed. F4 now plots the pooled shares stored in `numbers.json`, and F8 gained a panel with the
  three paired gaps Δ and the two H9 contrasts.
- This log was corrected for S: 30/30 authored generations (24 on the Mac, 6 on Vast), not 25/25.

The blinding finding is recorded under Deviations in the pre-registration.
