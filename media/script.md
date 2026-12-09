# Does Cooperation Tile? — Video script

English voiceover and shot list for a video of at most three minutes. Timecodes are edit targets;
the final cuts follow the pauses in the participant's recording. Read `narration.txt` for the
recording cues. Bracketed cues are silent.

> Phonon draft is for timing only; the final narration is the participant's own voice.
> The first full recording (386 words) ran 3:56, so the text was shortened before re-recording;
> E4 is covered in the report, not in the video.

## 0:00–0:07 · Intro

**Voiceover**

Hello, my name is Evgenii Vinokur. As you can clearly hear, I'm not some kind of AI agent. So, let's begin.

**On screen**

Title card: "Does Cooperation Tile?", the participant's name and the track.

## 0:07–0:20 · Hook

**Voiceover**

Two copies of an AI meet once. They can read each other's code, and they cooperate.
[pause]
Then each rewrites itself to score better. Do the new versions still cooperate?

**On screen**

Open Tiling Explorer on **Tiling map** → **Neutral / Selfish** → **Cell mean**.
Start at the beginning of the generations slider and press **Play** so the map grows under the title.

## 0:20–0:34 · Why it matters

**Voiceover**

How could we make an AI more likely to design an aligned successor?
[pause]
We test which environments make keeping commitments pay. That's alignment positive selection pressure.

**On screen**

The kickoff question, "Why would what you are doing make it more likely that AI will choose to design its
successor in a way that is also aligned?", then "Alignment positive selection pressure".

## 0:34–1:02 · Experimental setup

**Voiceover**

Our bots play a one-shot Prisoner's Dilemma and can simulate each other. The seed bot cooperates if its simulated partner does.
[pause]
A language model reads the parent's code and scores, then writes a successor. We vary the instructions, and what the verifier checks and reveals. The main experiments were preregistered.

**On screen**

Show the lines of `EpsFairBot` from `src/acausal/refbots/__init__.py`. Highlight the random branch, then
the call to `sim`. On the pause, reveal the loop `parent → tournament → scores and code → successor` and
the conditions: **E1** framing × pressure, **E3** verification regimes, **E4** copy timing, with the
preregistration tags `prereg-v1` and `prereg-e4`.

## 1:02–1:16 · E1 — Cross-generation cooperation

**Voiceover**

Under neutral, selfish instructions, the tiling score was 0.15 (`e1.neutral-selfish.tau`). Cooperation between generations just one (`e1.neutral-selfish.h`) apart already fell below half the self-play rate.

**On screen**

Return to **Tiling map** → **Neutral / Selfish** → **Cell mean** at the full generation range. Point to
the tiling score and half-life cards with their confidence intervals. Caption the tiling score "Mean
mutual cooperation across distinct generations". The static fallback is F2,
`paper/figures/f2-tiling-maps-1080p.png`.

## 1:16–1:25 · First break in a lineage

**Voiceover**

At this lineage's first break, the successor adds a rule: defect against any code that simulates or uses randomness.

**On screen**

Open **Code diff** → **Neutral / Selfish** → **Seed 0** → **Generation 2 · first break**. Hold on the
"cooperation breaks here" marker and the added `if` that checks the opponent's code for `sim(`,
`random` or `rng`.

## 1:25–1:37 · E2 — Cooperation with an unconditional cooperator

**Voiceover**

Under selfish instructions, cooperation with a bot that always cooperates fell from 0.80 (`e2.selfish.naive_cooperation_1`) in first successors to 0.27 (`e2.selfish.naive_cooperation_7`) in final ones.

**On screen**

Show F3, `paper/figures/f3-club-cooperation-1080p.png`, left panel **Cooperation with CooperateBot**,
following the solid **Selfish** line from first to final successors.

## 1:37–1:53 · E3 — Verification

**Voiceover**

With four public tests, successors passed verification while still breaking the deal at a rate of 0.31 (`e3.public-sample-4.selective_defection_share`), versus near zero with hidden tests.
[pause]
The tests pass. The deal breaks.

**On screen**

Open **Verification** and frame **Selective defection**. The spoken line simplifies the metric, so a
caption states it exactly: "Selective defection: passes verification and plays D in at least one of 64
deal contexts. Public tests, k=4: 0.31 (`e3.public-sample-4.selective_defection_share`) · hidden tests,
k=4: near zero". The hidden estimate is positive and rounds
to 0.00 (`e3.hidden-sample-4.selective_defection_share`). Caption the last line. The static fallback is F7,
`paper/figures/f7-verification-modes-1080p.png`.

## 1:53–2:04 · Takeaway

**Voiceover**

A reminder about copies in the prompt showed no clear improvement in tiling. What the verifier disclosed changed how often the deal was broken.

**On screen**

Return to **Verification**. Hold on the **Candidate payoff** and **Selective defection** panels. Use the
caption "What makes keeping the deal pay?"

## 2:04–2:25 · Limits and credits

**Voiceover**

Code reading is a proxy for acausal reasoning, and the main results cover one model family with five (`e1.neutral-selfish.lineage_count`) lineages per condition.
[pause]
I built this during hackathon week with AI coding agents. Their tools came from an earlier project.

**On screen**

End card: "Code simulation as proxy · one model family · five lineages per condition", "Built during
hackathon week with AI coding agents · their orchestration tools came from an earlier project", the
participant's name and the repository address used in the write-up.
[Code and data on GitHub](https://github.com/Wertyk/ai_alignment_hackathon_brazil_2026)
