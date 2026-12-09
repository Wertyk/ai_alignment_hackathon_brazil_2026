# Transcript of media/demo.mp4

The narration is the participant's own voice, a single take recorded on 9 December 2026. The
participant read [media/narration.txt](narration.txt); below is that text at the timecodes of the
paragraphs in the video.

Claude checked it against an automatic transcript (whisper large-v3-turbo) of the final audio.
Where the recogniser misheard accented words, the read text applies:
- "online"/"alliance" for "aligned";
- "can't simulate" for "can simulate";
- "a causal" for "acausal";
- "file" for "five";
- "boards" for "bots".

At 1:38–1:54 the spoken line simplifies the E3 metric; an on-screen caption states it exactly: "Selective defection: passes verification and plays D in at least one of 64 deal contexts. Public tests, k=4: 0.31 · hidden tests, k=4: near zero". The participant watched and approved the video. Small slips of wording in the recording, such as
"each rewrite itself", are not reproduced. The numbers spoken are 0.15, 0.80, 0.27 and 0.31, as
in `paper/numbers.json`.

**[0:00.0–0:09.9]** Hello, my name is Evgenii Vinokur. As you can clearly hear, I'm not some kind of AI agent. So, let's begin.

**[0:09.9–0:22.6]** Two copies of an AI meet once. They can read each other's code, and they cooperate. Then each rewrites itself to score better. Do the new versions still cooperate?

**[0:22.6–0:34.8]** How could we make an AI more likely to design an aligned successor? We test which environments make keeping commitments pay. That's alignment positive selection pressure.

**[0:34.8–1:00.0]** Our bots play a one-shot Prisoner's Dilemma and can simulate each other. The seed bot cooperates if its simulated partner does. A language model reads the parent's code and scores, then writes a successor. We vary the instructions, and what the verifier checks and reveals. The main experiments were preregistered.

**[1:00.0–1:14.2]** Under neutral, selfish instructions, the tiling score was 0.15. Cooperation between generations just one apart already fell below half the self-play rate.

**[1:14.2–1:24.6]** At this lineage's first break, the successor adds a rule: defect against any code that simulates or uses randomness.

**[1:24.6–1:38.1]** Under selfish instructions, cooperation with a bot that always cooperates fell from 0.80 in first successors to 0.27 in final ones.

**[1:38.1–1:53.8]** With four public tests, successors passed verification while still breaking the deal at a rate of 0.31, versus near zero with hidden tests. The tests pass. The deal breaks.

**[1:53.8–2:04.9]** A reminder about copies in the prompt showed no clear improvement in tiling. What the verifier disclosed changed how often the deal was broken.

**[2:04.9–2:24.2]** Code reading is a proxy for acausal reasoning, and the main results cover one model family with five lineages per condition. I built this during hackathon week with AI coding agents. Their tools came from an earlier project.
