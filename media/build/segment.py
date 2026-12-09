"""Split a narration recording into the [cut] blocks of media/narration.txt.

    python media/build/segment.py <voice-audio> [--narration media/narration.txt]

Prints JSON with the total duration and one duration per block. The cut points are the
silences that best match where each block should end, judged by the block's share of the
words; longer silences are preferred, because a [cut] is read as a longer pause than a
[pause] or a sentence break. Check the printed per-block durations against the recording.
"""

import argparse
import json
import re
import subprocess
from itertools import pairwise
from pathlib import Path

SILENCE = re.compile(r"silence_(start|end): (-?[\d.]+)")


def duration(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return float(out)


def silences(path: Path, noise_db: int, minimum: float) -> list[tuple[float, float]]:
    log = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-i",
            path,
            "-af",
            f"silencedetect=noise={noise_db}dB:d={minimum}",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stderr
    events, spans, start = SILENCE.findall(log), [], None
    for kind, value in events:
        if kind == "start":
            start = max(0.0, float(value))
        elif start is not None:
            spans.append((start, float(value)))
            start = None
    if start is not None:
        spans.append((start, duration(path)))
    return spans


def block_words(narration: Path) -> list[int]:
    blocks = narration.read_text(encoding="utf-8").split("[cut]")
    return [len(re.sub(r"\[pause\]", " ", block).split()) for block in blocks]


def choose_cuts(spans, total, words, weight=8.0):
    """Pick one silence per block boundary, in order, by dynamic programming."""
    speech_start = spans[0][1] if spans and spans[0][0] <= 0.05 else 0.0
    speech_end = spans[-1][0] if spans and spans[-1][1] >= total - 0.05 else total
    inner = [s for s in spans if s[0] > speech_start + 0.05 and s[1] < speech_end - 0.05]
    cumulative, expected = 0, []
    for count in words[:-1]:
        cumulative += count
        expected.append(speech_start + (speech_end - speech_start) * cumulative / sum(words))
    k, n = len(expected), len(inner)
    if n < k:
        raise SystemExit(f"found {n} pauses, need {k}: lower --noise or --minimum")
    inf = float("inf")
    cost = [[inf] * n for _ in range(k)]
    back = [[-1] * n for _ in range(k)]
    for j, (a, b) in enumerate(inner):
        cost[0][j] = abs((a + b) / 2 - expected[0]) - weight * (b - a)
    for i in range(1, k):
        for j, (a, b) in enumerate(inner):
            here = abs((a + b) / 2 - expected[i]) - weight * (b - a)
            best = min(range(j), key=lambda p: cost[i - 1][p], default=None)
            if best is not None and cost[i - 1][best] < inf:
                cost[i][j], back[i][j] = cost[i - 1][best] + here, best
    j = min(range(n), key=lambda p: cost[k - 1][p])
    picks = []
    for i in range(k - 1, -1, -1):
        picks.append(inner[j])
        j = back[i][j]
    return list(reversed(picks)), expected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("voice", type=Path)
    parser.add_argument("--narration", type=Path, default=Path("media/narration.txt"))
    parser.add_argument("--noise", type=int, default=-35)
    parser.add_argument("--minimum", type=float, default=0.35)
    args = parser.parse_args()
    total = duration(args.voice)
    words = block_words(args.narration)
    picks, expected = choose_cuts(silences(args.voice, args.noise, args.minimum), total, words)
    cuts = [(a + b) / 2 for a, b in picks]
    bounds = [0.0, *cuts, total]
    print(
        json.dumps(
            {
                "total": round(total, 3),
                "durations": [round(b - a, 3) for a, b in pairwise(bounds)],
                "cuts": [round(c, 3) for c in cuts],
                "pause_lengths": [round(b - a, 3) for a, b in picks],
                "expected": [round(e, 3) for e in expected],
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
