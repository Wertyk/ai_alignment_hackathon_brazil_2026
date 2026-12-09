"""Cut the stage out of a window recording, align it with the voice and write the MP4.

    python media/build/assemble.py <window-recording.mp4> <voice-audio> <out.mp4>

The show page (media/show/index.html) is black until it starts. The black area of an early
frame locates the stage inside the browser window, and the end of that black interval marks
time zero of the voice. The output is 1920x1080, 30 fps, H.264 with AAC audio, exactly as long
as the voice.
"""

import argparse
import re
import subprocess
import tempfile
from pathlib import Path

from PIL import Image


def run(*args: str) -> str:
    result = subprocess.run(args, capture_output=True, text=True, check=True)
    return result.stdout + result.stderr


def duration(path: Path) -> float:
    return float(
        run(
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "csv=p=0",
            str(path),
        ).strip()
    )


def _longest_run(flags: list[bool]) -> tuple[int, int] | None:
    best, start = None, None
    for index, flag in enumerate([*flags, False]):
        if flag and start is None:
            start = index
        elif not flag and start is not None:
            if best is None or index - start > best[1] - best[0]:
                best = (start, index)
            start = None
    return best


def stage_crop(video: Path, at: float) -> str:
    """Bounding box of the black stage in the frame at `at` seconds, as an ffmpeg crop."""
    with tempfile.TemporaryDirectory() as directory:
        frame = Path(directory) / "frame.png"
        run("ffmpeg", "-v", "error", "-ss", str(at), "-i", str(video), "-frames:v", "1", str(frame))
        image = Image.open(frame).convert("L")
    width_px, height_px = image.size
    pixels = image.load()
    black = [[pixels[x, y] < 12 for x in range(width_px)] for y in range(height_px)]
    rows = _longest_run([sum(row) > 0.98 * width_px for row in black])
    if rows is None:
        raise SystemExit("no black stage found in the first frame")
    top, bottom = rows
    columns = _longest_run(
        [
            sum(black[y][x] for y in range(top, bottom)) > 0.98 * (bottom - top)
            for x in range(width_px)
        ]
    )
    left, right = columns
    width, height = (right - left) // 2 * 2, (bottom - top) // 2 * 2
    if abs(width / height - 16 / 9) > 0.02:
        raise SystemExit(f"stage box {width}x{height} is not 16:9; is the stage fully visible?")
    return f"{width}:{height}:{left}:{top}"


def sync_time(video: Path, crop: str) -> float:
    log = run(
        "ffmpeg",
        "-hide_banner",
        "-i",
        str(video),
        "-vf",
        f"crop={crop},blackdetect=d=0.2:pix_th=0.08",
        "-an",
        "-f",
        "null",
        "-",
    )
    ends = [float(value) for value in re.findall(r"black_end:([\d.]+)", log)]
    if not ends:
        raise SystemExit("the black lead-in was not detected")
    return ends[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("recording", type=Path)
    parser.add_argument("voice", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    crop = stage_crop(args.recording, 0.3)
    start = sync_time(args.recording, crop)
    length = duration(args.voice)
    run(
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-ss",
        f"{start:.3f}",
        "-i",
        str(args.recording),
        "-i",
        str(args.voice),
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-t",
        f"{length:.3f}",
        "-vf",
        f"crop={crop},scale=1920:1080:flags=lanczos,fps=30,format=yuv420p",
        "-c:v",
        "libx264",
        "-preset",
        "slow",
        "-crf",
        "18",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-ar",
        "48000",
        "-movflags",
        "+faststart",
        str(args.out),
    )
    print(
        f"stage {crop}, voice starts at {start:.3f} s of the recording, "
        f"output {duration(args.out):.2f} s -> {args.out}"
    )


if __name__ == "__main__":
    main()
