"""Record the real game screen as an MP4 (needs the ffmpeg program)."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np

from .env import MAX_FRAMES, AtariTetris
from .policy import CyclePlanner


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=int, default=0, help="first game frame to keep")
    parser.add_argument("--frames", type=int, default=3600, help="game frames to keep (60 per second)")
    args = parser.parse_args()

    encoder = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "160x210", "-r", "60",
         "-i", "-", "-vf", "scale=640:420:flags=neighbor", "-pix_fmt", "yuv420p", "-crf", "20", str(args.output)],
        stdin=subprocess.PIPE,
    )  # fmt: skip
    game = AtariTetris()

    def keep(obs: np.ndarray) -> None:
        if args.start <= game.frame < args.start + args.frames:
            encoder.stdin.write(obs[0].transpose(1, 2, 0).tobytes())

    game.on_frame = keep
    policy, spawn = CyclePlanner(max_frames=MAX_FRAMES), game.start()
    while spawn and game.frame < args.start + args.frames:
        spawn = game.play(policy.act(spawn))
    encoder.stdin.close()
    encoder.wait()


if __name__ == "__main__":
    main()
