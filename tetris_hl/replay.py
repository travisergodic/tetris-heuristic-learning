"""Replay one seed as text, or as a GIF, to look at how a policy fails."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterator, NamedTuple

from .env import HEIGHT, LINE_SCORES, MAX_PIECES, Board, Obs, TetrisEnv
from .policy import VERSIONS, make_policy


class Frame(NamedTuple):
    step: int
    obs: Obs  # what the policy saw
    action: tuple[int, int]
    lines: int
    score: int
    board: Board  # after the action


def frames(policy_name: str, seed: int, max_pieces: int = MAX_PIECES) -> Iterator[Frame]:
    env, policy = TetrisEnv(max_pieces), make_policy(policy_name)
    obs, done, score, step = env.reset(seed), False, 0, 0
    policy.reset(seed)
    while not done:
        action, before = policy.act(obs), obs
        obs, reward, terminated, truncated, info = env.step(action)
        score, step, done = score + reward, step + 1, terminated or truncated
        yield Frame(step, before, action, info["lines"], score, obs.board)


def render(board: Board) -> str:
    top = max(max(c.bit_length() for c in board), 1)
    return "\n".join(
        f"{r:2d} |" + "".join("#" if c >> r & 1 else "." for c in board) + "|"
        for r in reversed(range(top))
    )


def write_gif(path: Path, selected: list[Frame], cell: int = 12, ms: int = 60) -> None:
    from PIL import Image, ImageDraw  # optional dependency

    images = []
    for frame in selected:
        image = Image.new("RGB", (10 * cell + 1, HEIGHT * cell + 21), "#16181d")
        draw = ImageDraw.Draw(image)
        draw.text((3, 4), f"{frame.step:3d}  {frame.score}", fill="#e8e8e8")
        for c, column in enumerate(frame.board):
            for r in range(HEIGHT):
                x, y = c * cell, 20 + (HEIGHT - 1 - r) * cell
                fill = "#4c9be8" if column >> r & 1 else "#20242c"
                draw.rectangle((x + 1, y + 1, x + cell - 1, y + cell - 1), fill=fill)
        images.append(image)
    images[0].save(path, save_all=True, append_images=images[1:], duration=ms, loop=0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", default="best", choices=["random", "best", *VERSIONS])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--last", type=int, default=5, help="print only the last N frames")
    parser.add_argument("--small-clears", action="store_true", help="only 1-3 line clears")
    parser.add_argument("--gif", type=Path, help="write a GIF of the whole episode instead")
    args = parser.parse_args()

    selected = list(frames(args.policy, args.seed))
    if args.gif:
        write_gif(args.gif, selected)
        return
    if args.small_clears:
        selected = [f for f in selected if 0 < f.lines < len(LINE_SCORES) - 1]
    for f in selected[-args.last :]:
        print(f"step={f.step} piece={f.obs.current} next={f.obs.next} action={f.action} "
              f"lines={f.lines} score={f.score}\nbefore:\n{render(f.obs.board)}\nafter:\n{render(f.board)}\n")


if __name__ == "__main__":
    main()
