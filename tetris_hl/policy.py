"""Handwritten Tetris policies. Every named version stays callable."""

from __future__ import annotations

import random
from dataclasses import dataclass

from .env import Action, Board, Obs, Placement, placements


@dataclass(frozen=True)
class Config:
    height: float = 0.5
    holes: float = 4.0
    bumpiness: float = 0.5
    lines: float = 1.0


def features(board: Board) -> tuple[list[int], int, int]:
    """Return ``(heights, holes, bumpiness)``."""

    heights = [c.bit_length() for c in board]
    holes = sum(heights) - sum(c.bit_count() for c in board)
    return heights, holes, sum(abs(a - b) for a, b in zip(heights, heights[1:]))


class HeuristicPolicy:
    def __init__(self, config: Config) -> None:
        self.cfg = config

    def reset(self, seed: int) -> None:
        pass

    def value(self, p: Placement) -> float:
        heights, holes, bumpiness = features(p.board)
        c = self.cfg
        return c.lines * p.lines - c.height * sum(heights) / 10 - c.holes * holes - c.bumpiness * bumpiness

    def act(self, obs: Obs) -> Action:
        return max(placements(obs.board, obs.current), key=self.value).action


class RandomPolicy:
    def reset(self, seed: int) -> None:
        self._rng = random.Random(seed)

    def act(self, obs: Obs) -> Action:
        return self._rng.choice(placements(obs.board, obs.current)).action


VERSIONS = {"v0": Config()}
BEST = "v0"


def make_policy(name: str, config: Config | None = None) -> HeuristicPolicy | RandomPolicy:
    if name == "random":
        return RandomPolicy()
    return HeuristicPolicy(config or VERSIONS[BEST if name == "best" else name])
