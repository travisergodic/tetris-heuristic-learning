"""Handwritten Tetris policies. Every named version stays callable."""

from __future__ import annotations

import random
from dataclasses import dataclass, replace
from functools import partial

from .env import Action, Board, Obs, Placement, placements


@dataclass(frozen=True)
class Config:
    height: float = 0.5
    holes: float = 4.0
    bumpiness: float = 0.5
    lines: float = 1.0
    row_transitions: float = 0.0
    column_transitions: float = 0.0
    wells: float = 0.0
    landing: float = 0.0
    # Tetris mode: keep column 9 open, spend it only on four-line clears.
    danger_height: int = 0  # stack height at which tetris mode is abandoned; 0 = never used
    well_fill: float = 20.0
    small_clear: float = 15.0
    tetris: float = 100.0
    burn: float | None = None  # danger-mode reward per cleared line; None = switch to ``value``
    lookahead: bool = False  # also search the visible next piece
    well_by_cells: bool = False  # price the well by filled cells instead of by height


def features(board: Board) -> tuple[list[int], int, int]:
    """Return ``(heights, holes, bumpiness)``."""

    heights = [c.bit_length() for c in board]
    holes = sum(heights) - sum(c.bit_count() for c in board)
    return heights, holes, sum(abs(a - b) for a, b in zip(heights, heights[1:]))


def row_transitions(board: Board) -> int:
    """Count filled/empty changes along rows, with walls counted as filled."""

    wall = (1 << max(c.bit_length() for c in board)) - 1
    edges = zip((wall, *board), (*board, wall))
    return sum((a ^ b).bit_count() for a, b in edges)


def column_transitions(board: Board) -> int:
    """Count filled/empty changes along columns, with the floor counted as filled."""

    return sum((c ^ (c << 1 | 1)).bit_count() for c in board)


def well_sums(heights: list[int]) -> int:
    """Sum 1 + 2 + ... + depth over every column lower than both neighbours."""

    total = 0
    for left, h, right in zip((20, *heights), heights, (*heights[1:], 20)):
        depth = min(left, right) - h
        if depth > 0:
            total += depth * (depth + 1) // 2
    return total


class HeuristicPolicy:
    def __init__(self, config: Config) -> None:
        self.cfg = config

    def reset(self, seed: int) -> None:
        pass

    def value(self, p: Placement) -> float:
        heights, holes, bumpiness = features(p.board)
        c = self.cfg
        return (
            c.lines * p.lines
            - c.height * sum(heights) / 10
            - c.holes * holes
            - c.bumpiness * bumpiness
            - c.row_transitions * row_transitions(p.board)
            - c.column_transitions * column_transitions(p.board)
            - c.wells * well_sums(heights)
            - c.landing * p.landing_row
        )

    def move_value(self, p: Placement, danger: bool) -> float:
        """Value of the move itself; adds up along a line of play."""

        c = self.cfg
        small = c.burn if danger else -c.small_clear
        return (c.tetris if p.lines == 4 else small * p.lines) - c.landing * p.landing_row

    def board_value(self, board: Board) -> float:
        """Value of a resting board."""

        c = self.cfg
        stack = board[:-1]
        heights, holes, _ = features(stack)
        well = board[-1].bit_count() if c.well_by_cells else board[-1].bit_length()
        return (
            -c.well_fill * well
            - c.holes * holes
            - c.row_transitions * row_transitions(stack)
            - c.column_transitions * column_transitions(stack)
            - c.wells * well_sums(heights)
        )

    def line_value(self, p: Placement, following: str, danger: bool) -> float:
        """Value of a move, after the best reply with the next piece if it is searched."""

        if self.cfg.lookahead:
            replies = placements(p.board, following)
            rest = max((self.move_value(q, danger) + self.board_value(q.board) for q in replies), default=-1e9)
        else:
            rest = self.board_value(p.board)
        return self.move_value(p, danger) + rest

    def act(self, obs: Obs) -> Action:
        danger = max(obs.board).bit_length() >= self.cfg.danger_height
        if danger and self.cfg.burn is None:
            value = self.value
        else:
            value = partial(self.line_value, following=obs.next, danger=danger)
        return max(placements(obs.board, obs.current), key=value).action


class RandomPolicy:
    def reset(self, seed: int) -> None:
        self._rng = random.Random(seed)

    def act(self, obs: Obs) -> Action:
        return self._rng.choice(placements(obs.board, obs.current)).action


VERSIONS = {
    "v0": Config(),
    "v1": Config(height=0, bumpiness=0, holes=4, lines=3, row_transitions=3, column_transitions=9, wells=3, landing=4),
}
VERSIONS["v2"] = replace(VERSIONS["v1"], danger_height=12)
VERSIONS["v3"] = replace(VERSIONS["v2"], burn=5)
VERSIONS["v4"] = replace(VERSIONS["v3"], lookahead=True)
VERSIONS["v5"] = replace(VERSIONS["v4"], well_by_cells=True)
BEST = "v5"


def make_policy(name: str, config: Config | None = None) -> HeuristicPolicy | RandomPolicy:
    if name == "random":
        return RandomPolicy()
    return HeuristicPolicy(config or VERSIONS[BEST if name == "best" else name])
