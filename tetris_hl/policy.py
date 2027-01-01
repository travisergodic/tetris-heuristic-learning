"""Handwritten Tetris policies. Every named version stays callable."""

from __future__ import annotations

import heapq
import random
from dataclasses import dataclass, replace
from functools import partial
from typing import NamedTuple

from .env import HEIGHT, PIECES, Action, Board, Obs, Placement, placements

DEAD = -1000.0  # value of a board on which the next piece does not fit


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
    beam: int = 0  # two-piece lines to extend by the expectation over an unseen third piece


class Surface(NamedTuple):
    heights: list[int]
    holes: int  # empty cells with a filled cell above
    bumpiness: int  # sum of height differences between neighbours
    row_transitions: int  # filled/empty changes along rows; walls count as filled
    column_transitions: int  # filled/empty changes along columns; the floor counts as filled
    wells: int  # 1 + 2 + ... + depth for every column lower than both neighbours


def surface(board: Board) -> Surface:
    """Detect every surface feature in one pass; this is the hot loop."""

    heights = [c.bit_length() for c in board]
    top = max(heights)
    wall = (1 << top) - 1
    holes = bumpiness = rows = columns = wells = 0
    previous, left = wall, HEIGHT
    for c, h, right in zip(board, heights, (*heights[1:], HEIGHT)):
        holes += h - c.bit_count()
        rows += (previous ^ c).bit_count()
        columns += (c ^ (c << 1 | 1)).bit_count()
        bumpiness += abs(h - right)
        if h < left and h < right:
            depth = (left if left < right else right) - h
            wells += depth * (depth + 1) // 2
        previous, left = c, h
    bumpiness -= abs(heights[-1] - HEIGHT)
    rows += (previous ^ wall).bit_count()
    return Surface(heights, holes, bumpiness, rows, columns, wells)


class HeuristicPolicy:
    def __init__(self, config: Config) -> None:
        self.cfg = config

    def reset(self, seed: int) -> None:
        pass

    def value(self, p: Placement) -> float:
        s = surface(p.board)
        c = self.cfg
        return (
            c.lines * p.lines
            - c.height * sum(s.heights) / 10
            - c.holes * s.holes
            - c.bumpiness * s.bumpiness
            - c.row_transitions * s.row_transitions
            - c.column_transitions * s.column_transitions
            - c.wells * s.wells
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
        s = surface(board[:-1])
        well = board[-1].bit_count() if c.well_by_cells else board[-1].bit_length()
        return (
            -c.well_fill * well
            - c.holes * s.holes
            - c.row_transitions * s.row_transitions
            - c.column_transitions * s.column_transitions
            - c.wells * s.wells
        )

    def line_value(self, p: Placement, following: str, danger: bool) -> float:
        """Value of a move, after the best reply with the next piece if it is searched."""

        if self.cfg.lookahead:
            rest = self.best_reply(p.board, following, danger)
        else:
            rest = self.board_value(p.board)
        return self.move_value(p, danger) + rest

    def best_reply(self, board: Board, piece: str, danger: bool) -> float:
        replies = placements(board, piece)
        return max((self.move_value(q, danger) + self.board_value(q.board) for q in replies), default=DEAD)

    def beam_act(self, obs: Obs, danger: bool) -> Action:
        """Rank two-piece lines, then re-rank the best by the expected third reply."""

        lines = {}  # board after two pieces -> (static value, value of both moves, first action)
        for p in placements(obs.board, obs.current):
            first = self.move_value(p, danger)
            for q in placements(p.board, obs.next):
                moves = first + self.move_value(q, danger)
                line = (moves + self.board_value(q.board), moves, p.action)
                if q.board not in lines or line > lines[q.board]:
                    lines[q.board] = line
        if not lines:
            return placements(obs.board, obs.current)[0].action
        top = heapq.nlargest(self.cfg.beam, lines.items(), key=lambda item: item[1][0])

        def expected(item: tuple[Board, tuple[float, float, Action]]) -> float:
            board, (_, moves, _) = item
            return moves + sum(self.best_reply(board, piece, danger) for piece in PIECES) / len(PIECES)

        return max(top, key=expected)[1][2]

    def act(self, obs: Obs) -> Action:
        danger = max(obs.board).bit_length() >= self.cfg.danger_height
        if self.cfg.beam:
            return self.beam_act(obs, danger)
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
VERSIONS["v6"] = replace(
    VERSIONS["v5"],
    burn=6.3, small_clear=15.7, well_fill=12.6, holes=6.1,
    row_transitions=2.4, column_transitions=24.5, wells=2.8, landing=4.6,
)  # fmt: skip
VERSIONS["v7"] = replace(VERSIONS["v6"], beam=8)
BEST = "v7"


def make_policy(name: str, config: Config | None = None) -> HeuristicPolicy | RandomPolicy:
    if name == "random":
        return RandomPolicy()
    return HeuristicPolicy(config or VERSIONS[BEST if name == "best" else name])
