"""The current best handwritten policy.

Idea: stack nine columns cleanly, keep column 9 open as a well, and spend it on
four-line clears. Smaller clears cost points, but that patience runs out as the
stack rises, and above ``danger_height`` burning lines is rewarded.

Search: enumerate both known pieces, keep the ``beam`` best resulting boards, and
re-rank them by the expected best reply to a uniformly drawn unseen piece.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from math import fsum
from typing import NamedTuple

from .env import HEIGHT, PIECES, Action, Board, Obs, Placement, placements

DEAD = -1000.0  # value of a board on which the next piece does not fit


@dataclass(frozen=True)
class Config:
    """Costs are per unit of the feature; rewards are ``tetris`` and burning."""

    tetris: float = 100.0
    small_clear: float = 30.0  # cost per line of a 1-3 line clear on an empty board
    danger_height: float = 12.0  # stack height at which that cost reaches zero and flips sign
    landing: float = 4.6  # row on which a piece comes to rest
    well_fill: float = 12.6  # filled cells in the well column
    holes: float = 6.1
    row_transitions: float = 2.4
    column_transitions: float = 24.5
    wells: float = 2.8
    beam: int = 4


class Surface(NamedTuple):
    holes: int  # empty cells with a filled cell above
    row_transitions: int  # filled/empty changes along rows; walls count as filled
    column_transitions: int  # filled/empty changes along columns; the floor counts as filled
    wells: int  # 1 + 2 + ... + depth for every column lower than both neighbours


def surface(board: Board) -> Surface:
    """Detect every surface feature in one pass; this is the hot loop."""

    heights = [c.bit_length() for c in board]
    wall = (1 << max(heights)) - 1
    holes = rows = columns = wells = 0
    previous, left = wall, HEIGHT
    for c, h, right in zip(board, heights, (*heights[1:], HEIGHT)):
        holes += h - c.bit_count()
        rows += (previous ^ c).bit_count()
        columns += (c ^ (c << 1 | 1)).bit_count()
        if h < left and h < right:
            depth = (left if left < right else right) - h
            wells += depth * (depth + 1) // 2
        previous, left = c, h
    rows += (previous ^ wall).bit_count()
    return Surface(holes, rows, columns, wells)


class HeuristicPolicy:
    def __init__(self, config: Config | None = None) -> None:
        self.cfg = config or Config()
        self._board_values: dict[Board, float] = {}

    def reset(self, seed: int) -> None:
        self._board_values.clear()

    def board_value(self, board: Board) -> float:
        """Value of a resting board; the well column is judged separately."""

        if board not in self._board_values:
            c, s = self.cfg, surface(board[:-1])
            self._board_values[board] = (
                -c.well_fill * board[-1].bit_count()
                - c.holes * s.holes
                - c.row_transitions * s.row_transitions
                - c.column_transitions * s.column_transitions
                - c.wells * s.wells
            )
        return self._board_values[board]

    def move_value(self, p: Placement, small: float) -> float:
        """Value of the move itself; ``small`` is the current value per small-clear line."""

        return (self.cfg.tetris if p.lines == 4 else small * p.lines) - self.cfg.landing * p.landing_row

    def expected_reply(self, board: Board, small: float) -> float:
        """Mean best value over a uniformly drawn unseen piece."""

        best = []
        for piece in PIECES:
            replies = placements(board, piece)
            best.append(
                max((self.move_value(p, small) + self.board_value(p.board) for p in replies), default=DEAD)
            )
        return fsum(best) / len(PIECES)  # plain summation rounds differently and flips ties

    def act(self, obs: Obs) -> Action:
        small = self.cfg.small_clear * (max(obs.board).bit_length() / self.cfg.danger_height - 1)
        lines = {}  # board after both known pieces -> (static value, value of both moves, first action)
        for p in placements(obs.board, obs.current):
            first = self.move_value(p, small)
            for q in placements(p.board, obs.next):
                moves = first + self.move_value(q, small)
                line = (moves + self.board_value(q.board), moves, p.action)
                if q.board not in lines or line > lines[q.board]:
                    lines[q.board] = line
        if not lines:  # the next piece cannot be placed whatever we do
            return placements(obs.board, obs.current)[0].action
        top = heapq.nlargest(self.cfg.beam, lines.items(), key=lambda item: item[1][0])
        best = max(top, key=lambda item: item[1][1] + self.expected_reply(item[0], small))
        return best[1][2]
