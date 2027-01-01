"""The current best handwritten policy.

Idea: stack nine columns cleanly, keep column 9 open as a well, and spend it on
four-line clears. Smaller clears cost points, but that patience runs out as the
stack rises, and above ``danger_height`` burning lines is rewarded.

Search: enumerate both known pieces, keep the ``beam`` best resulting boards, and
re-rank them by the expected best reply to a uniformly drawn unseen piece.
"""

from __future__ import annotations

import heapq
import random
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
    rollouts: int = 0  # simulated futures per line and per first unseen piece; 0 = off
    trust: float = 1.0  # weight of the rollout mean against the exact expected reply
    horizon: int = 14  # longest simulated future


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
        self._replies: dict[tuple[Board, str], Placement | None] = {}

    def reset(self, seed: int) -> None:
        self._board_values.clear()
        self._replies.clear()
        # Never use ``seed`` here: the environment draws its pieces from it.
        self._rng = random.Random("rollout")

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

        return self.clear_value(p.lines, small) - self.cfg.landing * p.landing_row

    def clear_value(self, lines: int, small: float) -> float:
        return self.cfg.tetris if lines == 4 else small * lines

    def expected_reply(self, board: Board, small: float) -> float:
        """Mean best value over a uniformly drawn unseen piece."""

        best = []
        for piece in PIECES:
            replies = placements(board, piece)
            best.append(
                max((self.move_value(p, small) + self.board_value(p.board) for p in replies), default=DEAD)
            )
        return fsum(best) / len(PIECES)  # plain summation rounds differently and flips ties

    def small_value(self, board: Board) -> float:
        return self.cfg.small_clear * (max(board).bit_length() / self.cfg.danger_height - 1)

    def greedy_reply(self, board: Board, piece: str) -> Placement | None:
        """The best one-piece reply; memoised for the episode."""

        key = board, piece
        if key not in self._replies:
            small = self.small_value(board)
            self._replies[key] = max(
                placements(board, piece),
                key=lambda p: self.move_value(p, small) + self.board_value(p.board),
                default=None,
            )
        return self._replies[key]

    def draw_future(self, first: str) -> str:
        """Random pieces after ``first``, up to and including the next I."""

        future = first
        while len(future) < self.cfg.horizon and not future.endswith("I"):
            future += self._rng.choice(PIECES)
        return future

    def rollout(self, board: Board, future: str) -> float:
        """Clear values along a simulated future, plus the value of where it ends.

        Landing cost stands in for height in a one-step choice. Summed over a whole
        future it would outweigh a tetris, so only the last piece pays it.
        """

        total = row = 0.0
        for piece in future:
            reply = self.greedy_reply(board, piece)
            if reply is None:
                return total + DEAD
            total += self.clear_value(reply.lines, self.small_value(board))
            board, row = reply.board, reply.landing_row
        return total - self.cfg.landing * row + self.board_value(board)

    def act(self, obs: Obs) -> Action:
        small = self.small_value(obs.board)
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
        if self.cfg.rollouts:
            # Every line sees the same futures, stratified over the first unseen piece.
            futures = [self.draw_future(piece) for piece in PIECES for _ in range(self.cfg.rollouts)]
            trust = self.cfg.trust

            def value(item: tuple[Board, tuple[float, float, Action]]) -> float:
                simulated = fsum(self.rollout(item[0], f) for f in futures) / len(futures)
                return item[1][1] + trust * simulated + (1 - trust) * self.expected_reply(item[0], small)

            return max(top, key=value)[1][2]
        best = max(top, key=lambda item: item[1][1] + self.expected_reply(item[0], small))
        return best[1][2]
