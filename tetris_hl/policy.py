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
    graded: bool = False  # small-clear cost falls linearly with height: 0 at danger_height
    convex_landing: bool = False  # landing cost grows with row^2, equal to linear at danger_height
    ready: float = 0.0  # value of each row that only waits for the open well
    ready_cap: float = 20  # rows beyond this many add nothing
    stack_bumpiness: float = 0.0  # bumpiness of the nine-column stack in tetris mode
    panic: float = 0.0  # extra value per cleared line for each row above danger_height
    fading_ready: bool = False  # ready rows lose value linearly with height, 0 at danger_height
    unseen: int = 1  # how many unseen pieces the beam averages over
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


def ready_rows(board: Board) -> int:
    """Count rows above the well floor that are full except for the well."""

    full = -1
    for c in board[:-1]:
        full &= c
    return (full >> board[-1].bit_length()).bit_count()


class HeuristicPolicy:
    def __init__(self, config: Config) -> None:
        self.cfg = config
        self._cache: dict[Board, float] = {}
        self._ready = config.ready

    def reset(self, seed: int) -> None:
        self._cache.clear()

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

    def small_clear_value(self, board: Board) -> float:
        """Value per line of a 1-3 line clear, given the board before the move."""

        c = self.cfg
        height = max(board).bit_length()
        if c.graded:
            over = max(height - c.danger_height, 0)
            return c.small_clear * (height / c.danger_height - 1) + c.panic * over
        return c.burn if height >= c.danger_height and c.burn is not None else -c.small_clear

    def move_value(self, p: Placement, small: float) -> float:
        """Value of the move itself; adds up along a line of play."""

        c = self.cfg
        row = p.landing_row
        if c.convex_landing:
            row = row * row / c.danger_height
        return (c.tetris if p.lines == 4 else small * p.lines) - c.landing * row

    def board_value(self, board: Board) -> float:
        """Value of a resting board."""

        c = self.cfg
        s = surface(board[:-1])
        well = board[-1].bit_count() if c.well_by_cells else board[-1].bit_length()
        ready = min(ready_rows(board), c.ready_cap) if c.ready else 0
        return (
            -c.well_fill * well
            + self._ready * ready
            - c.holes * s.holes
            - c.stack_bumpiness * s.bumpiness
            - c.row_transitions * s.row_transitions
            - c.column_transitions * s.column_transitions
            - c.wells * s.wells
        )

    def line_value(self, p: Placement, following: str, small: float) -> float:
        """Value of a move, after the best reply with the next piece if it is searched."""

        if self.cfg.lookahead:
            rest, _ = self.best_reply(p.board, following, small)
        else:
            rest = self.board_value(p.board)
        return self.move_value(p, small) + rest

    def best_reply(self, board: Board, piece: str, small: float) -> tuple[float, Placement | None]:
        """Best value over every placement of ``piece``; the hot loop of the search."""

        cached = self._cache
        best, reply = DEAD, None
        for p in placements(board, piece):
            resting = cached.get(p.board)
            if resting is None:
                resting = cached[p.board] = self.board_value(p.board)
            total = self.move_value(p, small) + resting
            if reply is None or total > best:
                best, reply = total, p
        return best, reply

    def beam_act(self, obs: Obs, small: float) -> Action:
        """Rank two-piece lines, then re-rank the best by the expected third reply."""

        lines = {}  # board after two pieces -> (static value, value of both moves, first action)
        for p in placements(obs.board, obs.current):
            first = self.move_value(p, small)
            for q in placements(p.board, obs.next):
                moves = first + self.move_value(q, small)
                line = (moves + self.board_value(q.board), moves, p.action)
                if q.board not in lines or line > lines[q.board]:
                    lines[q.board] = line
        if not lines:
            return placements(obs.board, obs.current)[0].action
        top = heapq.nlargest(self.cfg.beam, lines.items(), key=lambda item: item[1][0])

        def line(item: tuple[Board, tuple[float, float, Action]]) -> float:
            return item[1][1] + self.expected(item[0], small, self.cfg.unseen)

        return max(top, key=line)[1][2]

    def expected(self, board: Board, small: float, unseen: int) -> float:
        """Mean value over uniformly drawn unseen pieces, each answered greedily."""

        total = 0.0
        for piece in PIECES:
            value, reply = self.best_reply(board, piece, small)
            if unseen > 1 and reply is not None:
                value = self.move_value(reply, small) + self.expected(reply.board, small, unseen - 1)
            total += value
        return total / len(PIECES)

    def act(self, obs: Obs) -> Action:
        small = self.small_clear_value(obs.board)
        ready = self.cfg.ready
        if self.cfg.fading_ready:
            ready *= max(0.0, 1 - max(obs.board).bit_length() / self.cfg.danger_height)
        if ready != self._ready:
            self._ready = ready
            self._cache.clear()
        if self.cfg.beam:
            return self.beam_act(obs, small)
        if max(obs.board).bit_length() >= self.cfg.danger_height and self.cfg.burn is None:
            value = self.value
        else:
            value = partial(self.line_value, following=obs.next, small=small)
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
VERSIONS["v8"] = replace(VERSIONS["v7"], graded=True, small_clear=30)
VERSIONS["v9"] = replace(VERSIONS["v8"], convex_landing=True, beam=4)
VERSIONS["v10"] = replace(VERSIONS["v8"], ready=6, beam=4)
VERSIONS["v11"] = replace(VERSIONS["v10"], ready_cap=4)
VERSIONS["v12"] = replace(VERSIONS["v10"], stack_bumpiness=2)
VERSIONS["v13"] = replace(VERSIONS["v10"], fading_ready=True, panic=8, ready=8)
VERSIONS["v14"] = replace(VERSIONS["v13"], landing=3.5, stack_bumpiness=1)
VERSIONS["v15"] = replace(VERSIONS["v8"], beam=4, unseen=2)
BEST = "v8"


def make_policy(name: str, config: Config | None = None) -> HeuristicPolicy | RandomPolicy:
    if name == "random":
        return RandomPolicy()
    return HeuristicPolicy(config or VERSIONS[BEST if name == "best" else name])
