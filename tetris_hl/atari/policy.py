"""Plan Atari Tetris as points per frame.

Two measured facts shape the policy. Pieces arrive in a fixed 16-piece cycle, so
the future is known and can be searched. Turning, shifting and dropping one row
each cost one joystick sample (about 3.2 frames), and the episode is limited by
frames, so a high stack is worth points: pieces reach it sooner. The policy
therefore keeps nine columns stacked between ``floor`` and ``ceiling`` and clears
only with tetrises, until the clock runs out and the stack is cashed in.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from math import ceil
from typing import Iterator, NamedTuple

from ..env import ACTIONS, ROTATIONS, Action, Board, Placement, place, placements
from ..policy import surface
from .env import FULL_COLUMN, HEIGHT, MAX_FRAMES, Spawn

CYCLE = "OOSSZZTTTTJJLLII"
# Rotation, left column and lowest row of each piece of the cycle when it can first be steered.
SPAWNS = ((0, 3, 19), (0, 3, 19), (0, 3, 19), (1, 4, 18), (0, 3, 19), (1, 4, 18), (2, 3, 19), (3, 4, 18),
          (0, 3, 18), (1, 3, 18), (2, 3, 18), (3, 3, 18), (2, 3, 18), (3, 3, 18), (0, 3, 19), (1, 4, 17))  # fmt: skip
# (column, row) shift caused by turning from rotation r to r + 1.
TURNS = {
    "O": ((0, 0),),
    "I": ((1, -2), (-1, 2)),
    "S": ((1, -1), (-1, 1)),
    "Z": ((1, -1), (-1, 1)),
    "T": ((0, 0), (0, 1), (1, -1), (-1, 0)),
    "J": ((1, -1), (-1, 0), (0, 0), (0, 1)),
    "L": ((1, -1), (-1, 0), (0, 0), (0, 1)),
}
SAMPLES_PER_ROW = 4  # gravity: one row every 16 frames, one joystick sample every 4


class Route(NamedTuple):
    """How the controller reaches an action: turn first, then shift."""

    samples: int
    limits: tuple[tuple[int, int], ...]  # (column, greatest height that lets the piece pass)


def route(phase: int, action: Action) -> Route:
    piece = CYCLE[phase]
    rotation, left, row = SPAWNS[phase]
    limits: dict[int, int] = {}
    samples = 0

    def visit() -> None:
        # Worst gravity phase: one row may be gone at the start, and the next is due at once.
        bottom = row - (1 + ceil(samples / SAMPLES_PER_ROW) if samples else 0)
        for i, (offset, _) in enumerate(ROTATIONS[piece][rotation]):
            limits[left + i] = min(limits.get(left + i, HEIGHT), bottom + offset)

    visit()
    while rotation != action[0]:
        columns, rows = TURNS[piece][rotation]
        rotation, left, row = (rotation + 1) % len(TURNS[piece]), left + columns, row + rows
        samples += 1
        visit()
    while left != action[1]:
        left += 1 if action[1] > left else -1
        samples += 1
        visit()
    return Route(samples, tuple(limits.items()))


@dataclass(frozen=True)
class Config:
    tetris: float = 100.0
    small_clear: float = 30.0  # cost per line of a 1-3 line clear at the floor or below ...
    sample: float = 0.9  # cost of one joystick sample of time
    floor: float = 9.0  # mean stack height below which clearing is not worth it
    floor_weight: float = 30.0  # cost per row below the floor
    ceiling: float = 16.0  # ... falling to zero here, and a reward above; also the highest free column
    ceiling_weight: float = 30.0
    well: int = 9  # column kept open for the I pieces
    well_fill: float = 12.0
    holes: float = 6.0
    row_transitions: float = 2.4
    column_transitions: float = 24.0
    wells: float = 2.8
    depth: int = 12  # far enough to see the next pair of I pieces
    beam: int = 30
    cash_in: int = 1500  # frames before the end at which the floor is dropped


class CyclePlanner:
    """Beam search through the known piece cycle; replans after every piece."""

    def __init__(self, config: Config | None = None, max_frames: int = MAX_FRAMES) -> None:
        self.cfg = config or Config()
        self.max_frames = max_frames
        self._values: dict[tuple[Board, float], float] = {}
        self._phase, self.skipped = -1, 0
        self._routes = [{a: route(i, a) for a in ACTIONS[piece]} for i, piece in enumerate(CYCLE)]

    def board_value(self, board: Board, floor: float) -> float:
        key = board, floor
        if key not in self._values:
            c = self.cfg
            stack = board[: c.well] + board[c.well + 1 :]
            s = surface(stack)
            heights = [x.bit_length() for x in stack]
            self._values[key] = (
                -c.well_fill * board[c.well].bit_count()
                - c.holes * s.holes
                - c.row_transitions * s.row_transitions
                - c.column_transitions * s.column_transitions
                - c.wells * s.wells
                - c.floor_weight * max(0.0, floor - sum(heights) / len(heights))
                - c.ceiling_weight * sum(max(0.0, h - c.ceiling) for h in heights)
            )
        return self._values[key]

    def move_value(self, p: Placement, phase: int, small: float) -> float:
        c = self.cfg
        points = c.tetris if p.lines == 4 else small * p.lines
        return points - c.sample * (self._routes[phase][p.action].samples + HEIGHT - p.landing_row)

    def reachable(self, board: Board, phase: int) -> Iterator[Placement]:
        """Placements whose route is clear; none when the spawn itself is blocked."""

        heights = [c.bit_length() for c in board]
        for action, (_, limits) in self._routes[phase].items():
            if all(heights[c] <= limit for c, limit in limits):
                if p := place(board, CYCLE[phase], action, FULL_COLUMN):
                    yield p

    def small_clear_value(self, board: Board) -> float:
        c = self.cfg
        height = max(c.floor, max(board).bit_length())
        return c.small_clear * ((height - c.floor) / (c.ceiling - c.floor) - 1)

    def _sync(self, spawn: Spawn) -> int:
        """Advance to the next phase of the cycle with the piece on screen.

        Position is not compared: a late input can move a piece as it appears.
        """

        for step in range(1, len(CYCLE) + 1):
            phase = (self._phase + step) % len(CYCLE)
            if CYCLE[phase] == spawn.piece:
                self._phase = phase
                self.skipped += step - 1
                return phase
        raise ValueError(f"{spawn} is not in the piece cycle")

    def act(self, spawn: Spawn) -> Action:
        c, start, small = self.cfg, self._sync(spawn), self.small_clear_value(spawn.board)
        floor = c.floor if self.max_frames - spawn.frame > c.cash_in else 0.0
        beam: list[tuple[float, float, Board, Action | None]] = [(0.0, 0.0, spawn.board, None)]
        for ahead in range(c.depth):
            phase = (start + ahead) % len(CYCLE)
            best: dict[Board, tuple[float, float, Board, Action]] = {}
            for _, total, board, first in beam:
                for p in self.reachable(board, phase):
                    moves = total + self.move_value(p, phase, small)
                    value = moves + self.board_value(p.board, floor)
                    if p.board not in best or value > best[p.board][0]:
                        best[p.board] = value, moves, p.board, first or p.action
            if not best:
                break
            beam = heapq.nlargest(c.beam, best.values(), key=lambda line: line[0])
        return beam[0][3] or placements(spawn.board, spawn.piece, FULL_COLUMN)[0].action
