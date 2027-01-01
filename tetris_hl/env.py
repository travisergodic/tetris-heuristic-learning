"""Deterministic Tetris environment with a Gym-style reset/step interface.

The board is a tuple of ten integers, one per column; bit ``r`` is set when row
``r`` (0 = floor) is filled. One step places one piece: an action is
``(rotation, left_column)`` and the piece is dropped straight down, so tucks and
spins are not modelled. Pieces are i.i.d. uniform and one next piece is visible.

An episode lasts at most ``MAX_PIECES`` pieces, which gives the score a hard
ceiling: 500 pieces * 4 cells / 10 columns = 200 lines = 50 tetrises = 60,000.
"""

from __future__ import annotations

import random
from typing import NamedTuple

WIDTH = 10
HEIGHT = 20
FULL_COLUMN = (1 << HEIGHT) - 1
MAX_PIECES = 500
LINE_SCORES = (0, 40, 100, 300, 1200)
PIECES = "IOTSZJL"

Board = tuple[int, ...]
Action = tuple[int, int]
EMPTY_BOARD: Board = (0,) * WIDTH

# Rows are listed top to bottom; each string is one distinct rotation.
_SHAPES = {
    "I": ("####", "#/#/#/#"),
    "O": ("##/##",),
    "T": ("###/.#.", ".#/##/.#", ".#./###", "#./##/#."),
    "S": (".##/##.", "#./##/.#"),
    "Z": ("##./.##", ".#/##/#."),
    "J": ("#../###", "##/#./#.", "###/..#", ".#/.#/##"),
    "L": ("..#/###", "#./#./##", "###/#..", "##/.#/.#"),
}


def _columns(shape: str) -> tuple[tuple[int, int], ...]:
    """Return ``(bottom_offset, cell_mask)`` for each column of a shape."""

    rows = shape.split("/")[::-1]
    masks = [sum(1 << r for r, row in enumerate(rows) if row[c] == "#") for c in range(len(rows[0]))]
    return tuple(((mask & -mask).bit_length() - 1, mask) for mask in masks)


ROTATIONS = {name: tuple(_columns(s) for s in shapes) for name, shapes in _SHAPES.items()}


class Obs(NamedTuple):
    board: Board
    current: str
    next: str
    pieces_left: int  # including the current piece


class Placement(NamedTuple):
    action: Action
    board: Board  # after line clears
    lines: int
    landing_row: int  # row of the piece's lowest cell
    cells_cleared: int  # cells of this piece that were in cleared rows


def place(board: Board, piece: str, action: Action, full_column: int = FULL_COLUMN) -> Placement | None:
    """Drop a piece; return ``None`` if it does not fit on the board."""

    rotation, left = action
    columns = ROTATIONS[piece][rotation]
    row = max(board[left + i].bit_length() - bottom for i, (bottom, _) in enumerate(columns))
    after = list(board)
    for i, (_, mask) in enumerate(columns):
        after[left + i] |= mask << row
        if after[left + i] > full_column:
            return None
    full = after[0]
    for column in after:
        full &= column
    lines = full.bit_count()
    cells = 0
    if lines:
        cells = sum(((mask << row) & full).bit_count() for _, mask in columns)
        remaining = full
        while remaining:  # remove the highest full row first
            top = remaining.bit_length() - 1
            below = (1 << top) - 1
            after = [(c & below) | ((c >> 1) & ~below) for c in after]
            remaining &= below
    return Placement(action, tuple(after), lines, row, cells)


ACTIONS = {
    piece: tuple((r, left) for r, cols in enumerate(rots) for left in range(WIDTH - len(cols) + 1))
    for piece, rots in ROTATIONS.items()
}


def placements(board: Board, piece: str, full_column: int = FULL_COLUMN) -> list[Placement]:
    """Return every legal placement of a piece."""

    return [p for a in ACTIONS[piece] if (p := place(board, piece, a, full_column)) is not None]


class TetrisEnv:
    """Seeded Tetris. The episode ends on top-out or after ``max_pieces``."""

    def __init__(self, max_pieces: int = MAX_PIECES) -> None:
        self.max_pieces = max_pieces

    def reset(self, seed: int) -> Obs:
        self._rng = random.Random(seed)
        self._done = False
        self._obs = Obs(EMPTY_BOARD, self._draw(), self._draw(), self.max_pieces)
        return self._obs

    def _draw(self) -> str:
        return PIECES[int(self._rng.random() * len(PIECES))]

    def step(self, action: Action) -> tuple[Obs, int, bool, bool, dict[str, int]]:
        """Return ``(obs, reward, terminated, truncated, info)``."""

        if self._done:
            raise RuntimeError("episode is over; call reset()")
        board, current, upcoming, left = self._obs
        placed = place(board, current, action) if action in ACTIONS[current] else None
        if placed is None:
            raise ValueError(f"illegal action {action} for piece {current}")
        self._obs = Obs(placed.board, upcoming, self._draw(), left - 1)
        truncated = left == 1
        terminated = not truncated and not placements(placed.board, upcoming)
        self._done = truncated or terminated
        return self._obs, LINE_SCORES[placed.lines], terminated, truncated, {"lines": placed.lines}
