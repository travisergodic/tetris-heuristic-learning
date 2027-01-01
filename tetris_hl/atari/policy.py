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

from ..env import ACTIONS, Action, Board, Placement, placements
from ..policy import surface
from .env import FULL_COLUMN, HEIGHT, MAX_FRAMES, Spawn

CYCLE = "OOSSZZTTTTJJLLII"
SPAWNS = ((0, 3), (0, 3), (0, 3), (1, 4), (0, 3), (1, 4), (2, 3), (3, 4),
          (0, 3), (1, 3), (2, 3), (3, 3), (2, 3), (3, 3), (0, 3), (1, 4))  # fmt: skip
# Column shift caused by turning from rotation r to r + 1.
TURN_SHIFT = {"O": (0,), "S": (1, -1), "Z": (1, -1), "I": (1, -1),
              "T": (0, 0, 1, -1), "J": (1, -1, 0, 0), "L": (1, -1, 0, 0)}  # fmt: skip


def steering(phase: int, action: Action) -> int:
    """Joystick samples needed to reach an action from the spawn position."""

    shifts = TURN_SHIFT[CYCLE[phase]]
    rotation, left = SPAWNS[phase]
    turns = 0
    while rotation != action[0]:
        left += shifts[rotation]
        rotation = (rotation + 1) % len(shifts)
        turns += 1
    return turns + abs(left - action[1])


@dataclass(frozen=True)
class Config:
    tetris: float = 100.0
    small_clear: float = 30.0  # cost per line of a 1-3 line clear at the floor or below ...
    sample: float = 0.9  # cost of one joystick sample of time
    floor: float = 7.0  # mean stack height below which clearing is not worth it
    floor_weight: float = 30.0  # cost per row below the floor
    ceiling: float = 13.0  # ... falling to zero here, and a reward above; also the highest free column
    ceiling_weight: float = 30.0
    well_fill: float = 12.0
    holes: float = 6.0
    row_transitions: float = 2.4
    column_transitions: float = 24.0
    wells: float = 2.8
    depth: int = 6
    beam: int = 12
    cash_in: int = 1500  # frames before the end at which the floor is dropped


class CyclePlanner:
    """Beam search through the known piece cycle; replans after every piece."""

    def __init__(self, config: Config | None = None, max_frames: int = MAX_FRAMES) -> None:
        self.cfg = config or Config()
        self.max_frames = max_frames
        self._values: dict[tuple[Board, float], float] = {}
        self._phase, self.skipped = -1, 0
        self._cost = [{a: steering(i, a) for a in ACTIONS[CYCLE[i]]} for i in range(len(CYCLE))]

    def board_value(self, board: Board, floor: float) -> float:
        key = board, floor
        if key not in self._values:
            c, stack = self.cfg, board[:-1]
            s = surface(stack)
            heights = [x.bit_length() for x in stack]
            self._values[key] = (
                -c.well_fill * board[-1].bit_count()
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
        return points - c.sample * (self._cost[phase][p.action] + HEIGHT - p.landing_row)

    def small_clear_value(self, board: Board) -> float:
        c = self.cfg
        height = max(c.floor, max(board).bit_length())
        return c.small_clear * ((height - c.floor) / (c.ceiling - c.floor) - 1)

    def _sync(self, spawn: Spawn) -> int:
        """Advance to the next phase of the cycle that matches the piece on screen."""

        for step in range(1, len(CYCLE) + 1):
            phase = (self._phase + step) % len(CYCLE)
            if (CYCLE[phase], *SPAWNS[phase]) == (spawn.piece, spawn.rotation, spawn.left):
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
                for p in placements(board, CYCLE[phase], FULL_COLUMN):
                    moves = total + self.move_value(p, phase, small)
                    value = moves + self.board_value(p.board, floor)
                    if p.board not in best or value > best[p.board][0]:
                        best[p.board] = value, moves, p.board, first or p.action
            if not best:
                break
            beam = heapq.nlargest(c.beam, best.values(), key=lambda line: line[0])
        return beam[0][3] or placements(spawn.board, spawn.piece, FULL_COLUMN)[0].action
