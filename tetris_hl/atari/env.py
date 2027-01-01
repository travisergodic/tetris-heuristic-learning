"""Pixels in, joystick out: EnvPool's Tetris-v5 as a one-placement-per-step game.

The emulator is a black box: only the screen and the reward are read, never RAM.
Facts below were measured by probing (see docs/atari_notes.md).
"""

from __future__ import annotations

from typing import Any, Callable, NamedTuple

import envpool
import numpy as np

from ..env import ACTIONS, ROTATIONS, WIDTH, Action, Board, place

HEIGHT = 22
FULL_COLUMN = (1 << HEIGHT) - 1
NOOP, ROTATE, RIGHT, LEFT, DOWN = range(5)
POLL_FRAMES, POLL_PHASE = 4, 0  # the game samples the joystick every fourth frame
SETTLE_FRAMES = 120  # longest wait for a line-clear animation before resyncing
MAX_FRAMES = 108_000  # 30 minutes at 60 Hz, the usual Atari limit

# Cell centres: cells are 4x8 pixels and the playfield starts at (x=24, y=28).
_ROWS = slice(31, 31 + 8 * HEIGHT, 8)
_COLS = slice(25, 25 + 4 * WIDTH, 4)
_WELL_GRAY = 111

Cells = frozenset[tuple[int, int]]  # (row from the floor, column)
SHAPES = {cols: (name, r) for name, rots in ROTATIONS.items() for r, cols in enumerate(rots)}


def make(seed: int, max_frames: int = MAX_FRAMES, sticky: float = 0.0) -> Any:
    """The fixed Atari setup of the Learning Beyond Gradients prompt."""

    return envpool.make_gym(
        "Tetris-v5", num_envs=1, batch_size=1, seed=seed, max_episode_steps=max_frames,
        img_height=210, img_width=160, stack_num=1, gray_scale=False, frame_skip=1,
        noop_max=1, use_fire_reset=True, episodic_life=False, reward_clip=False,
        repeat_action_probability=sticky, full_action_space=False,
    )  # fmt: skip


def read_cells(obs: np.ndarray) -> Cells:
    """Every filled cell on screen, falling piece included."""

    centres = obs[0][:, _ROWS, _COLS]
    filled = ~((centres == _WELL_GRAY).all(0) | (centres == 0).all(0))
    rows, cols = np.nonzero(filled)
    return frozenset(zip((HEIGHT - 1 - rows).tolist(), cols.tolist()))


def identify(cells: Cells) -> tuple[str, int, int] | None:
    """Return ``(piece, rotation, left_column)`` of four cells, if they form a piece."""

    bottom, left = min(r for r, _ in cells), min(c for _, c in cells)
    masks = [0] * (max(c for _, c in cells) - left + 1)
    for r, c in cells:
        masks[c - left] |= 1 << (r - bottom)
    key = tuple(((m & -m).bit_length() - 1, m) for m in masks)
    return (*SHAPES[key], left) if key in SHAPES else None


def to_board(cells: Cells) -> Board:
    board = [0] * WIDTH
    for r, c in cells:
        board[c] |= 1 << r
    return tuple(board)


def from_board(board: Board) -> Cells:
    return frozenset((r, c) for c, column in enumerate(board) for r in range(HEIGHT) if column >> r & 1)


class Spawn(NamedTuple):
    board: Board  # settled cells only
    piece: str
    rotation: int
    left: int
    frame: int


class AtariTetris:
    """Tracks the settled stack and drives the falling piece to a placement."""

    def __init__(self, seed: int = 0, max_frames: int = MAX_FRAMES, sticky: float = 0.0,
                 on_frame: Callable[[np.ndarray], None] | None = None) -> None:
        self._env, self._on_frame = make(seed, max_frames, sticky), on_frame
        self._env.reset()  # the first observation is stale
        self.frame, self.score, self.done = 0, 0.0, False
        self.rewards: list[tuple[int, float]] = []
        self.deviated = 0  # pieces that landed elsewhere than planned
        self.missed = 0  # pieces whose landing matched no placement
        self._cells: Cells = frozenset()
        self._settled: Cells = frozenset()

    def _step(self, action: int) -> Cells:
        obs, reward, terminated, truncated, _ = self._env.step(np.array([action]))
        self.frame += 1
        if reward[0]:
            self.score += float(reward[0])
            self.rewards.append((self.frame, float(reward[0])))
        self.done = bool(terminated[0] or truncated[0])
        self._cells = read_cells(obs)
        if self._on_frame:
            self._on_frame(obs)
        return self._cells

    def _falling(self) -> tuple[str, int, int] | None:
        cells = self._cells - self._settled
        return identify(cells) if len(cells) == 4 and self._settled <= self._cells else None

    def start(self) -> Spawn | None:
        while not self.done and self._falling() is None:
            self._step(NOOP)
        return self._spawn()

    def _spawn(self) -> Spawn | None:
        falling = None if self.done else self._falling()
        return falling and Spawn(to_board(self._settled), *falling, self.frame)

    def _poll(self, action: int) -> None:
        """Hold an action for one joystick sample; its effect shows on the last frame."""

        self._step(action)
        while not self.done and self.frame % POLL_FRAMES != POLL_PHASE:
            self._step(action)

    def play(self, action: Action) -> Spawn | None:
        """Steer the piece to ``(rotation, left_column)``, drop it, wait for the next one."""

        board = to_board(self._settled)
        last = self._falling()
        piece = last[0]
        while not self.done and (falling := self._falling()) and falling[0] == piece:
            last = falling
            if falling[1] != action[0]:
                self._poll(ROTATE)
            elif falling[2] != action[1]:
                self._poll(RIGHT if falling[2] < action[1] else LEFT)
            else:
                self._poll(DOWN)
        return self._settle(board, piece, last[1:], action)

    def _settle(self, board: Board, piece: str, last: Action, wanted: Action) -> Spawn | None:
        """Find out from the screen where the piece landed and wait for the next one.

        The last position seen is the likely one, but an input can still act on the
        final sample, so every placement is a candidate.
        """

        stacks = {}
        for action in (last, *ACTIONS[piece]):
            if placed := place(board, piece, action, FULL_COLUMN):
                stacks.setdefault(from_board(placed.board), action)
        for _ in range(SETTLE_FRAMES):
            if self.done:
                return None
            for settled, action in stacks.items():
                self._settled = settled
                if self._falling():
                    self.deviated += action != wanted
                    return self._spawn()
            self._step(NOOP)
        self.missed += 1
        return self._resync()

    def _resync(self) -> Spawn | None:
        """Take the topmost connected group of four cells as the falling piece."""

        while not self.done:
            self._step(NOOP)
            todo, group = [max(self._cells)] if self._cells else [], set()
            while todo:
                r, c = todo.pop()
                group.add((r, c))
                near = {(r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)}
                todo += (near & self._cells) - group
            if len(group) == 4 and identify(frozenset(group)):
                self._settled = self._cells - group
                return self._spawn()
        return None
