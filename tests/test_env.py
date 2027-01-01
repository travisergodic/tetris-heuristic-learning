import pytest

from tetris_hl.env import EMPTY_BOARD, MAX_PIECES, PIECES, ROTATIONS, TetrisEnv, place, placements


def naive_place(board, piece, action):
    """Independent cell-by-cell reference implementation."""

    rotation, left = action
    cells = [
        (left + i, r) for i, (_, mask) in enumerate(ROTATIONS[piece][rotation]) for r in range(4) if mask >> r & 1
    ]
    filled = {(c, r) for c in range(10) for r in range(20) if board[c] >> r & 1}
    y = 24
    while all(r + y - 1 >= 0 and (c, r + y - 1) not in filled for c, r in cells):
        y -= 1
    filled |= {(c, r + y) for c, r in cells}
    if max(r for _, r in filled) >= 20:
        return None
    full = [r for r in range(20) if all((c, r) in filled for c in range(10))]
    out = [0] * 10
    for c, r in filled:
        if r not in full:
            out[c] |= 1 << (r - sum(f < r for f in full))
    return tuple(out), len(full)


def test_each_piece_has_four_cells_and_known_placement_count():
    for rotations in ROTATIONS.values():
        assert all(sum(mask.bit_count() for _, mask in cols) == 4 for cols in rotations)
    counts = {p: len(placements(EMPTY_BOARD, p)) for p in PIECES}
    assert counts == {"I": 17, "O": 9, "T": 34, "S": 17, "Z": 17, "J": 34, "L": 34}


def test_place_matches_naive_reference_on_random_play():
    import random

    rng = random.Random(0)
    clears = topouts = 0
    for _ in range(300):
        # random rows with a few gaps, so that clears are frequent
        height = rng.randrange(19)
        board = tuple(sum((rng.random() < 0.93) << r for r in range(height)) for _ in range(10))
        for piece in PIECES:
            for rotation, cols in enumerate(ROTATIONS[piece]):
                action = (rotation, rng.randrange(11 - len(cols)))
                got, want = place(board, piece, action), naive_place(board, piece, action)
                assert (got and (got.board, got.lines)) == want
                clears += bool(got and got.lines)
                topouts += got is None
    assert clears > 50 and topouts > 50


def test_tetris_clears_four_rows_and_shifts_the_rest():
    board = (0b11111,) + (0b1111,) * 8 + (0,)
    result = place(board, "I", (1, 9))
    assert result.lines == 4 and result.cells_cleared == 4
    assert result.board == (1,) + (0,) * 9


def test_env_is_deterministic_and_rejects_illegal_use():
    a, b = TetrisEnv(max_pieces=2), TetrisEnv(max_pieces=2)
    assert a.reset(7) == b.reset(7)
    with pytest.raises(ValueError):
        a.step((0, 99))
    assert a.step((0, 0)) == b.step((0, 0))
    *_, terminated, truncated, _ = a.step((0, 4))
    assert truncated and not terminated
    with pytest.raises(RuntimeError):
        a.step((0, 0))
    assert MAX_PIECES == 500
