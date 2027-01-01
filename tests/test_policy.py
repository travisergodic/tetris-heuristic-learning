"""Regression tests: each one pins down a behaviour that an iteration had to learn."""

import pytest

from tetris_hl import ledger
from tetris_hl.baselines import make_policy
from tetris_hl.env import EMPTY_BOARD, MAX_PIECES, Obs, place
from tetris_hl.evaluate import parse_overrides, run_episode
from tetris_hl.policy import HeuristicPolicy, surface


def board(*rows: str) -> tuple[int, ...]:
    """Build a board from rows listed top to bottom."""

    return tuple(sum((row[c] == "#") << r for r, row in enumerate(reversed(rows))) for c in range(10))


def act(b, current, upcoming, left=100):
    return place(b, current, HeuristicPolicy().act(Obs(b, current, upcoming, left)))


def test_surface_on_a_small_board():
    s = surface(board("#.........", "..########"))
    assert (s.holes, s.wells) == (1, 1)
    assert s.row_transitions == 4  # row 0: wall-empty, empty-filled; row 1: filled-empty, empty-wall


def test_spends_an_i_on_a_ready_tetris():
    assert act(board(*["#########."] * 4), "I", "T").lines == 4


def test_waits_for_the_i_when_low():
    assert act(board(*["#########."] * 3), "L", "I").lines == 0


def test_burns_lines_in_a_drought_when_high():
    """v4 and v10-v12 died on clean, ready stacks because burning never paid."""

    b = board("########..", *["#########."] * 15)
    assert act(b, "L", "J").lines > 0


def test_lost_position_still_returns_a_legal_action():
    b = tuple((1 << 18) - 1 - (1 << c) for c in range(10))
    assert act(b, "O", "I") is not None


@pytest.mark.parametrize("name, trial", [("random", 0), ("v0", 1), ("v1", 2)])
def test_baselines_reproduce_the_ledger(name, trial):
    for want in ledger.read()[trial]["per_episode"]:
        assert run_episode(name, None, want["seed"], MAX_PIECES) == want


@pytest.mark.parametrize("index", [0, 8, 50])
def test_best_policy_reproduces_trial_29(index):
    """Golden episodes: a refactor must not change a single move."""

    want = ledger.read()[29]["per_episode"][index]
    assert run_episode("best", None, want["seed"], MAX_PIECES) == want


def test_configs():
    assert parse_overrides(["beam=2"]).beam == 2
    with pytest.raises(ValueError):
        make_policy("v0", parse_overrides([]))
    assert surface(EMPTY_BOARD).holes == 0
