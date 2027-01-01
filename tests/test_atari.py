import pytest

pytest.importorskip("envpool")

from tetris_hl.atari.env import ACTIONS, AtariTetris, from_board, identify, to_board  # noqa: E402
from tetris_hl.atari.evaluate import run_episode  # noqa: E402
from tetris_hl.atari.policy import CYCLE, SPAWNS, Config, CyclePlanner, route  # noqa: E402


def test_cells_round_trip_and_identify():
    board = (3, 1, 0, 0, 0, 0, 0, 0, 0, 7)
    assert to_board(from_board(board)) == board
    assert identify(frozenset({(5, 4), (6, 4), (7, 4), (8, 4)})) == ("I", 1, 4)
    assert identify(frozenset({(0, 0), (2, 0), (3, 0), (4, 0)})) is None


def test_routes_match_the_game():
    """Every steered piece of two cycles lands where planned, as the cycle predicts."""

    game, planner = AtariTetris(), CyclePlanner(Config(depth=3, beam=4))
    spawn = game.start()
    for i in range(32):
        assert (spawn.piece, spawn.rotation, spawn.left) == (CYCLE[i % 16], *SPAWNS[i % 16][:2])
        spawn = game.play(planner.act(spawn))
    assert game.deviated == game.missed == planner.skipped == 0


def test_route_limits_get_tighter_along_the_way():
    near, far = route(0, (0, 3)), route(0, (0, 8))
    assert (near.samples, far.samples) == (0, 5)
    assert dict(far.limits)[9] < dict(near.limits)[3]


def test_blocked_spawn_has_no_placement():
    wall = tuple((1 << 20) - 1 if c == 4 else 0 for c in range(10))
    assert not list(CyclePlanner().reachable(wall, 0))
    assert len(list(CyclePlanner().reachable((0,) * 10, 0))) == len(ACTIONS["O"])


def test_sticky_actions_do_not_break_the_controller():
    """Trials 44-45 topped out because the controller stopped looking while dropping."""

    result = run_episode(Config(depth=3, beam=4, floor=3), seed=1, max_frames=6000, sticky=0.25)
    assert not result["topout"] and result["missed"] == 0
