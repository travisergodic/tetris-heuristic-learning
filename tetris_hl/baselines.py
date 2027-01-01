"""Frozen earlier policies, kept callable for comparison, and the policy registry."""

from __future__ import annotations

import random

from .env import Action, Obs, Placement, placements
from .policy import Config, HeuristicPolicy, surface


class RandomPolicy:
    def reset(self, seed: int) -> None:
        self._rng = random.Random(seed)

    def act(self, obs: Obs) -> Action:
        return self._rng.choice(placements(obs.board, obs.current)).action


class GreedyPolicy:
    """Pick the placement with the best immediate ``value``."""

    def reset(self, seed: int) -> None:
        pass

    def value(self, p: Placement) -> float:
        raise NotImplementedError

    def act(self, obs: Obs) -> Action:
        return max(placements(obs.board, obs.current), key=self.value).action


class V0(GreedyPolicy):
    """First guess: height, holes and bumpiness."""

    def value(self, p: Placement) -> float:
        heights = [c.bit_length() for c in p.board]
        bumpiness = sum(abs(a - b) for a, b in zip(heights, heights[1:]))
        return p.lines - 0.5 * sum(heights) / 10 - 4 * surface(p.board).holes - 0.5 * bumpiness


class V1(GreedyPolicy):
    """Survival only: never tops out within an episode, but scores through singles."""

    def value(self, p: Placement) -> float:
        s = surface(p.board)
        return (
            3 * p.lines - 4 * s.holes - 3 * s.row_transitions - 9 * s.column_transitions
            - 3 * s.wells - 4 * p.landing_row
        )  # fmt: skip


POLICIES = {"random": RandomPolicy, "v0": V0, "v1": V1, "best": HeuristicPolicy}


def make_policy(name: str, config: Config | None = None) -> GreedyPolicy | HeuristicPolicy | RandomPolicy:
    if name == "best":
        return HeuristicPolicy(config)
    if config is not None:
        raise ValueError(f"{name} is frozen and takes no config")
    return POLICIES[name]()
