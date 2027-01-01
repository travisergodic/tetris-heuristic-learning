"""Play full Atari episodes and record them in results/atari_trials.jsonl.

With the standard setup the game is deterministic: pieces do not depend on the
seed, so one episode per config is the exact score. ``--sticky`` repeats the
previous action with that probability, which makes seeds matter and tests whether
the controller really reacts to the screen.
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, fields
from typing import Any

from .. import ledger
from ..evaluate import summarize
from .env import MAX_FRAMES, AtariTetris
from .policy import Config, CyclePlanner

LEDGER = ledger.ROOT / "results" / "atari_trials.jsonl"
POINTS = {1.0: 1, 2.0: 2, 3.0: 3, 10.0: 4}  # reward -> lines


def run_episode(config: Config, seed: int = 0, max_frames: int = MAX_FRAMES, sticky: float = 0.0) -> dict[str, Any]:
    game, policy = AtariTetris(seed, max_frames, sticky), CyclePlanner(config, max_frames)
    spawn, pieces = game.start(), 0
    while spawn:
        spawn = game.play(policy.act(spawn))
        pieces += 1
    clears = [0, 0, 0, 0]
    for _, reward in game.rewards:
        clears[POINTS[reward] - 1] += 1
    return {
        "seed": seed, "score": int(game.score), "steps": game.frame, "topout": game.frame < max_frames,
        "clears": clears, "pieces": pieces, "deviated": game.deviated, "missed": game.missed, "skipped": policy.skipped,
    }  # fmt: skip


def parse(items: list[str]) -> Config:
    types = {f.name: type(f.default) for f in fields(Config)}
    return Config(**{k: types[k](v) for k, v in (item.split("=") for item in items)})


def record(episodes: list[dict[str, Any]], config: Config, notes: str, change_type: str, split: str) -> dict[str, Any]:
    return ledger.append(
        {
            "policy": "atari", "split": split, "change_type": change_type, "config": asdict(config),
            "seeds": [e["seed"] for e in episodes], "notes": notes, **summarize(episodes),
        },
        LEDGER,
    )  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE[,VALUE...]",
                        help="config overrides; a comma list runs one trial per value")
    parser.add_argument("--frames", type=int, default=MAX_FRAMES)
    parser.add_argument("--sticky", type=float, default=0.0)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--change-type", default="probe", choices=ledger.CHANGE_TYPES)
    parser.add_argument("--notes", required=True)
    args = parser.parse_args()

    variants: list[list[str]] = [[]]
    for item in args.set:
        key, values = item.split("=")
        variants = [[*v, f"{key}={x}"] for v in variants for x in values.split(",")]
    split = f"sticky{args.sticky}" if args.sticky else "deterministic"
    prefix = f"[frames={args.frames}] " if args.frames != MAX_FRAMES else ""
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        jobs = [
            [pool.submit(run_episode, parse(v), s, args.frames, args.sticky) for s in range(args.seeds)]
            for v in variants
        ]
        for v, futures in zip(variants, jobs):
            episodes = [f.result() for f in futures]
            name = " ".join(v)
            e = record(episodes, parse(v), f"{prefix}{f'[{name}] ' if name else ''}{args.notes}", args.change_type, split)
            print(f"#{e['trial_index']} {name or 'default'}: score={e['score_mean']} min={e['score_min']} "
                  f"pieces={episodes[0]['pieces']} topouts={e['topouts']}/{e['episodes']} "
                  f"clears={[sum(x['clears'][i] for x in episodes) for i in range(4)]} "
                  f"deviated={sum(x['deviated'] for x in episodes)} missed={sum(x['missed'] for x in episodes)}", flush=True)


if __name__ == "__main__":
    main()
