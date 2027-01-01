"""Run a policy on a fixed seed split and record the trial."""

from __future__ import annotations

import argparse
import os
import statistics
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, fields
from typing import Any

from . import ledger
from .baselines import POLICIES, make_policy
from .env import LINE_SCORES, MAX_PIECES, TetrisEnv
from .policy import Config

SPLITS = {
    "dev": range(0, 20),  # free to inspect and tune on
    "holdout": range(1000, 1050),  # final comparison only
    "search": range(10_500, 10_560),  # for --set probes; search.py draws its own blocks
    "audit": range(2000, 2050),  # untouched until a result is about to be claimed
}
RESERVED = ("holdout", "audit")
TETRIS = len(LINE_SCORES) - 1


def run_episode(policy_name: str, config: Config | None, seed: int, max_pieces: int) -> dict[str, Any]:
    env, policy = TetrisEnv(max_pieces), make_policy(policy_name, config)
    obs, done = env.reset(seed), False
    policy.reset(seed)
    score = steps = 0
    clears = [0] * (TETRIS + 1)
    terminated = False
    while not done:
        obs, reward, terminated, truncated, info = env.step(policy.act(obs))
        score += reward
        steps += 1
        clears[info["lines"]] += 1
        done = terminated or truncated
    return {"seed": seed, "score": score, "steps": steps, "topout": terminated, "clears": clears[1:]}


def summarize(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    scores = [e["score"] for e in episodes]
    lines = sum(n * (i + 1) for e in episodes for i, n in enumerate(e["clears"]))
    tetris_lines = TETRIS * sum(e["clears"][-1] for e in episodes)
    return {
        "episodes": len(episodes),
        "env_steps": sum(e["steps"] for e in episodes),
        "score_mean": round(statistics.fmean(scores), 1),
        "score_min": min(scores),
        "score_max": max(scores),
        "topouts": sum(e["topout"] for e in episodes),
        "tetris_rate": round(tetris_lines / lines, 4) if lines else 0.0,
        "per_episode": episodes,
    }


def evaluate(
    policy_name: str,
    seeds: range,
    *,
    config: Config | None = None,
    max_pieces: int = MAX_PIECES,
    pool: ProcessPoolExecutor | None = None,
) -> dict[str, Any]:
    """Evaluate without recording. Every caller must record the steps it used."""

    n = len(seeds)
    args = ([policy_name] * n, [config] * n, seeds, [max_pieces] * n)
    if pool is not None:
        return summarize(list(pool.map(run_episode, *args)))
    with ProcessPoolExecutor(os.cpu_count()) as own_pool:
        return summarize(list(own_pool.map(run_episode, *args)))


def parse_overrides(items: list[str]) -> Config:
    """Turn ``KEY=VALUE`` items into a config; field types follow the defaults."""

    types = {f.name: type(f.default) for f in fields(Config)}
    return Config(**{k: types[k](v) for k, v in (item.split("=") for item in items)})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", default="best", choices=POLICIES)
    parser.add_argument("--split", default="dev", choices=SPLITS)
    parser.add_argument("--max-pieces", type=int, default=MAX_PIECES)
    parser.add_argument("--change-type", default="probe", choices=ledger.CHANGE_TYPES)
    parser.add_argument("--notes", required=True, help="hypothesis, or what this trial checks")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    args = parser.parse_args()

    if args.set and (args.policy != "best" or args.split in RESERVED):
        parser.error("--set needs --policy best and a split that is not reserved")
    config = parse_overrides(args.set) if args.policy == "best" else None
    result = evaluate(args.policy, SPLITS[args.split], config=config, max_pieces=args.max_pieces)
    notes = " ".join([*(f"[{x}]" for x in args.set), args.notes])
    if args.max_pieces != MAX_PIECES:
        notes = f"[max_pieces={args.max_pieces}] {notes}"
    entry = ledger.append(
        {
            "policy": args.policy,
            "split": args.split,
            "change_type": args.change_type,
            "seeds": [SPLITS[args.split].start, SPLITS[args.split].stop],
            "config": asdict(config) if config else {},
            "notes": notes,
            **result,
        }
    )
    ledger.write_summary()
    clears = [sum(e["clears"][i] for e in result["per_episode"]) for i in range(TETRIS)]
    print(
        f"#{entry['trial_index']} {args.policy} {' '.join(args.set)} {args.split}: mean={result['score_mean']} "
        f"min={result['score_min']} max={result['score_max']} topouts={result['topouts']}"
        f"/{result['episodes']} tetris_rate={result['tetris_rate']:.1%} clears(1-4)={clears}"
    )


if __name__ == "__main__":
    main()
