"""Scalar search (cross-entropy method), kept separate from structural edits.

Every generation uses fresh seeds from a range reserved for searching, so a
candidate cannot win by fitting a few fixed seeds and dev stays a real check.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace

from . import ledger
from .evaluate import SPLITS, run_episode, summarize
from .policy import BEST, VERSIONS, Config

SEARCH_SEEDS = range(11_000, 1_000_000)
TUNABLE = (
    "danger_height", "panic", "small_clear", "well_fill", "ready", "stack_bumpiness",
    "holes", "row_transitions", "column_transitions", "wells", "landing",
)  # fmt: skip
assert not any(s in SEARCH_SEEDS for split in SPLITS.values() for s in split)


def to_config(base: Config, logs: dict[str, float]) -> Config:
    values = {k: round(math.exp(v), 3) for k, v in logs.items()}
    values["danger_height"] = round(values["danger_height"])
    return replace(base, **values)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", default=BEST, choices=VERSIONS)
    parser.add_argument("--generations", type=int, default=6)
    parser.add_argument("--population", type=int, default=24)
    parser.add_argument("--episodes", type=int, default=8, help="episodes per candidate")
    parser.add_argument("--final-episodes", type=int, default=60)
    parser.add_argument("--sigma", type=float, default=0.5, help="initial spread in log space")
    parser.add_argument("--beam", type=int, help="narrower beam while searching, to save time")
    parser.add_argument("--seed", type=int, default=0, help="also selects a fresh seed block")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    base = VERSIONS[args.policy]
    trial_base = base if args.beam is None else replace(base, beam=args.beam)
    mean = {k: math.log(max(getattr(base, k), 0.1)) for k in TUNABLE}
    sigma = dict.fromkeys(TUNABLE, args.sigma)
    sigma["danger_height"] = args.sigma / 2
    first = SEARCH_SEEDS.start + args.seed * 1000

    with ProcessPoolExecutor(os.cpu_count()) as pool:

        def scores(configs: list[Config], seeds: range, notes: str, change_type: str) -> list[float]:
            jobs = [(args.policy, c, s, 500) for c in configs for s in seeds]
            episodes = list(pool.map(run_episode, *zip(*jobs), chunksize=2))
            n = len(seeds)
            groups = [summarize(episodes[i : i + n]) for i in range(0, len(episodes), n)]
            population = [{"config": asdict(c), "score_mean": g["score_mean"]} for c, g in zip(configs, groups)]
            population.sort(key=lambda x: -x["score_mean"])
            ledger.append(
                {
                    **summarize(episodes),
                    "policy": args.policy,
                    "split": "search",
                    "change_type": change_type,
                    "seeds": [seeds.start, seeds.stop],
                    "config": population[0]["config"],
                    "notes": notes,
                    "per_episode": [],
                    "population": population,
                }
            )
            return [g["score_mean"] for g in groups]

        for generation in range(args.generations):
            logs = [mean] + [
                {k: rng.gauss(mean[k], sigma[k]) for k in TUNABLE} for _ in range(args.population - 1)
            ]
            start = first + generation * args.episodes
            result = scores(
                [to_config(trial_base, x) for x in logs],
                range(start, start + args.episodes),
                f"CEM generation {generation}: mean over the whole population",
                "scalar",
            )
            order = sorted(range(len(logs)), key=lambda i: -result[i])
            elite = [logs[i] for i in order[: max(4, args.population // 4)]]
            mean = {k: statistics.fmean(e[k] for e in elite) for k in TUNABLE}
            sigma = {k: 0.3 * sigma[k] + 0.7 * statistics.pstdev([e[k] for e in elite]) for k in TUNABLE}
            print(f"gen {generation}: center={result[0]:.0f} best={max(result):.0f} "
                  f"population={statistics.fmean(result):.0f}", flush=True)

        found = to_config(base, mean)
        seeds = range(first + 500, first + 500 + args.final_episodes)
        before, after = scores([base, found], seeds, "Start config vs CEM result on fresh seeds", "probe")
    ledger.write_summary()
    print(f"{args.policy}={before:.0f} found={after:.0f} on {len(seeds)} fresh seeds")
    print(json.dumps({k: getattr(found, k) for k in TUNABLE}))


if __name__ == "__main__":
    main()
