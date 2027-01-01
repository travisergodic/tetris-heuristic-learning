"""Append-only trial ledger: the explicit memory of the system."""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "results" / "trials.jsonl"
SUMMARY = ROOT / "results" / "summary.csv"

CHANGE_TYPES = ("baseline", "structural", "scalar", "simplify", "probe", "final")
SUMMARY_FIELDS = (
    "trial_index", "timestamp", "policy", "split", "change_type", "episodes", "env_steps",
    "cumulative_env_steps", "score_mean", "score_min", "score_max", "topouts", "tetris_rate",
    "notes",
)  # fmt: skip
REQUIRED = frozenset(SUMMARY_FIELDS) | {"seeds", "config", "code_hash", "git_commit", "per_episode"}


def _code_hash() -> str:
    """Hash the files that determine a score, so a dirty tree is identifiable."""

    digest = hashlib.sha256()
    for name in ("env.py", "policy.py", "baselines.py", "atari/env.py", "atari/policy.py"):
        digest.update((ROOT / "tetris_hl" / name).read_bytes())
    return digest.hexdigest()[:12]


CODE_HASH = _code_hash()  # taken at import, so edits made during a long run do not leak in


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def read(path: Path = LEDGER) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def append(trial: dict[str, Any], path: Path = LEDGER) -> dict[str, Any]:
    """Complete, validate and append one trial. Earlier lines are never changed."""

    history = read(path)
    previous = history[-1]["cumulative_env_steps"] if history else 0
    entry = {
        "trial_index": len(history),
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "code_hash": CODE_HASH,
        "git_commit": _git_commit(),
        **trial,
        "cumulative_env_steps": previous + trial["env_steps"],
    }
    if missing := sorted(REQUIRED - entry.keys()):
        raise ValueError(f"trial is missing fields: {missing}")
    if entry["change_type"] not in CHANGE_TYPES:
        raise ValueError(f"unknown change_type {entry['change_type']!r}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry


def write_summary(ledger: Path = LEDGER, summary: Path = SUMMARY) -> None:
    with summary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, SUMMARY_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(read(ledger))
