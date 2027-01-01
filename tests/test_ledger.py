import json

import pytest

from tetris_hl import ledger

TRIAL = {
    "policy": "v0", "split": "dev", "change_type": "probe", "seeds": [0, 1], "config": {}, "notes": "",
    "episodes": 1, "env_steps": 10, "score_mean": 1, "score_min": 1, "score_max": 1, "topouts": 0,
    "tetris_rate": 0.0, "per_episode": [],
}  # fmt: skip


def test_append_keeps_history_and_accumulates_steps(tmp_path):
    path = tmp_path / "trials.jsonl"
    ledger.append(TRIAL, path)
    first = path.read_text()
    entry = ledger.append(TRIAL, path)
    assert path.read_text().startswith(first)
    assert (entry["trial_index"], entry["cumulative_env_steps"]) == (1, 20)


def test_incomplete_trials_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="notes"):
        ledger.append({k: v for k, v in TRIAL.items() if k != "notes"}, tmp_path / "t.jsonl")


def test_committed_ledger_is_consistent():
    steps = 0
    for index, entry in enumerate(ledger.read()):
        steps += entry["env_steps"]
        assert entry["trial_index"] == index, json.dumps(entry)[:200]
        assert entry["cumulative_env_steps"] == steps
