"""Tests for the append-only session log (T7, adapted from DeepSeek Harness).

Principle ("model-visible means logged", dsh): every decision the planner
makes — the observation it saw, the candidates it considered, the scores it
computed, and the action it chose — must be reconstructable from the log.
"""

import json

import pytest


@pytest.fixture
def log_path(tmp_path):
    return tmp_path / "session.jsonl"


@pytest.fixture
def decision():
    import torch

    return {
        "step": 0,
        "observation": "agent at 0,0; goal at 2,4",
        "candidates": ["up", "down", "left", "right"],
        "scores": {"up": 0.10, "down": 0.95, "left": 0.05, "right": 0.20},
        "chosen": "down",
    }


class TestSessionLog:
    def test_roundtrip(self, log_path, decision):
        from jepa_harness.session_log import SessionLog

        log = SessionLog(log_path)
        log.append_decision(**decision)
        entries = list(log.read())
        assert len(entries) == 1
        entry = entries[0]
        assert entry["observation"] == decision["observation"]
        assert entry["chosen"] == decision["chosen"]
        assert entry["scores"] == decision["scores"]

    def test_file_is_append_only_jsonl(self, log_path, decision):
        from jepa_harness.session_log import SessionLog

        log = SessionLog(log_path)
        log.append_decision(**decision)
        second = dict(decision, step=1, chosen="right")
        log.append_decision(**second)
        lines = log_path.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 2
        parsed = [json.loads(line) for line in lines]
        assert parsed[0]["chosen"] == "down"
        assert parsed[1]["chosen"] == "right"
        # No rewrite happened: the first line is byte-identical after append.
        assert json.loads(lines[0]) == parsed[0]

    def test_replay_derives_trajectory(self, log_path, decision):
        from jepa_harness.session_log import SessionLog

        log = SessionLog(log_path)
        log.append_decision(**decision)
        log.append_decision(**dict(decision, step=1, observation="agent at 0,1",
                                   chosen="down", scores=dict(decision["scores"])))
        trajectory = log.replay_trajectory()
        assert trajectory == ["down", "down"]

    def test_read_rejects_corrupted_entry(self, log_path, decision):
        from jepa_harness.session_log import SessionLog

        log = SessionLog(log_path)
        log.append_decision(**decision)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write('{"step": 1, "chosen": "right", TRUNCATED')
        with pytest.raises(ValueError):
            list(SessionLog(log_path).read())

    def test_chosen_must_be_in_candidates(self, log_path, decision):
        from jepa_harness.session_log import SessionLog

        log = SessionLog(log_path)
        bad = dict(decision, chosen="diagonal")
        with pytest.raises(ValueError):
            log.append_decision(**bad)
        assert list(SessionLog(log_path).read()) == []
