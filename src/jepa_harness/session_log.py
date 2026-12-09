"""Append-only session log of planner decisions (T7).

Adapted from the DeepSeek Harness principle "model-visible means logged":
every planner decision — the observation seen, the candidate actions, the
scores, and the chosen action — is appended to a JSONL file, and the whole
trajectory is reconstructable from it by replay.

The file is never rewritten in place; appends only. A truncated/corrupted
tail raises ValueError on read instead of being silently repaired.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List


class SessionLog:
    REQUIRED_FIELDS = ("step", "observation", "candidates", "scores", "chosen")

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)

    def append_decision(
        self,
        step: int,
        observation: str,
        candidates: List[str],
        scores: Dict[str, float],
        chosen: str,
    ) -> None:
        """Validate one decision and append it as a single JSONL line."""
        if chosen not in candidates:
            raise ValueError(
                f"chosen action {chosen!r} is not in candidates {candidates!r}"
            )
        missing = set(candidates) - set(scores)
        if missing:
            raise ValueError(f"scores missing for candidates: {sorted(missing)}")
        entry = {
            "step": int(step),
            "observation": str(observation),
            "candidates": list(candidates),
            "scores": {k: float(v) for k, v in scores.items()},
            "chosen": chosen,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def read(self) -> Iterable[dict]:
        """Yield every logged decision; a malformed line raises ValueError."""
        if not self.path.exists():
            return
        with open(self.path, "r", encoding="utf-8") as f:
            for line_number, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"{self.path}:{line_number}: corrupted session log entry: {exc}"
                    ) from exc
                for field in self.REQUIRED_FIELDS:
                    if field not in entry:
                        raise ValueError(
                            f"{self.path}:{line_number}: entry missing {field!r}"
                        )
                yield entry

    def replay_trajectory(self) -> List[str]:
        """The sequence of chosen actions, in order."""
        return [entry["chosen"] for entry in self.read()]
