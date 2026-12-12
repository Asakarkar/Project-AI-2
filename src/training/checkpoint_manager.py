"""Atomic CycleGAN checkpoint persistence and random-state restoration."""

from __future__ import annotations

import os
import random
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch


class CheckpointManager:
    """Write resumable training state without exposing partial checkpoint files."""

    def __init__(self, directory: str | Path, latest_name: str = "latest.pt"):
        if not latest_name or Path(latest_name).name != latest_name:
            raise ValueError("latest_name must be a plain filename.")
        self.directory = Path(directory).expanduser()
        self.latest_path = self.directory / latest_name

    def save(
        self,
        state: dict[str, Any],
        *,
        filename: str | None = None,
    ) -> Path:
        target = self.directory / (filename or self.latest_path.name)
        if target.parent.resolve() != self.directory.resolve():
            raise ValueError("Checkpoint filename must remain inside its directory.")
        self.directory.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{target.stem}.",
            suffix=".tmp",
            dir=self.directory,
        )
        os.close(descriptor)
        try:
            torch.save(state, temporary_name)
            os.replace(temporary_name, target)
        finally:
            Path(temporary_name).unlink(missing_ok=True)
        return target

    def load(
        self,
        path: str | Path | None = None,
        *,
        map_location: str | torch.device = "cpu",
        restore_rng: bool = True,
    ) -> dict[str, Any]:
        target = Path(path) if path is not None else self.latest_path
        if not target.is_file():
            raise FileNotFoundError(f"Checkpoint does not exist: {target}")
        state = torch.load(target, map_location=map_location, weights_only=False)
        if not isinstance(state, dict):
            raise ValueError(f"Invalid checkpoint structure: {target}")
        if restore_rng and "rng_state" in state:
            restore_random_state(state["rng_state"])
        return state

    def load_latest_if_available(
        self,
        *,
        map_location: str | torch.device = "cpu",
        restore_rng: bool = True,
    ) -> dict[str, Any] | None:
        if not self.latest_path.is_file():
            return None
        return self.load(
            self.latest_path,
            map_location=map_location,
            restore_rng=restore_rng,
        )


def capture_random_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_random_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])
