"""Telemetria por episode: uma linha JSONL por task rodada."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class Episode:
    bench: str  # deepswe | gauntlet | sbl
    model: str
    task_id: str
    solved: Optional[bool] = None  # None = não avaliado (timeout/erro de infra)
    finish: str = "unknown"  # resolved | failed | timeout | error
    wall_s: float = 0.0
    turns: int = 0
    tokens_prompt: int = 0
    tokens_completion: int = 0
    compactions: int = 0
    ctx_limit: int = 0
    extras: dict = field(default_factory=dict)

    @property
    def tokens_total(self) -> int:
        return self.tokens_prompt + self.tokens_completion

    def to_dict(self) -> dict:
        return asdict(self)


class EpisodeLog:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def add(self, ep: Episode) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(ep.to_dict(), ensure_ascii=False) + "\n")

    def read(self) -> list[Episode]:
        if not self.path.exists():
            return []
        out = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                out.append(Episode(**json.loads(line)))
        return out