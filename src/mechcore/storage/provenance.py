"""Provenance for every intervention experiment."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def hash_payload(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


@dataclass
class Provenance:
    model_id: str
    prompt: str
    interventions: list[dict[str, Any]] = field(default_factory=list)
    seed: int = 0
    created_at: str = field(default_factory=utc_now)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "model_id": self.model_id,
            "prompt": self.prompt,
            "interventions": list(self.interventions),
            "seed": self.seed,
            "created_at": self.created_at,
            "notes": list(self.notes),
        }
        payload["id"] = hash_payload(payload)
        return payload
