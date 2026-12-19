"""Optional adapters. They report unavailability instead of inventing a backend."""

from __future__ import annotations

from typing import Any

from mechcore.backends.base import backend_status


def optional_backend(name: str) -> dict[str, Any]:
    rows = {row["name"]: row for row in backend_status()}
    if name not in rows:
        return {"name": name, "available": False, "reason": "unknown backend"}
    row = dict(rows[name])
    if not row["available"]:
        row["reason"] = f"{name} is not installed; MechanisticCore stays on the local backends"
    return row
