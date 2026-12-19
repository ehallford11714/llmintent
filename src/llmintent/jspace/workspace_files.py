"""Atomic workspace output and integrity-checked pair checkpoints."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile


def atomic_text(path: Path, content: str):
    with NamedTemporaryFile("w", encoding="utf-8", newline="", dir=path.parent, delete=False) as f:
        temporary = Path(f.name)
        try:
            f.write(content)
            f.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _digest(data):
    return sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


class PairStore:
    """Validate configuration and replayed baseline captures before reusing any row."""

    def __init__(self, directory, run, layers, encoded, resume):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.signature = _digest([run, layers, encoded])
        self.resume = resume

    def evaluate(self, case_id, layer, pair, compute):
        path = self.directory / (_digest([case_id, layer]) + ".json")
        digest = sha256(self.signature.encode())
        for values in (pair.h_source, pair.h_donor, pair.source_logits, pair.donor_logits):
            digest.update(values.tobytes())
        key = digest.hexdigest()
        if self.resume and path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            row = data.get("row") if isinstance(data, dict) else None
            if (not isinstance(row, dict) or data.get("signature") != self.signature
                    or data.get("checksum") != _digest([self.signature, data.get("key"), row])
                    or row.get("case_id") != case_id or row.get("layer") != layer):
                raise ValueError(f"{case_id}, block {layer}: checkpoint mismatch. Start a fresh run.")
            if data["key"] == key:
                return row
            # Tiny floating-point differences between processes can affect a
            # single capture. Re-measure this pair without discarding the rest.
        row = compute()
        data = {"signature": self.signature, "key": key, "row": row,
                "checksum": _digest([self.signature, key, row])}
        atomic_text(path, json.dumps(data, allow_nan=False))
        return row
