"""Content fingerprints for external AIC performance databases."""

from __future__ import annotations

import hashlib
from pathlib import Path


def aic_database_sha256(
    database_path: str | None,
    *,
    device_name: str,
    backend: str,
    backend_version: str,
) -> str | None:
    """Hash the system spec and performance files consumed by an AIC replay."""
    if not database_path:
        return None

    root = Path(database_path).resolve()
    targets = [
        root / f"{device_name}.yaml",
        root / "data" / device_name / backend / backend_version,
        root / "data" / device_name / "nccl",
    ]
    files: list[Path] = []
    for target in targets:
        if target.is_file():
            files.append(target)
        elif target.is_dir():
            files.extend(path for path in target.rglob("*") if path.is_file())
    if not files:
        return None

    digest = hashlib.sha256()
    for path in sorted(set(files)):
        relative = path.relative_to(root).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        digest.update(b"\0")
    return digest.hexdigest()
