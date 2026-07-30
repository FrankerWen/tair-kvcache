"""Content fingerprints for external AIC performance databases."""

from __future__ import annotations

import hashlib
import importlib.util
from functools import lru_cache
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


def _aiconfigurator_package_root(aic_root: str | None) -> Path | None:
    if aic_root:
        root = Path(aic_root).resolve()
        for candidate in (
            root / "src" / "aiconfigurator",
            root / "aiconfigurator",
            root,
        ):
            if (candidate / "__init__.py").is_file():
                return candidate

    spec = importlib.util.find_spec("aiconfigurator")
    if spec is None or spec.origin is None:
        return None
    package_root = Path(spec.origin).resolve().parent
    return package_root if (package_root / "__init__.py").is_file() else None


@lru_cache(maxsize=8)
def aic_source_sha256(aic_root: str | None) -> str | None:
    """Hash Aiconfigurator Python implementation consumed by an AIC replay."""
    package_root = _aiconfigurator_package_root(aic_root)
    if package_root is None:
        return None
    files = sorted(path for path in package_root.rglob("*.py") if path.is_file())
    if not files:
        return None

    digest = hashlib.sha256()
    digest.update(b"aiconfigurator-python-source.v1\0")
    for path in files:
        relative = path.relative_to(package_root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(path.stat().st_size.to_bytes(8, "big"))
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()
