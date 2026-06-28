#!/usr/bin/env python3
from __future__ import annotations

import os
import sys
from pathlib import Path


def ensure_runtime_cache_env() -> None:
    cache_root = Path(os.getenv("HISIM_SGLANG_CACHE_ROOT", "/tmp/hisim_sglang_cache"))
    defaults = {
        "XDG_CACHE_HOME": cache_root / "xdg",
        "HF_HOME": cache_root / "hf",
        "TORCH_HOME": cache_root / "torch",
        "TRITON_CACHE_DIR": cache_root / "triton",
        "FLASHINFER_WORKSPACE_BASE": cache_root / "flashinfer",
    }
    for key, path in defaults.items():
        os.environ.setdefault(key, str(path))
        Path(os.environ[key]).mkdir(parents=True, exist_ok=True)

    hf_home = Path(os.environ["HF_HOME"])
    os.environ.setdefault("HF_HUB_CACHE", str(hf_home / "hub"))
    os.environ.setdefault("HF_MODULES_CACHE", str(hf_home / "modules"))
    flashinfer_base = Path(os.environ["FLASHINFER_WORKSPACE_BASE"])
    os.environ.setdefault("FLASHINFER_CUBIN_DIR", str(flashinfer_base / ".cache" / "flashinfer" / "cubins"))
    Path(os.environ["HF_HUB_CACHE"]).mkdir(parents=True, exist_ok=True)
    Path(os.environ["HF_MODULES_CACHE"]).mkdir(parents=True, exist_ok=True)
    Path(os.environ["FLASHINFER_CUBIN_DIR"]).mkdir(parents=True, exist_ok=True)


def main() -> None:
    ensure_runtime_cache_env()
    from sglang.srt.entrypoints.http_server import launch_server
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree

    server_args = prepare_server_args(sys.argv[1:])
    try:
        launch_server(server_args)
    finally:
        kill_process_tree(os.getpid(), include_parent=False)


if __name__ == "__main__":
    main()
