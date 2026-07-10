import json
import os

from hisim.utils import get_logger


logger = get_logger("hisim")

_INSTALLED_PATH: str | None = None


def _compare_out_dir() -> str:
    return (
        os.getenv("HISIM_SGLANG_CMP_OUT_DIR")
        or os.getenv("HISIM_OUTPUT_DIR")
        or "/tmp/hisim/simulation"
    )


def install_trace_replay_predictor_from_env() -> bool:
    """Install an actual-trace duration predictor when requested by the environment."""
    path = os.getenv("HISIM_TRACE_REPLAY_BATCHES_PATH")
    if not path:
        return False

    global _INSTALLED_PATH
    if _INSTALLED_PATH == path:
        return True

    try:
        from hisim_sglang_compare import event_log
        from hisim_sglang_compare.trace_replay_predictor import (
            TraceReplayTimePredictor,
        )
    except Exception as exc:
        logger.error("Failed to import trace replay predictor helpers: %s", exc)
        raise

    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        batches = data.get("batches", data) if isinstance(data, dict) else data
        if not isinstance(batches, list):
            raise ValueError("trace replay batches payload is not a list")
        fallback_s = float(os.getenv("HISIM_TRACE_REPLAY_FALLBACK_S", "0.001"))
        host_overhead_s = float(os.getenv("HISIM_TRACE_REPLAY_HOST_OVERHEAD_S", "0.0"))
    except Exception as exc:
        logger.error("Failed to load trace replay predictor batches from %s: %s", path, exc)
        raise

    event_log.configure(
        _compare_out_dir(),
        source=os.getenv("HISIM_SGLANG_CMP_SOURCE", "hisim_replay"),
    )
    predictor = TraceReplayTimePredictor(
        batches=batches,
        fallback_s=fallback_s,
        host_overhead_s=host_overhead_s,
    )

    from hisim.simulation.manager.config import ConfigManager

    ConfigManager.get_inference_time_predictor = classmethod(
        lambda cls, model, hw, sched_config: predictor
    )
    _INSTALLED_PATH = path
    event_log.write_event(
        "hisim_predictor_child_patched",
        phase="instant",
        replay_batch_count=len(batches),
        fallback_s=fallback_s,
        host_overhead_s=host_overhead_s,
        batches_path=path,
    )
    return True
