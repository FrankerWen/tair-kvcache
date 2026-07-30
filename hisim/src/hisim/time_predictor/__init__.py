from hisim.time_predictor.base import (
    decode_past_kv_lengths,
    InferTimePredictor,
    FakeRequest,
    normalize_decode_request_info,
    ScheduleBatch,
)
try:
    from hisim.time_predictor.aiconfigurator import (
        AIConfiguratorTimePredictor,
    )
except Exception as exc:
    _aiconfigurator_import_error = exc

    class AIConfiguratorTimePredictor(InferTimePredictor):
        def __init__(self, *args, **kwargs):
            raise ImportError(
                "AIConfiguratorTimePredictor is unavailable with the installed "
                "aiconfigurator package."
            ) from _aiconfigurator_import_error


__all__ = (
    FakeRequest,
    ScheduleBatch,
    InferTimePredictor,
    AIConfiguratorTimePredictor,
    decode_past_kv_lengths,
    normalize_decode_request_info,
)
