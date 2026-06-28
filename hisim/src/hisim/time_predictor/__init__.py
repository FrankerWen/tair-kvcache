from hisim.time_predictor.base import (
    InferTimePredictor,
    FakeRequest,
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
)
