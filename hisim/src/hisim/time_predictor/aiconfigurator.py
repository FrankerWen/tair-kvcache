from hisim.spec.data_type import DataType
from hisim.spec.accelerator import AcceleratorInfo
from hisim.spec.model import ModelInfo
import numpy as np
import bisect
import inspect
import os
import re
import sys
from typing import Optional

from aiconfigurator.sdk import models
from aiconfigurator.sdk.backends.factory import get_backend
from aiconfigurator.sdk.common import (
    CommQuantMode,
    FMHAQuantMode,
    GEMMQuantMode,
    KVCacheQuantMode,
    MoEQuantMode,
    DatabaseMode,
)

try:
    from aiconfigurator.sdk.common import SupportedModels
except ImportError:
    SupportedModels = {}
from aiconfigurator.sdk.config import RuntimeConfig, ModelConfig
from aiconfigurator.sdk.inference_session import InferenceSession
from aiconfigurator.sdk.perf_database import get_database

try:
    from aiconfigurator.sdk.perf_database import get_system_config_path
except ImportError:

    def get_system_config_path():
        return None


from hisim.simulation.types import (
    SchedulerConfig,
)
from hisim.time_predictor import (
    InferTimePredictor,
    ScheduleBatch,
    FakeRequest,
)
from hisim.utils import get_logger


# Map the common data types to AIConfigurator data types.
MAP_DTYPE_TO_GEMMQuantMode = {
    DataType.FP16: GEMMQuantMode.bfloat16,
    DataType.BF16: GEMMQuantMode.bfloat16,
    DataType.FP8: GEMMQuantMode.fp8_block,
    DataType.INT8: GEMMQuantMode.int8_wo,
    DataType.FP4: GEMMQuantMode.nvfp4,
    DataType.INT4: GEMMQuantMode.int4_wo,
    DataType.FP16_TENSOR: GEMMQuantMode.bfloat16,
    DataType.BF16_TENSOR: GEMMQuantMode.bfloat16,
    DataType.FP8_TENSOR: GEMMQuantMode.fp8,
    DataType.INT8_TENSOR: GEMMQuantMode.int8_wo,
    DataType.FP4_TENSOR: GEMMQuantMode.nvfp4,
    DataType.INT4_TENSOR: GEMMQuantMode.int4_wo,
}

MAP_DTYPE_TO_KVCacheQuantMode = {
    DataType.FP16: KVCacheQuantMode.bfloat16,
    DataType.BF16: KVCacheQuantMode.bfloat16,
    DataType.FP8: KVCacheQuantMode.fp8,
    DataType.INT8: KVCacheQuantMode.int8,
}

MAP_DTYPE_TO_FMHAQuantMode = {
    DataType.FP16: FMHAQuantMode.bfloat16,
    DataType.BF16: FMHAQuantMode.bfloat16,
    DataType.FP8: FMHAQuantMode.fp8,
}

MAP_DTYPE_TO_MoEQuantMode = {
    DataType.FP16: MoEQuantMode.bfloat16,
    DataType.BF16: MoEQuantMode.bfloat16,
    DataType.FP8: MoEQuantMode.fp8_block,
    DataType.INT8: MoEQuantMode.fp8_block,
    DataType.FP4: MoEQuantMode.nvfp4,
    DataType.INT4: MoEQuantMode.int4_wo,
    DataType.FP8_TENSOR: MoEQuantMode.fp8_block,
}

MAP_DTYPE_TO_CommQunatMode = {
    DataType.FP16: CommQuantMode.half,
    DataType.BF16: CommQuantMode.half,
    DataType.FP8: CommQuantMode.fp8,
    DataType.INT8: CommQuantMode.int8,
}


logger = get_logger("hisim")


def _build_model_config(
    *, strict_workload_distribution: bool = False, **kwargs
) -> ModelConfig:
    try:
        parameters = inspect.signature(ModelConfig).parameters.values()
    except (TypeError, ValueError):
        parameters = ()

    supports_strict = any(
        parameter.name == "strict_workload_distribution"
        or parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in parameters
    )
    if supports_strict:
        kwargs["strict_workload_distribution"] = bool(strict_workload_distribution)
    elif strict_workload_distribution:
        raise RuntimeError(
            "AIC_STRICT_WORKLOAD_DISTRIBUTION=1 requires an aiconfigurator "
            "ModelConfig with strict_workload_distribution support"
        )

    return ModelConfig(**kwargs)


def resolve_cuda_graph_batch_size(
    logical_batch_size: int, sched_config: SchedulerConfig
) -> int:
    if not (
        sched_config.cuda_graph_enabled
        and sched_config.cuda_graph_padding_enabled
        and sched_config.cuda_graph_batch_sizes
    ):
        return logical_batch_size
    capture_sizes = sorted(
        {int(value) for value in sched_config.cuda_graph_batch_sizes if int(value) > 0}
    )
    index = bisect.bisect_left(capture_sizes, logical_batch_size)
    if index >= len(capture_sizes):
        return logical_batch_size
    return capture_sizes[index]


# XGBoost
def _import_xgboost():
    """
    Try importing a usable XGBoost Python package.

    Note: This repository vendors the XGBoost source tree at `<repo_root>/xgboost/`, which can shadow
    the real Python package depending on cwd/sys.path. We try:
    - Normal import
    - Repository-local Python package import (adds `<repo_root>/xgboost/python-package` to sys.path)
    """

    def _is_usable(mod) -> bool:
        return hasattr(mod, "XGBRegressor") and hasattr(mod, "DMatrix")

    try:
        import xgboost as _xgb  # type: ignore

        if _is_usable(_xgb):
            return _xgb
    except Exception:
        pass

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    local_py_pkg = os.path.join(repo_root, "xgboost", "python-package")
    if os.path.isdir(local_py_pkg) and local_py_pkg not in sys.path:
        sys.path.insert(0, local_py_pkg)

    import xgboost as _xgb2  # type: ignore

    if not _is_usable(_xgb2):
        raise RuntimeError(
            "Imported 'xgboost' but it doesn't look like the python package (missing XGBRegressor/DMatrix). "
            "If you intended to use pip/conda xgboost, install it; if you intended to use the vendored source tree, "
            "make sure it is built properly."
        )
    return _xgb2


def _parse_bucket_from_model_path(path: str) -> tuple[int, int]:
    """
    Parse bucket range from model filename.
    Expected: '*bs<lo>_<hi>*' or '*bs<lo>-<hi>*' or '*bs<lo>to<hi>*'
    """
    base = os.path.basename(path)
    m = re.search(r"bs\s*(\d+)\s*[_\-]\s*(\d+)", base, flags=re.IGNORECASE)
    if not m:
        m = re.search(r"bs\s*(\d+)\s*to\s*(\d+)", base, flags=re.IGNORECASE)
    if not m:
        raise ValueError(f"Cannot parse bucket range from model filename: {base}")
    lo = int(m.group(1))
    hi = int(m.group(2))
    if lo <= 0 or hi <= 0 or lo > hi:
        raise ValueError(f"Invalid bucket range in model filename: {base}")
    return lo, hi


def _load_bucket_models(model_dir: str):
    """
    Load all bucket models from a directory.
    Returns list of (lo, hi, reg) sorted by bucket width then lo.
    """
    if not model_dir or not os.path.isdir(model_dir):
        return []
    xgb = _import_xgboost()
    models = []
    for fn in os.listdir(model_dir):
        if not (fn.endswith(".json") or fn.endswith(".model")):
            continue
        p = os.path.join(model_dir, fn)
        try:
            lo, hi = _parse_bucket_from_model_path(p)
        except Exception:
            continue
        reg = xgb.XGBRegressor()
        reg.load_model(p)
        models.append((lo, hi, reg, p))
        logger.info(f"Loaded bucket XGBoost model bs{lo}_{hi}: {p}")
    models.sort(key=lambda t: ((t[1] - t[0]), t[0], t[1]))
    return models


def _pick_bucket_model(models, bs: int):
    for lo, hi, reg, p in models:
        if lo <= bs <= hi:
            return lo, hi, reg, p
    return None


def _build_xgb_feature_maxbs_2(reqs: list[FakeRequest], *, max_bs: int) -> np.ndarray:
    """
    Feature shape (max_bs, 2):
    - rows [0..max_bs-1]: if request exists -> [1, past_kv_length] else [0, 0]
    - NOTE: AIC latency is NOT included in features for ratio model.
    """
    if max_bs <= 0:
        raise ValueError("max_bs must be > 0")
    feats = np.zeros((max_bs, 2), dtype=np.float32)
    n = min(len(reqs), max_bs)
    for i in range(n):
        feats[i, 0] = 1.0
        feats[i, 1] = float(reqs[i].past_kv_length)
    return feats


def _xgb_predict_ratio(reqs: list[FakeRequest], xgb_reg, *, max_bs: int) -> float:
    if len(reqs) > max_bs:
        raise ValueError(
            f"batch_size={len(reqs)} > max_bs={max_bs} is not supported by the (max_bs,2) feature spec."
        )
    x = (
        _build_xgb_feature_maxbs_2(reqs, max_bs=max_bs)
        .reshape(-1)
        .astype(np.float32, copy=False)
    )
    pred_ratio = float(xgb_reg.predict(x.reshape(1, -1))[0])
    pred_ratio = max(pred_ratio, 1e-6)
    return pred_ratio


def _pick_generation_attn_key(latency_dict: dict) -> str:
    if not latency_dict:
        raise ValueError("Empty latency_dict")

    exact_candidates = [
        "generation_attn",
        "gen_attn",
        "gen_attention",
        "generation_attention",
        "attn",
    ]
    for k in exact_candidates:
        if k in latency_dict:
            return k

    keys = list(latency_dict.keys())
    gen_attn = [
        k for k in keys if ("attn" in str(k).lower() and "gen" in str(k).lower())
    ]
    if gen_attn:
        return max(gen_attn, key=lambda kk: float(latency_dict.get(kk, 0.0)))

    attn_keys = [k for k in keys if "attn" in str(k).lower()]
    if attn_keys:
        return max(attn_keys, key=lambda kk: float(latency_dict.get(kk, 0.0)))

    raise KeyError(f"Cannot find generation attn key from latency_dict keys={keys}")


def _split_gen_attn_other(latency_dict: dict) -> tuple[str, float, float, float]:
    gen_k = _pick_generation_attn_key(latency_dict)
    gen_ms = float(latency_dict[gen_k])
    total_ms = float(sum(float(v) for v in latency_dict.values()))
    other_ms = float(total_ms - gen_ms)
    return gen_k, gen_ms, other_ms, total_ms


def _jsonable(value):
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if hasattr(value, "value"):
        return _jsonable(value.value)
    return str(value)


def _runtime_config_dict(runtime_config: RuntimeConfig) -> dict:
    return {
        key: _jsonable(value)
        for key, value in vars(runtime_config).items()
        if not key.startswith("_")
    }


def _aic_op_family(op_name: str) -> str:
    name = str(op_name).lower()
    if "moe" in name:
        return "MoE"
    if "mla" in name or "attention" in name or "attn" in name:
        return "MLA/attention"
    if "norm" in name:
        return "Norm"
    if "act" in name:
        return "Activation"
    if (
        "gemm" in name
        or "logits" in name
        or "router" in name
        or "downscale" in name
        or "dense" in name
        or "shared" in name
        or "linear" in name
    ):
        return "GEMM/linear"
    if "embedding" in name or "p2p" in name or "dispatch" in name:
        return "Other"
    return "Other"


def _sum_by_family(latency_dict: dict[str, float]) -> dict[str, float]:
    families: dict[str, float] = {}
    for op_name, latency_ms in latency_dict.items():
        family = _aic_op_family(op_name)
        families[family] = families.get(family, 0.0) + float(latency_ms)
    return families


def _sum_by_family_with_components(
    latency_dict: dict[str, float],
    component_latency_dict: dict[str, dict[str, float]],
) -> dict[str, float]:
    """Preserve explicit component boundaries while conserving op latency."""
    families: dict[str, float] = {}
    for op_name, latency_ms in latency_dict.items():
        op_latency_ms = float(latency_ms)
        components = component_latency_dict.get(op_name)
        component_total_ms = 0.0
        if isinstance(components, dict):
            for family, component_latency_ms in components.items():
                value = float(component_latency_ms)
                component_total_ms += value
                families[str(family)] = families.get(str(family), 0.0) + value
        residual_ms = op_latency_ms - component_total_ms
        if not isinstance(components, dict) or abs(residual_ms) > 1e-9:
            family = _aic_op_family(op_name)
            families[family] = families.get(family, 0.0) + residual_ms
    return families


def _parse_decode_bs_range_from_xgb_model_path(
    xgb_decode_model_path: str,
) -> tuple[int, int]:
    """
    Parse decode batch size range from xgboost model filename.

    Expected patterns (examples):
    - xgb_decode_bs6_32.json  -> (6, 32)
    - .../xgb_decode_bs6-32.model -> (6, 32)
    - .../xgb_decode_bs6to32.json -> (6, 32)

    If not found, returns (-1, -1).
    """
    base = os.path.basename(xgb_decode_model_path)
    m = re.search(r"bs\s*(\d+)\s*[_\-]\s*(\d+)", base, flags=re.IGNORECASE)
    if not m:
        m = re.search(r"bs\s*(\d+)\s*to\s*(\d+)", base, flags=re.IGNORECASE)
    if not m:
        return -1, -1
    lo = int(m.group(1))
    hi = int(m.group(2))
    if lo <= 0 or hi <= 0 or lo > hi:
        return -1, -1
    return lo, hi


def get_perf_model(
    sched_config: SchedulerConfig,
    model: ModelInfo,
    workload_distribution: str = "power_law_1.2",
    strict_workload_distribution: bool = False,
    moe_backend: Optional[str] = None,
    module_kv_cache_data_type: Optional[DataType | str] = None,
) -> models.BaseModel:
    weight_data_type = sched_config.data_type
    if getattr(model, "quant_method", None) == "fp8":
        weight_data_type = DataType.FP8

    if isinstance(module_kv_cache_data_type, str):
        module_kv_cache_data_type = DataType(module_kv_cache_data_type.upper())

    model_config = _build_model_config(
        pp_size=sched_config.pp_size,
        tp_size=sched_config.tp_size,
        moe_tp_size=max(
            1,
            (sched_config.tp_size * sched_config.dp_size)
            // max(1, sched_config.ep_size),
        ),
        moe_ep_size=sched_config.ep_size,
        attention_dp_size=sched_config.dp_size,
        overwrite_num_layers=model.num_hidden_layers
        if model.num_hidden_layers > 0
        else 0,
        gemm_quant_mode=MAP_DTYPE_TO_GEMMQuantMode.get(
            weight_data_type, GEMMQuantMode.bfloat16
        ),
        moe_quant_mode=MAP_DTYPE_TO_MoEQuantMode.get(
            weight_data_type, MoEQuantMode.bfloat16
        ),
        kvcache_quant_mode=MAP_DTYPE_TO_KVCacheQuantMode.get(
            sched_config.kv_cache_data_type, KVCacheQuantMode.bfloat16
        ),
        fmha_quant_mode=MAP_DTYPE_TO_FMHAQuantMode.get(
            sched_config.kv_cache_data_type, FMHAQuantMode.bfloat16
        ),
        comm_quant_mode=MAP_DTYPE_TO_CommQunatMode.get(
            weight_data_type, CommQuantMode.half
        ),
        moe_backend=moe_backend,
        workload_distribution=workload_distribution,
        strict_workload_distribution=strict_workload_distribution,
        attention_backend=sched_config.attention_backend or "fa3",
        mla_module_kvcache_quant_mode=MAP_DTYPE_TO_KVCacheQuantMode.get(
            module_kv_cache_data_type
        )
        if module_kv_cache_data_type is not None
        else None,
    )

    if model.model_type in ["qwen", "qwen2", "qwen3", "llama", "chatglm"]:
        # aiconfigurator.sdk.backends.trtllm_backend._get_memory_usage() requires the SupportedModels.
        SupportedModels.update(
            {
                model.name: [
                    "LLAMA",
                    model.num_hidden_layers,
                    model.num_attention_heads,
                    model.num_key_value_heads,
                    model.head_dim,
                    model.hidden_size,
                    model.intermediate_size,
                    model.vocab_size,
                    model.max_seq_len,
                    0,
                    0,
                    0,
                    None,
                ]
            }
        )
    elif model.model_type in ["deepseek_v3", "kimi_k2"]:
        SupportedModels.update(
            {
                model.name: [
                    "DEEPSEEK",
                    model.num_hidden_layers,
                    model.num_attention_heads,
                    model.num_key_value_heads,
                    model.head_dim,
                    model.hidden_size,
                    model.intermediate_size,
                    model.vocab_size,
                    model.max_seq_len,
                    model.num_experts_per_tok,
                    model.n_routed_experts,
                    model.moe_intermediate_size,
                    None,
                ]
            }
        )
    elif model.model_type in ["qwen3_moe"]:
        SupportedModels.update(
            {
                model.name: [
                    "MOE",
                    model.num_hidden_layers,
                    model.num_attention_heads,
                    model.num_key_value_heads,
                    model.head_dim,
                    model.hidden_size,
                    model.intermediate_size,
                    model.vocab_size,
                    model.max_seq_len,
                    model.num_experts_per_tok,
                    model.n_routed_experts,
                    model.moe_intermediate_size,
                    None,
                ]
            }
        )
    else:
        raise ValueError(f"Unsupported model type: {model.model_type}")
    return models.get_model(
        model_path=model.model_path or model.name,
        model_config=model_config,
        backend_name=sched_config.backend_name,
    )


class AIConfiguratorTimePredictor(InferTimePredictor):
    def __init__(
        self,
        model: ModelInfo,
        hw: AcceleratorInfo,
        config: SchedulerConfig,
        database_path: Optional[str] = None,
        database_mode: DatabaseMode | str = DatabaseMode.SILICON,
        xgb_model_path: Optional[str] = None,
        prefill_scale_factor: float = 1,
        decode_scale_factor: float = 1,
        workload_distribution: str = "power_law_1.2",
        strict_workload_distribution: bool = False,
        moe_backend: Optional[str] = None,
        module_kv_cache_data_type: Optional[DataType | str] = None,
        ignore_oom_sign: bool = False,
    ):
        super().__init__(model, hw, config)

        self.prefill_scale_factor = prefill_scale_factor
        self.decode_scale_factor = decode_scale_factor
        self.ignore_oom_sign = ignore_oom_sign
        self.workload_distribution = workload_distribution
        self.strict_workload_distribution = bool(strict_workload_distribution)
        self.moe_backend = moe_backend
        self.database_path = database_path
        self.database_mode = database_mode
        self._last_breakdown: dict | None = None

        if isinstance(database_mode, str):
            database_mode = self._get_database_mode(database_mode)

        database = get_database(
            system=hw.name,
            backend=config.backend_name,
            version=config.backend_version,
            systems_paths=database_path
            if database_path is not None
            else get_system_config_path(),
        )

        if database is None:
            raise ValueError("Failed to initialize the database.")

        database.set_default_database_mode(database_mode)

        # --- Replace the original function to support more flexible request input. --- #

        if hasattr(database, "_nearest_1d_point_helper"):
            db_nearest_1d_point_helper = database._nearest_1d_point_helper

            def wrapped_nearest_1d_point_helper(
                x: int, values: list[int], inner_only: bool = False
            ):
                # Disable the inner_only by default
                return db_nearest_1d_point_helper(x, values, inner_only)

            database._nearest_1d_point_helper = wrapped_nearest_1d_point_helper
        else:
            try:
                import aiconfigurator.sdk.interpolation as interpolation

                if hasattr(interpolation, "nearest_1d_point_helper"):
                    orig_nearest_1d_point_helper = interpolation.nearest_1d_point_helper

                    def wrapped_nearest_1d_point_helper(
                        x: int, values: list[int], inner_only: bool = False
                    ):
                        return orig_nearest_1d_point_helper(
                            x, values, inner_only=inner_only
                        )

                    interpolation.nearest_1d_point_helper = (
                        wrapped_nearest_1d_point_helper
                    )
            except ImportError:
                pass

        # --- End --- #

        self._session = InferenceSession(
            model=get_perf_model(
                config,
                model,
                workload_distribution=workload_distribution,
                strict_workload_distribution=strict_workload_distribution,
                moe_backend=moe_backend,
                module_kv_cache_data_type=module_kv_cache_data_type,
            ),
            backend=get_backend(self.config.backend_name),
            database=database,
        )

        # Load XGBoost bucket models
        self.xgb_bucket_models = []
        if xgb_model_path is not None:
            self.xgb_bucket_models = _load_bucket_models(xgb_model_path)

    def pop_last_breakdown(self) -> dict | None:
        breakdown = self._last_breakdown
        self._last_breakdown = None
        return breakdown

    def _get_database_mode(self, mode: str) -> DatabaseMode:
        return {
            "SILICON": DatabaseMode.SILICON,
            "HYBRID": DatabaseMode.HYBRID,
            "EMPIRICAL": DatabaseMode.EMPIRICAL,
            "SOL": DatabaseMode.SOL,
            "SOL_FULL": DatabaseMode.SOL_FULL,
        }.get(mode.upper(), DatabaseMode.SILICON)

    def ctx_attn_flops_ratio_with_avg(self, reqs: list[FakeRequest]) -> float:
        if len(reqs) == 1:
            return 1.0
        mean_past = np.mean([req.past_kv_length for req in reqs])
        mean_input = np.mean([req.input_length for req in reqs])
        avg_flops = (mean_past + mean_past + mean_input) * mean_input / 2 * len(reqs)

        actual_flops = 0
        for req in reqs:
            actual_flops += (
                (req.past_kv_length + req.past_kv_length + req.input_length)
                * req.input_length
                / 2
            )

        return actual_flops / avg_flops

    def _record_breakdown(
        self,
        *,
        batch: ScheduleBatch,
        runtime_config: RuntimeConfig,
        static_mode: str,
        latency_dict: dict,
        source_dict: dict | None,
        summary,
        gen_attn_scale: float | None = None,
        xgb_metadata: dict | None = None,
    ) -> None:
        component_getter_name = (
            "get_generation_component_latency_dict"
            if static_mode == "static_gen"
            else "get_context_component_latency_dict"
        )
        component_getter = getattr(summary, component_getter_name, None)
        summary_component_latency_ms = (
            component_getter() if callable(component_getter) else {}
        )
        op_component_latency_ms = {
            str(op_name): {
                str(component): float(component_latency_ms)
                for component, component_latency_ms in components.items()
            }
            for op_name, components in (
                summary_component_latency_ms.items()
                if isinstance(summary_component_latency_ms, dict)
                else ()
            )
            if isinstance(components, dict) and components
        }
        # Backward compatibility for an AIC version that retained component
        # metadata directly on latency values instead of InferenceSummary.
        legacy_component_latency_ms = {
            str(op_name): {
                str(component): float(component_latency_ms)
                for component, component_latency_ms in components.items()
            }
            for op_name, latency_ms in latency_dict.items()
            if isinstance(
                components := getattr(
                    latency_ms,
                    "component_latency_ms",
                    None,
                ),
                dict,
            )
            and components
        }
        for op_name, components in legacy_component_latency_ms.items():
            op_component_latency_ms.setdefault(op_name, components)
        op_latency_ms = {
            str(op_name): float(latency_ms)
            for op_name, latency_ms in latency_dict.items()
        }
        source = {
            str(op_name): _jsonable(src) for op_name, src in (source_dict or {}).items()
        }
        scale_factor = (
            float(self.decode_scale_factor)
            if batch.is_decode()
            else float(self.prefill_scale_factor)
        )
        scaled_op_latency_ms = {
            op_name: latency_ms * scale_factor
            for op_name, latency_ms in op_latency_ms.items()
        }
        scaled_op_component_latency_ms = {
            op_name: {
                component: latency_ms * scale_factor
                for component, latency_ms in components.items()
            }
            for op_name, components in op_component_latency_ms.items()
        }
        unscaled_total_ms = float(sum(op_latency_ms.values()))
        scaled_total_ms = float(sum(scaled_op_latency_ms.values()))
        oom = bool(summary.check_oom())
        signed_scaled_total_ms = (
            -scaled_total_ms if oom and not self.ignore_oom_sign else scaled_total_ms
        )
        self._last_breakdown = {
            "schema": "hisim_aic_op_breakdown.v2",
            "phase": "DECODE" if batch.is_decode() else "EXTEND",
            "static_mode": static_mode,
            "mode": "DECODE" if batch.is_decode() else "EXTEND",
            "runtime_config": _runtime_config_dict(runtime_config),
            "request_info": _jsonable(batch.request_info()),
            "batch_size": int(batch.batch_size),
            "model": {
                "name": getattr(self.model, "name", None),
                "model_type": getattr(self.model, "model_type", None),
                "num_hidden_layers": getattr(self.model, "num_hidden_layers", None),
                "num_experts_per_tok": getattr(self.model, "num_experts_per_tok", None),
                "n_routed_experts": getattr(self.model, "n_routed_experts", None),
            },
            "accelerator": {
                "name": getattr(self.hw, "name", None),
            },
            "aic_config": {
                "database_mode": _jsonable(self.database_mode),
                "database_path": self.database_path,
                "workload_distribution": self.workload_distribution,
                "strict_workload_distribution": self.strict_workload_distribution,
                "moe_backend": self.moe_backend,
                "prefill_scale_factor": float(self.prefill_scale_factor),
                "decode_scale_factor": float(self.decode_scale_factor),
                "ignore_oom_sign": bool(self.ignore_oom_sign),
            },
            "op_latency_ms": op_latency_ms,
            "op_component_latency_ms": op_component_latency_ms,
            "op_source": source,
            "family_latency_ms": _sum_by_family_with_components(
                op_latency_ms,
                op_component_latency_ms,
            ),
            "scaled_op_latency_ms": scaled_op_latency_ms,
            "scaled_op_component_latency_ms": (
                scaled_op_component_latency_ms
            ),
            "scaled_family_latency_ms": _sum_by_family_with_components(
                scaled_op_latency_ms,
                scaled_op_component_latency_ms,
            ),
            "unscaled_total_ms": unscaled_total_ms,
            "scale_factor": scale_factor,
            "scaled_total_ms": scaled_total_ms,
            "signed_scaled_total_ms": signed_scaled_total_ms,
            "final_predicted_latency_s": signed_scaled_total_ms / 1e3,
            "memory": _jsonable(
                summary.get_memory() if hasattr(summary, "get_memory") else {}
            ),
            "oom": oom,
            "kv_cache_oom": bool(
                summary.check_kv_cache_oom()
                if hasattr(summary, "check_kv_cache_oom")
                else False
            ),
        }
        if gen_attn_scale is not None:
            self._last_breakdown["gen_attn_scale"] = float(gen_attn_scale)
        if xgb_metadata is not None:
            self._last_breakdown["xgb"] = _jsonable(xgb_metadata)

    def predict_infer_time(self, batch: ScheduleBatch) -> float:
        self._last_breakdown = None
        infer_time = 0
        if batch.is_decode():
            # Decode: output sequence length (osl) = 2, input sequence length (isl) = mean(past_kv_length)
            isl = int(np.mean([req.past_kv_length for req in batch.reqs]))
            effective_batch_size = resolve_cuda_graph_batch_size(
                batch.batch_size, self.config
            )
            gen_attn_scale = -1
            xgb_metadata = None
            # Try to use XGBoost bucket model
            if len(self.xgb_bucket_models) > 0:
                picked = _pick_bucket_model(self.xgb_bucket_models, batch.batch_size)
                if picked is not None:
                    _lo, _hi, _reg, _p = picked
                    xgb_reg = _reg
                    xgb_max_bs = int(_hi)

                    # If XGBoost is enabled, it predicts the ratio: aic_gen_attn_ms / measured_gen_attn_ms.
                    # To make AIC's generation attention closer to measured, scale it by (1 / pred_ratio).
                    pred_ratio = _xgb_predict_ratio(
                        batch.reqs, xgb_reg, max_bs=xgb_max_bs
                    )
                    gen_attn_scale = 1.0 / pred_ratio
                    xgb_metadata = {
                        "bucket_low": int(_lo),
                        "bucket_high": int(_hi),
                        "model_path": _p,
                        "pred_ratio": float(pred_ratio),
                        "max_bs": int(xgb_max_bs),
                    }

            if gen_attn_scale < 0:
                runtime_config = RuntimeConfig(
                    batch_size=effective_batch_size,
                    isl=isl,
                    osl=2,
                    generation_active_tokens=batch.batch_size,
                    kv_cache_num_tokens=batch.unique_kv_cache_tokens(
                        per_request_extra=2
                    ),
                )
            else:
                runtime_config = RuntimeConfig(
                    batch_size=effective_batch_size,
                    isl=isl,
                    osl=2,
                    generation_active_tokens=batch.batch_size,
                    gen_seq_imbalance_correction_scale=float(gen_attn_scale),
                    kv_cache_num_tokens=batch.unique_kv_cache_tokens(
                        per_request_extra=2
                    ),
                )
            summary = self._session.run_static(runtime_config, mode="static_gen")
            latency_dict = summary.get_generation_latency_dict()
            source_dict = (
                summary.get_generation_source_dict()
                if hasattr(summary, "get_generation_source_dict")
                else {}
            )
            self._record_breakdown(
                batch=batch,
                runtime_config=runtime_config,
                static_mode="static_gen",
                latency_dict=latency_dict,
                source_dict=source_dict,
                summary=summary,
                gen_attn_scale=gen_attn_scale if gen_attn_scale >= 0 else None,
                xgb_metadata=xgb_metadata,
            )
            if self._last_breakdown is not None:
                self._last_breakdown["logical_batch_size"] = int(batch.batch_size)
                self._last_breakdown["effective_batch_size"] = int(effective_batch_size)
                self._last_breakdown["cuda_graph_padding_applied"] = bool(
                    effective_batch_size != batch.batch_size
                )

        else:
            # Prefill: output sequence length (osl) = 1, input sequence length (isl) = mean(past_kv + input), prefix = mean(past_kv)
            mean_past = np.mean([req.past_kv_length for req in batch.reqs])
            mean_input = np.mean([req.input_length for req in batch.reqs])
            isl = int(mean_past + mean_input)
            prefix = int(mean_past)
            runtime_config = RuntimeConfig(
                batch_size=batch.batch_size, isl=isl, prefix=prefix, osl=1
            )

            seq_imbalance_correction_scale = self.ctx_attn_flops_ratio_with_avg(
                batch.reqs
            )
            if seq_imbalance_correction_scale >= 0.4:
                runtime_config = RuntimeConfig(
                    batch_size=batch.batch_size,
                    isl=isl,
                    prefix=prefix,
                    osl=1,
                    seq_imbalance_correction_scale=seq_imbalance_correction_scale,
                )
            else:
                runtime_config = RuntimeConfig(
                    batch_size=batch.batch_size, isl=isl, prefix=prefix, osl=1
                )

            summary = self._session.run_static(runtime_config, mode="static_ctx")
            latency_dict = summary.get_context_latency_dict()
            source_dict = (
                summary.get_context_source_dict()
                if hasattr(summary, "get_context_source_dict")
                else {}
            )
            self._record_breakdown(
                batch=batch,
                runtime_config=runtime_config,
                static_mode="static_ctx",
                latency_dict=latency_dict,
                source_dict=source_dict,
                summary=summary,
            )
        infer_time = sum(latency_dict.values())
        if summary.check_oom():
            logger.warning("Out of memory detected during estimation.")
            if not self.ignore_oom_sign:
                infer_time = -infer_time
        if batch.is_decode():
            infer_time *= self.decode_scale_factor
        else:
            infer_time *= self.prefill_scale_factor
        return infer_time / 1e3
