import json

from hisim.spec import ModelInfo, AcceleratorInfo, DataType
from hisim.simulation.types import PlatformConfig, SchedulerConfig
from hisim.simulation.manager import Envs
from hisim.simulation.utils import (
    calc_kv_cache_cell_elems,
    calc_kv_cache_per_layer_elems,
)
from hisim.time_predictor import (
    InferTimePredictor,
    AIConfiguratorTimePredictor,
)
from hisim.utils import get_logger


logger = get_logger()


class ConfigManager:
    _model_info: ModelInfo = None
    _platform_config: PlatformConfig = None
    _scheduler_config: SchedulerConfig = None

    @classmethod
    def set_model_info(cls, model: ModelInfo):
        cls._model_info = model

    @classmethod
    def get_model_info(cls, hf_config: dict | None) -> ModelInfo:
        if hf_config is not None:
            model = ModelInfo.from_config(hf_config)
            if model is None:
                logger.error(
                    f"Failed to initialize model information with configuration: {hf_config}"
                )
        else:
            with open(Envs.config_path()) as f:
                config: dict = json.load(f)
            model = ModelInfo.find_by_model_name(config.get("model", {}).get("name"))

        return model

    @classmethod
    def get_accelerator_info(cls) -> AcceleratorInfo:
        with open(Envs.config_path()) as f:
            config: dict = json.load(f)
        platform_config = config.get("platform", {})
        device_name = platform_config.get("accelerator", {}).get("name")
        hw = AcceleratorInfo.find_by_hw_name(device_name)
        if hw is None:
            logger.error(
                f"Failed to initialize device info with {device_name}. All available devices are: {AcceleratorInfo.list_all_hws().keys()}"
            )
            raise ValueError(f"Failed to initialize device info with {device_name}")
        else:
            logger
        return hw

    @classmethod
    def get_platform_config(cls) -> PlatformConfig:
        if cls._platform_config is None:
            hw = cls.get_accelerator_info()
            with open(Envs.config_path()) as f:
                config: dict = json.load(f)
            platform_config = config.get("platform", {})
            cls._platform_config = PlatformConfig(
                device=hw,
                disk_read_bandwidth_gb=platform_config.get("disk_read_bandwidth_gb"),
                disk_write_bandwidth_gb=platform_config.get("disk_write_bandwidth_gb"),
                memory_read_bandwidth_gb=platform_config.get(
                    "memory_read_bandwidth_gb"
                ),
                memory_write_bandwidth_gb=platform_config.get(
                    "memory_write_bandwidth_gb"
                ),
                num_device_per_node=platform_config.get("num_device_per_node"),
            )

            logger.info(
                f"Platform configuration initialized successfully. {cls._platform_config}"
            )

        return cls._platform_config

    @classmethod
    def set_scheduler_config(cls, config: SchedulerConfig):
        cls._scheduler_config = config

    @classmethod
    def get_kv_cache_bytes(cls) -> int:
        model = cls._model_info
        scheduler_config = cls._scheduler_config
        return (
            calc_kv_cache_cell_elems(
                model, scheduler_config.tp_size, scheduler_config.pp_size
            )
            * scheduler_config.data_type.bytes
        )

    @classmethod
    def get_kv_cache_bytes_per_layer(cls) -> int:
        model = cls._model_info
        scheduler_config = cls._scheduler_config
        return (
            calc_kv_cache_per_layer_elems(
                model, scheduler_config.tp_size, scheduler_config.pp_size
            )
            * scheduler_config.data_type.bytes
        )

    @classmethod
    def get_scheduler_config(
        cls, server_args: dict, backend: str, hf_config: dict | None = None
    ):
        model = ConfigManager.get_model_info(hf_config)

        internal_config = cls._parse_server_args(server_args, backend)

        with open(Envs.config_path()) as f:
            config: dict = json.load(f)
        scheduler_config = config.get("scheduler", {})

        tp_size = scheduler_config.get("tp_size")
        if tp_size is None:
            tp_size = internal_config.tp_size
        ep_size = scheduler_config.get("ep_size")
        if ep_size is None:
            ep_size = internal_config.ep_size
        dp_size = scheduler_config.get("dp_size")
        if dp_size is None:
            dp_size = internal_config.dp_size
        dtype = scheduler_config.get("data_type")
        if dtype is not None:
            dtype = DataType(dtype.upper())
        else:
            dtype = DataType.from_torch_dtype(model.torch_dtype)

        kv_cache_dtype = scheduler_config.get("kv_cache_data_type")
        if kv_cache_dtype is not None:
            kv_cache_dtype = DataType(str(kv_cache_dtype).upper())
        elif internal_config.kv_cache_data_type is not None:
            kv_cache_dtype = internal_config.kv_cache_data_type
        else:
            kv_cache_dtype = dtype

        attention_backend = scheduler_config.get("attention_backend")
        if attention_backend is None:
            attention_backend = internal_config.attention_backend

        cuda_graph_enabled = scheduler_config.get("cuda_graph_enabled")
        if cuda_graph_enabled is None:
            cuda_graph_enabled = internal_config.cuda_graph_enabled
        cuda_graph_padding_enabled = scheduler_config.get(
            "cuda_graph_padding_enabled"
        )
        if cuda_graph_padding_enabled is None:
            cuda_graph_padding_enabled = internal_config.cuda_graph_padding_enabled
        cuda_graph_batch_sizes = scheduler_config.get("cuda_graph_batch_sizes")
        if cuda_graph_batch_sizes is None:
            cuda_graph_batch_sizes = internal_config.cuda_graph_batch_sizes

        sched_config = SchedulerConfig(
            model=model,
            max_prefill_tokens=internal_config.max_prefill_tokens,
            chunked_prefill_size=internal_config.chunked_prefill_size,
            mem_fraction_static=internal_config.mem_fraction_static,
            tp_size=tp_size,
            ep_size=ep_size,
            dp_size=dp_size,
            # TODO: initialize with the runtime data type.
            data_type=dtype,
            kv_cache_data_type=kv_cache_dtype,
            page_size=internal_config.page_size,
            backend_name=backend,
            backend_version=scheduler_config.get("backend_version"),
            attention_backend=attention_backend,
            cuda_graph_enabled=bool(cuda_graph_enabled),
            cuda_graph_padding_enabled=bool(cuda_graph_padding_enabled),
            cuda_graph_batch_sizes=[int(value) for value in cuda_graph_batch_sizes or []],
        )
        return sched_config

    @classmethod
    def _parse_server_args(cls, server_args: dict, backend: str) -> SchedulerConfig:
        if backend == "sglang":
            kv_cache_dtype = str(server_args.get("kv_cache_dtype") or "").lower()
            if kv_cache_dtype in ("", "auto"):
                parsed_kv_cache_dtype = None
            elif kv_cache_dtype in ("bf16", "bfloat16"):
                parsed_kv_cache_dtype = DataType.BF16
            elif kv_cache_dtype.startswith("fp8"):
                parsed_kv_cache_dtype = DataType.FP8
            else:
                parsed_kv_cache_dtype = DataType(kv_cache_dtype.upper())
            return SchedulerConfig(
                model=None,
                tp_size=server_args.get("tp_size", 1),
                ep_size=server_args.get("ep_size", 1),
                dp_size=server_args.get("dp_size", 1),
                max_prefill_tokens=server_args.get("max_prefill_tokens"),
                chunked_prefill_size=server_args.get("chunked_prefill_size"),
                mem_fraction_static=server_args.get("mem_fraction_static"),
                page_size=server_args.get("page_size"),
                kv_cache_data_type=parsed_kv_cache_dtype,
                backend_name="sglang",
                attention_backend=server_args.get("attention_backend"),
                cuda_graph_enabled=not bool(server_args.get("disable_cuda_graph", False)),
                cuda_graph_padding_enabled=(
                    not bool(server_args.get("disable_cuda_graph", False))
                    and not bool(server_args.get("disable_cuda_graph_padding", False))
                ),
                cuda_graph_batch_sizes=[
                    int(value) for value in server_args.get("cuda_graph_bs") or []
                ],
            )
        else:
            raise RuntimeError(f"Unsupported backend[{backend}] server args parser.")

    @classmethod
    def get_inference_time_predictor(
        cls, model: ModelInfo, hw: AcceleratorInfo, sched_config: SchedulerConfig
    ) -> InferTimePredictor:
        with open(Envs.config_path()) as f:
            config: dict = json.load(f)
        predictor_config = config.get("predictor", {})
        if predictor_config.get("name") == "aiconfigurator":
            predictor_model_path = predictor_config.get("model_path")
            if predictor_model_path:
                model.model_path = predictor_model_path
            device_name = predictor_config.get("device_name")
            hw.name = device_name
            database_mode = predictor_config.get("database_mode", "SILICON")
            prefill_scale_factor = predictor_config.get("prefill_scale_factor", 1)
            decode_scale_factor = predictor_config.get("decode_scale_factor", 1)
            xgb_model_path = predictor_config.get("xgb_model_path", None)
            workload_distribution = predictor_config.get(
                "workload_distribution", "power_law_1.2"
            )
            strict_workload_distribution = bool(
                predictor_config.get("strict_workload_distribution", False)
            )
            moe_backend = predictor_config.get("moe_backend", None)
            return AIConfiguratorTimePredictor(
                model,
                hw=hw,
                config=sched_config,
                database_path=predictor_config.get("database_path"),
                database_mode=database_mode,
                prefill_scale_factor=prefill_scale_factor,
                decode_scale_factor=decode_scale_factor,
                xgb_model_path=xgb_model_path,
                workload_distribution=workload_distribution,
                strict_workload_distribution=strict_workload_distribution,
                moe_backend=moe_backend,
                module_kv_cache_data_type=predictor_config.get(
                    "module_kv_cache_data_type"
                ),
                ignore_oom_sign=bool(predictor_config.get("ignore_oom_sign", False)),
            )
        else:
            raise ValueError(f"Unknown predictor name: {predictor_config.get('name')}")
