import argparse
import dataclasses
import json
from typing import Optional


def parse_int_list(value: str) -> list[int]:
    return [int(item.strip()) for item in str(value).split(",") if item.strip()]


@dataclasses.dataclass
class AcceleratorConfig:
    name: str = "H20"


@dataclasses.dataclass
class PlatformConfig:
    accelerator: AcceleratorConfig = dataclasses.field(
        default_factory=AcceleratorConfig
    )
    disk_read_bandwidth_gb: float = 4.0
    disk_write_bandwidth_gb: float = 4.0
    memory_read_bandwidth_gb: float = 64.0
    memory_write_bandwidth_gb: float = 64.0


@dataclasses.dataclass
class PredictorConfig:
    name: str = "aiconfigurator"
    database_path: Optional[str] = None
    device_name: Optional[str] = None
    prefill_scale_factor: float = 1.0
    decode_scale_factor: float = 1.0
    module_kv_cache_data_type: Optional[str] = None


@dataclasses.dataclass
class SchedulerConfig:
    tp_size: int = 1
    ep_size: int = 1
    dp_size: int = 1
    data_type: str = "FP16"
    kv_cache_data_type: str = "FP16"
    backend_name: str = "sglang"
    backend_version: Optional[str] = None
    attention_backend: Optional[str] = None
    cuda_graph_enabled: Optional[bool] = None
    cuda_graph_padding_enabled: Optional[bool] = None
    cuda_graph_batch_sizes: Optional[list[int]] = None


@dataclasses.dataclass
class SimulationArgs:
    config_path: Optional[str] = None

    platform: PlatformConfig = dataclasses.field(default_factory=PlatformConfig)
    predictor: PredictorConfig = dataclasses.field(default_factory=PredictorConfig)
    scheduler: SchedulerConfig = dataclasses.field(default_factory=SchedulerConfig)

    def add_cli_args(parser: argparse.ArgumentParser):
        prefix = "sim-"

        parser.add_argument(
            f"--{prefix}config-path",
            dest="sim_config_path",
            type=str,
            default=None,
            help="Path to simulation JSON config (same as HISIM_CONFIG_PATH).",
        )

        parser.add_argument(
            f"--{prefix}accelerator-name",
            dest="sim_accelerator_name",
            type=str,
            default=None,
        )
        parser.add_argument(
            f"--{prefix}disk-read-bandwidth-gb",
            dest="sim_disk_read_bandwidth_gb",
            type=float,
            default=None,
        )
        parser.add_argument(
            f"--{prefix}disk-write-bandwidth-gb",
            dest="sim_disk_write_bandwidth_gb",
            type=float,
            default=None,
        )
        parser.add_argument(
            f"--{prefix}memory-read-bandwidth-gb",
            dest="sim_memory_read_bandwidth_gb",
            type=float,
            default=None,
        )
        parser.add_argument(
            f"--{prefix}memory-write-bandwidth-gb",
            dest="sim_memory_write_bandwidth_gb",
            type=float,
            default=None,
        )

        parser.add_argument(
            f"--{prefix}predictor-name",
            dest="sim_predictor_name",
            type=str,
            default=None,
            choices=["aiconfigurator"],
        )
        parser.add_argument(
            f"--{prefix}database-path", dest="sim_database_path", type=str, default=None
        )
        parser.add_argument(
            f"--{prefix}device-name", dest="sim_device_name", type=str, default=None
        )
        parser.add_argument(
            f"--{prefix}prefill-scale-factor",
            dest="sim_prefill_scale_factor",
            type=float,
            default=None,
        )
        parser.add_argument(
            f"--{prefix}decode-scale-factor",
            dest="sim_decode_scale_factor",
            type=float,
            default=None,
        )
        parser.add_argument(
            f"--{prefix}module-kv-cache-data-type",
            dest="sim_module_kv_cache_data_type",
            type=str,
            default=None,
        )

        parser.add_argument(
            f"--{prefix}tp-size", dest="sim_tp_size", type=int, default=None
        )
        parser.add_argument(
            f"--{prefix}ep-size", dest="sim_ep_size", type=int, default=None
        )
        parser.add_argument(
            f"--{prefix}data-type", dest="sim_data_type", type=str, default=None
        )
        parser.add_argument(
            f"--{prefix}kv-cache-data-type",
            dest="sim_kv_cache_data_type",
            type=str,
            default=None,
        )
        parser.add_argument(
            f"--{prefix}backend-name", dest="sim_backend_name", type=str, default=None
        )
        parser.add_argument(
            f"--{prefix}backend-version",
            dest="sim_backend_version",
            type=str,
            default=None,
        )
        parser.add_argument(
            f"--{prefix}attention-backend",
            dest="sim_attention_backend",
            type=str,
            default=None,
        )
        parser.add_argument(
            f"--{prefix}cuda-graph-enabled",
            dest="sim_cuda_graph_enabled",
            action=argparse.BooleanOptionalAction,
            default=None,
        )
        parser.add_argument(
            f"--{prefix}cuda-graph-padding-enabled",
            dest="sim_cuda_graph_padding_enabled",
            action=argparse.BooleanOptionalAction,
            default=None,
        )
        parser.add_argument(
            f"--{prefix}cuda-graph-batch-sizes",
            dest="sim_cuda_graph_batch_sizes",
            type=parse_int_list,
            default=None,
            help="Comma-separated CUDA Graph capture batch sizes.",
        )

    @staticmethod
    def from_json(path: str) -> "SimulationArgs":
        with open(path, "r", encoding="utf-8") as f:
            cfg = json.load(f)

        platform = cfg.get("platform", {})
        accelerator = platform.get("accelerator", {})
        predictor = cfg.get("predictor", {})
        scheduler = cfg.get("scheduler", {})

        return SimulationArgs(
            config_path=path,
            platform=PlatformConfig(
                accelerator=AcceleratorConfig(name=accelerator.get("name", "H20")),
                disk_read_bandwidth_gb=platform.get("disk_read_bandwidth_gb", 4.0),
                disk_write_bandwidth_gb=platform.get("disk_write_bandwidth_gb", 4.0),
                memory_read_bandwidth_gb=platform.get("memory_read_bandwidth_gb", 64.0),
                memory_write_bandwidth_gb=platform.get(
                    "memory_write_bandwidth_gb", 64.0
                ),
            ),
            predictor=PredictorConfig(
                name=predictor.get("name", "aiconfigurator"),
                database_path=predictor.get("database_path"),
                device_name=predictor.get("device_name"),
                prefill_scale_factor=predictor.get("prefill_scale_factor", 1.0),
                decode_scale_factor=predictor.get("decode_scale_factor", 1.0),
                module_kv_cache_data_type=predictor.get(
                    "module_kv_cache_data_type"
                ),
            ),
            scheduler=SchedulerConfig(
                tp_size=scheduler.get("tp_size", 1),
                ep_size=scheduler.get("ep_size", 1),
                data_type=scheduler.get("data_type", "FP16"),
                kv_cache_data_type=scheduler.get("kv_cache_data_type", "FP16"),
                backend_name=scheduler.get("backend_name", "sglang"),
                backend_version=scheduler.get("backend_version"),
                attention_backend=scheduler.get("attention_backend"),
                cuda_graph_enabled=scheduler.get("cuda_graph_enabled"),
                cuda_graph_padding_enabled=scheduler.get(
                    "cuda_graph_padding_enabled"
                ),
                cuda_graph_batch_sizes=(
                    [
                        int(value)
                        for value in scheduler.get("cuda_graph_batch_sizes", [])
                    ]
                    if scheduler.get("cuda_graph_batch_sizes") is not None
                    else None
                ),
            ),
        )

    def to_dict(self, indent=2, ensure_ascii: bool = False) -> dict:
        data = dataclasses.asdict(self)
        data.pop("config_path", None)
        return data

    @classmethod
    def from_cli_args(cls, ns: argparse.Namespace) -> "SimulationArgs":
        # config_path
        if getattr(ns, "sim_config_path", None) is not None:
            return SimulationArgs.from_json(ns.sim_config_path)

        args = SimulationArgs()

        # platform
        if getattr(ns, "sim_accelerator_name", None) is not None:
            args.platform.accelerator.name = ns.sim_accelerator_name
        for arg, field in [
            ("sim_disk_read_bandwidth_gb", "disk_read_bandwidth_gb"),
            ("sim_disk_write_bandwidth_gb", "disk_write_bandwidth_gb"),
            ("sim_memory_read_bandwidth_gb", "memory_read_bandwidth_gb"),
            ("sim_memory_write_bandwidth_gb", "memory_write_bandwidth_gb"),
        ]:
            v = getattr(ns, arg, None)
            if v is not None:
                setattr(args.platform, field, v)

        # predictor
        if getattr(ns, "sim_predictor_name", None) is not None:
            args.predictor.name = ns.sim_predictor_name
        for arg, field in [
            ("sim_database_path", "database_path"),
            ("sim_device_name", "device_name"),
            ("sim_prefill_scale_factor", "prefill_scale_factor"),
            ("sim_decode_scale_factor", "decode_scale_factor"),
            ("sim_module_kv_cache_data_type", "module_kv_cache_data_type"),
        ]:
            v = getattr(ns, arg, None)
            if v is not None:
                setattr(args.predictor, field, v)

        # scheduler
        for arg, field in [
            ("sim_tp_size", "tp_size"),
            ("sim_ep_size", "ep_size"),
            ("sim_data_type", "data_type"),
            ("sim_kv_cache_data_type", "kv_cache_data_type"),
            ("sim_backend_name", "backend_name"),
            ("sim_backend_version", "backend_version"),
            ("sim_attention_backend", "attention_backend"),
            ("sim_cuda_graph_enabled", "cuda_graph_enabled"),
            ("sim_cuda_graph_padding_enabled", "cuda_graph_padding_enabled"),
            ("sim_cuda_graph_batch_sizes", "cuda_graph_batch_sizes"),
        ]:
            v = getattr(ns, arg, None)
            if v is not None:
                setattr(args.scheduler, field, v)

        return args
