from hisim.spec.accelerator.base import AcceleratorInfo


class NVIDIA:
    NVIDIA_H100_SXM = AcceleratorInfo.from_dict(
        config={
            "name": "NVIDIA H100 SXM",
            "device_alias": ["H100", "h100", "h100_sxm", "H100_SXM"],
            "tflops": {
                "FP8_TENSOR": 1979,
                "INT8_TENSOR": 1979,
                "FP16_TENSOR": 989,
                "BF16_TENSOR": 989,
                "FP32": 67,
            },
            "hbm_capacity_gb": 80,
            "hbm_bandwidth_gb": 3350,
            "inter_node_bandwidth_gb": 64,
            "intra_node_bandwidth_gb": 900,
            "vendor": "NVIDIA",
            "ref": "https://resources.nvidia.com/en-us-tensor-core/nvidia-tensor-core-gpu-datasheet",
        },
        save_to_registry=True,
    )

    NVIDIA_H20 = AcceleratorInfo.from_dict(
        config={
            "name": "NVIDIA H20",
            "device_alias": ["H20", "h20_sxm"],
            "tflops": {
                "FP8_TENSOR": 296,
                "INT8_TENSOR": 296,
                "FP16_TENSOR": 148,
                "BF16_TENSOR": 148,
                "FP32": 74,
            },
            "hbm_capacity_gb": 96,
            "hbm_bandwidth_gb": 4022,
            "inter_node_bandwidth_gb": 64,
            "intra_node_bandwidth_gb": 450,
            "vendor": "NVIDIA",
            "ref": "https://viperatech.com/product/nvidia-hgx-h20",
        },
        save_to_registry=True,
    )
