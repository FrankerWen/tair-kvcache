from hisim.spec.accelerator.base import AcceleratorInfo


class NVIDIA:
    NVIDIA_H100_PCIE = AcceleratorInfo.from_dict(
        config={
            "name": "NVIDIA H100 PCIe",
            "device_alias": ["h100_pcie", "H100_PCIE"],
            "tflops": {
                "FP8_TENSOR": 1513,
                "INT8_TENSOR": 1513,
                "FP16_TENSOR": 756.5,
                "BF16_TENSOR": 756.5,
                "FP32": 51.2,
            },
            "hbm_capacity_gb": 80,
            "hbm_bandwidth_gb": 2000,
            "inter_node_bandwidth_gb": 50,
            "intra_node_bandwidth_gb": 64,
            "vendor": "NVIDIA",
            "ref": "aiconfigurator systems/h100_pcie.yaml",
        },
        save_to_registry=True,
    )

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
