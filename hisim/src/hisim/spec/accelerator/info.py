from hisim.spec.accelerator.base import AcceleratorInfo


class NVIDIA:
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

    NVIDIA_RTX_PRO_6000_BLACKWELL_SERVER = AcceleratorInfo.from_dict(
        config={
            "name": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
            "device_alias": ["PRO6000", "PRO6000_clos32", "rtx_pro_6000_server"],
            "tflops": {
                "FP4_TENSOR": 1920,
                "FP8_TENSOR": 960,
                "INT8_TENSOR": 960,
                "FP16_TENSOR": 480,
                "BF16_TENSOR": 480,
                "FP32": 120,
            },
            "hbm_capacity_gb": 96,
            "hbm_bandwidth_gb": 1792,
            "inter_node_bandwidth_gb": 0,
            "intra_node_bandwidth_gb": 64,
            "vendor": "NVIDIA",
            "ref": "https://www.nvidia.com/en-us/products/workstations/rtx-pro-6000-blackwell/",
        },
        save_to_registry=True,
    )
