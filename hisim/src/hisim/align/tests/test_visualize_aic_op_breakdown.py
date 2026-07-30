import json

import pytest

from hisim.align.visualize_aic_op_breakdown import (
    aggregate_aic,
    aggregate_rank_collective_skew,
    aggregate_sglang,
    aic_aligned_sglang_family_ms,
    assign_sglang_decode_families,
    decode_moe_overlap_metrics,
    profile_summary_staleness,
    profile_batch_kernel_events,
    sglang_kernel_family,
)


def event(
    name: str,
    stream: int,
    *,
    ts_us: float = 0.0,
    dur_us: float = 1.0,
) -> dict:
    return {
        "name": name,
        "launch_cpu_name": "",
        "stream": stream,
        "ts_us": ts_us,
        "dur_us": dur_us,
        "mid_us": ts_us + dur_us / 2.0,
    }


def test_aic_unfused_allreduce_norm_components_keep_family_boundary():
    aggregated = aggregate_aic(
        [
            {
                "mode": "EXTEND",
                "scaled_op_latency_ms": {
                    "context_allreduce_residual_rmsnorm_1": 9.0,
                },
                "scaled_op_component_latency_ms": {
                    "context_allreduce_residual_rmsnorm_1": {
                        "Communication/reduce": 5.0,
                        "Norm": 4.0,
                    }
                },
            }
        ]
    )

    assert aggregated["stages"]["prefill_sum"]["family_ms"] == {
        "Communication/reduce": 5.0,
        "Norm": 4.0,
    }
    assert aggregated["stages"]["prefill_sum"]["total_ms"] == 9.0


def test_decode_fake_routing_is_grouped_with_moe_collector_boundary():
    events = [
        event("router_gemm_kernel_float_output", 164),
        event("distribution_elementwise_uniform_kernel", 164),
        event("shared_expert_gemm", 13),
        event("deepseek_v3_topk_kernel", 164),
        event("arange_cuda_out", 164),
        event("per_token_group_quant_8bit_kernel", 164),
        event("moe_align_block_size_kernel", 164),
        event("count_and_sort_expert_tokens_kernel", 164),
        event("fused_moe_kernel", 164),
        event("act_and_mul_kernel", 164),
        event("fused_moe_kernel", 164),
        event("triton_per_fused_copy__mul_sum_0", 164),
        event("vectorized_elementwise_add_bfloat16", 13),
        event("RMSNormKernel", 164),
        event("argmax_reduce_kernel", 13),
    ]

    families, base_families = assign_sglang_decode_families(events)

    assert families[0] == "MoE"
    assert families[1] == "MoE"
    assert families[2] == "MoE"
    assert families[3] == "MoE"
    assert families[4] == "MoE"
    assert families[5] == "FP8 quant"
    assert families[6:12] == ["MoE"] * 6
    assert families[12] == "Mem/elem"
    assert families[13] == "Norm"
    assert families[14] == "Sampling/reduce"
    assert base_families[1] == "Mem/elem"
    assert base_families[3] == "Sampling/reduce"


@pytest.mark.parametrize(
    "kernel_name",
    [
        "flashinfer::trtllm_allreduce_fusion::allreduce_fusion_kernel_oneshot_lamport",
        "sglang::cross_device_reduce_2stage<half, 4>",
        "ncclKernel_AllReduce_RING_LL",
        "reduce_scatter_kernel",
        "all_gather_kernel",
    ],
)
def test_tp_collectives_are_not_classified_as_sampling(kernel_name):
    assert sglang_kernel_family(kernel_name) == "Communication/reduce"


def test_token_sampling_reduce_remains_sampling():
    assert sglang_kernel_family("argmax_reduce_kernel") == "Sampling/reduce"


@pytest.mark.parametrize(
    "kernel_name",
    [
        "concat_and_cast_mha_k_kernel",
        "concat_and_cast_mha_k_triton",
        "triton_poi_fused_concat_and_cast_mha_k",
        "concat_mha_k_kernel",
        "concat_mla_k_kernel",
    ],
)
def test_mla_concat_k_is_classified_as_mla_attention(kernel_name):
    assert sglang_kernel_family(kernel_name) == "MLA/attention"


def test_decode_route_window_accepts_generic_router_gemm_kernel_names():
    events = [
        event("nvjet_router_shape_without_semantic_name", 152),
        event("cublasLt_splitKreduce_kernel", 152),
        event("distribution_elementwise_uniform_kernel", 152),
        event("deepseek_v3_topk_kernel", 152),
        event("moe_align_block_size_kernel", 152),
        event("fused_moe_kernel", 152),
        event("triton_per_fused_copy__mul_sum_0", 152),
        event("RMSNormKernel", 152),
    ]

    families, _ = assign_sglang_decode_families(events)

    assert families[:2] == ["GEMM/linear", "MoE"]
    assert families[2:7] == ["MoE"] * 5
    assert families[7] == "Norm"


def test_decode_mla_boundary_includes_q_b_and_pre_post_attention_bmms():
    events = [
        event("deep_gemm::sm90_fp8_gemm_2112x7168", 13),
        event("per_token_group_quant_8bit_kernel", 13),
        event("deep_gemm::sm90_fp8_gemm_24576x1536", 13),
        event("nvjet_tst_pre_bmm", 13),
        event("FlashAttnFwdSm90", 13),
        event("FlashAttnFwdCombine", 13),
        event("nvjet_tst_output_bmm", 13),
        event("per_token_group_quant_8bit_kernel", 13),
        event("deep_gemm::sm90_fp8_gemm_7168x16384", 13),
        event("RMSNormKernel", 13),
    ]

    families, base_families = assign_sglang_decode_families(events)

    assert families[0] == "GEMM/linear"
    assert families[1] == "FP8 quant"
    assert families[2:7] == ["MLA/attention"] * 5
    assert families[7] == "FP8 quant"
    assert families[8] == "MLA/attention"
    assert families[9] == "Norm"
    assert base_families[2] == "GEMM/linear"
    assert base_families[3] == "GEMM/linear"
    assert base_families[6] == "GEMM/linear"
    assert base_families[8] == "GEMM/linear"


def test_decode_moe_overlap_uses_critical_branch_instead_of_kernel_sum():
    events = [
        event("router_gemm_kernel_float_output", 164, ts_us=0.0),
        event("deepseek_v3_topk_kernel", 164, ts_us=1.0),
        event("per_token_group_quant_8bit_kernel", 164, ts_us=2.0),
        event("fused_moe_kernel", 164, ts_us=3.0, dur_us=2.0),
        event("triton_per_fused_copy__mul_sum_0", 164, ts_us=5.0),
        event("per_token_group_quant_8bit_kernel", 13, ts_us=0.5, dur_us=0.5),
        event("shared_expert_gemm", 13, ts_us=1.0, dur_us=2.0),
        event("shared_expert_activation", 13, ts_us=3.0),
        event("RMSNormKernel", 13, ts_us=6.0),
    ]

    families, base_families = assign_sglang_decode_families(events)
    overlap = decode_moe_overlap_metrics(events, families, base_families)

    assert overlap["route_aligned_ms"] == pytest.approx(0.006)
    assert overlap["shared_aligned_ms"] == pytest.approx(0.0035)
    assert overlap["summed_aligned_ms"] == pytest.approx(0.0095)
    assert overlap["critical_aligned_ms"] == pytest.approx(0.006)
    assert overlap["overlap_credit_aligned_ms"] == pytest.approx(0.0035)


def test_moe_fp8_quant_is_folded_only_in_aic_aligned_view():
    aligned = aic_aligned_sglang_family_ms(
        {"MoE": 0.7, "FP8 quant": 0.1},
        {"MoE": 0.08, "Unattributed": 0.02},
    )

    assert aligned["MoE"] == pytest.approx(0.78)
    assert aligned["FP8 quant (unattributed)"] == pytest.approx(0.02)
    assert "FP8 quant" not in aligned


def test_collector_boundary_uses_cuda_launch_correlation_for_graph_tail(tmp_path):
    trace_path = tmp_path / "trace.json"
    trace_path.write_text(
        json.dumps(
            {
                "traceEvents": [
                    {
                        "ph": "X",
                        "cat": "cuda_runtime",
                        "name": "cudaGraphLaunch",
                        "ts": 150.0,
                        "dur": 1.0,
                        "args": {"correlation": 1},
                    },
                    {
                        "ph": "X",
                        "cat": "kernel",
                        "name": "fused_moe_kernel",
                        "ts": 300.0,
                        "dur": 20.0,
                        "args": {"correlation": 1, "stream": 152},
                    },
                    {
                        "ph": "X",
                        "cat": "kernel",
                        "name": "logits_gemm_kernel",
                        "ts": 322.0,
                        "dur": 10.0,
                        "args": {"correlation": 1, "stream": 13},
                    },
                    {
                        "ph": "X",
                        "cat": "kernel",
                        "name": "argmax_reduce_kernel",
                        "ts": 334.0,
                        "dur": 5.0,
                        "args": {"correlation": 1, "stream": 13},
                    },
                    {
                        "ph": "X",
                        "cat": "cuda_runtime",
                        "name": "cudaGraphLaunch",
                        "ts": 250.0,
                        "dur": 1.0,
                        "args": {"correlation": 2},
                    },
                    {
                        "ph": "X",
                        "cat": "kernel",
                        "name": "unrelated_gemm_kernel",
                        "ts": 310.0,
                        "dur": 50.0,
                        "args": {"correlation": 2, "stream": 13},
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    row = {
        "mode": "DECODE",
        "batch_size": 24,
        "profile_trace_file": str(trace_path),
        "cpu_start_profile_us": 100.0,
        "cpu_end_profile_us": 200.0,
        # The legacy primary-stream window intentionally excludes graph tails.
        "gpu_start_profile_us": 300.0,
        "gpu_end_profile_us": 320.0,
    }

    result = aggregate_sglang([row])
    stage = result["stages"]["decode_avg_per_token"]

    assert stage["family_ms"]["GEMM/linear"] == pytest.approx(0.010)
    assert stage["family_ms"]["Sampling/reduce"] == pytest.approx(0.005)
    assert "unrelated_gemm_kernel" not in stage["kernel_ms"]
    assert stage["collector_boundary_source_counts"] == {
        "cuda_launch_correlation": 1
    }
    assert stage["collector_boundary_added_kernel_count"] == 2
    assert stage["collector_boundary_added_kernel_ms"] == pytest.approx(0.015)


def test_decode_collector_fallback_uses_compute_stream_envelope():
    events = [
        event("before_primary_gemm", 13, ts_us=92.0, dur_us=4.0),
        event("primary_moe", 152, ts_us=102.0, dur_us=10.0),
        event("after_primary_argmax", 13, ts_us=125.0, dur_us=4.0),
        event("tiny_control_stream_kernel", 7, ts_us=20.0, dur_us=2.0),
    ]
    row = {
        "gpu_start_profile_us": 100.0,
        "gpu_end_profile_us": 120.0,
        "gpu_streams": [
            {
                "stream_id": "13",
                "gpu_start_profile_us": 90.0,
                "gpu_end_profile_us": 140.0,
                "gpu_kernel_total_s": 0.006,
            },
            {
                "stream_id": "152",
                "gpu_start_profile_us": 100.0,
                "gpu_end_profile_us": 120.0,
                "gpu_kernel_total_s": 0.011,
            },
            {
                "stream_id": "7",
                "gpu_start_profile_us": 10.0,
                "gpu_end_profile_us": 150.0,
                "gpu_kernel_total_s": 0.00001,
            },
        ],
    }

    selected, source = profile_batch_kernel_events(
        events, row, "decode_avg_per_token"
    )

    assert source == "decode_compute_stream_envelope"
    assert [item["name"] for item in selected] == [
        "before_primary_gemm",
        "primary_moe",
        "after_primary_argmax",
    ]


def test_rank_collective_skew_reconstructs_repeated_host_gap(tmp_path):
    batch_name = (
        "hisim_batch_forward|forward_ct=7|batch_id=|batch_index=|"
        "mode=EXTEND|batch_size=1|rid_list_b64json=W10=|"
        "request_info_b64json=W10="
    )

    def write_rank_trace(path, *, rank1: bool):
        if rank1:
            kernels = [
                ("allreduce_fusion_kernel_oneshot_lamport", 1090.0, 20.0, 1),
                ("fused_moe_kernel", 1120.0, 100.0, 2),
                ("allreduce_fusion_kernel_oneshot_lamport", 1490.0, 20.0, 3),
            ]
        else:
            kernels = [
                ("allreduce_fusion_kernel_oneshot_lamport", 1000.0, 110.0, 1),
                ("fused_moe_kernel", 1120.0, 100.0, 2),
                ("allreduce_fusion_kernel_oneshot_lamport", 1300.0, 210.0, 3),
            ]
        trace_events = [
            {
                "ph": "X",
                "cat": "user_annotation",
                "name": batch_name,
                "ts": 100.0,
                "dur": 100.0,
                "args": {},
            }
        ]
        for name, ts_us, dur_us, correlation in kernels:
            trace_events.extend(
                [
                    {
                        "ph": "X",
                        "cat": "cuda_runtime",
                        "name": "cudaLaunchKernel",
                        "ts": 110.0 + correlation,
                        "dur": 1.0,
                        "args": {"correlation": correlation},
                    },
                    {
                        "ph": "X",
                        "cat": "kernel",
                        "name": name,
                        "ts": ts_us,
                        "dur": dur_us,
                        "args": {"correlation": correlation, "stream": 13},
                    },
                ]
            )
        path.write_text(json.dumps({"traceEvents": trace_events}), encoding="utf-8")

    rank0_trace = tmp_path / "profile-TP-0-EP-0.trace.json"
    rank1_trace = tmp_path / "profile-TP-1-EP-1.trace.json"
    write_rank_trace(rank0_trace, rank1=False)
    write_rank_trace(rank1_trace, rank1=True)
    row = {
        "index": 0,
        "profile_batch_order": 0,
        "forward_ct": 7,
        "mode": "EXTEND",
        "profile_rank_summaries": [
            {
                "rank": {"dp": 0, "pp": 0, "tp": 0, "ep": 0},
                "profile_trace_file": str(rank0_trace),
                "cpu_duration_s": 0.0001,
                "gpu_busy_span_s": 0.00051,
                "gpu_kernel_total_s": 0.00042,
            },
            {
                "rank": {"dp": 0, "pp": 0, "tp": 1, "ep": 1},
                "profile_trace_file": str(rank1_trace),
                "cpu_duration_s": 0.0001,
                "gpu_busy_span_s": 0.00042,
                "gpu_kernel_total_s": 0.00014,
            },
        ],
    }

    result = aggregate_rank_collective_skew([row])

    assert result["available"] is True
    assert result["summary"]["dominant_late_rank_label"] == "TP1/EP1"
    assert result["summary"]["dominant_late_fraction"] == pytest.approx(1.0)
    assert result["summary"]["max_arrival_skew_ms"] == pytest.approx(0.190)
    assert result["summary"]["mean_end_spread_ms"] == pytest.approx(0.0)
    attribution = result["stages"]["prefill_sum"]
    assert attribution["selected_collective_kernel_ms"] == pytest.approx(0.320)
    assert attribution["critical_communication_ms"] == pytest.approx(0.040)
    assert attribution["arrival_wait_reclassified_ms"] == pytest.approx(0.280)
    assert attribution["moe_attributed_wait_ms"] == pytest.approx(0.190)
    assert attribution["non_moe_arrival_wait_ms"] == pytest.approx(0.090)
    interval = result["intervals"][0]
    rank1_interval = next(
        item for item in interval["ranks"] if item["rank_label"] == "TP1/EP1"
    )
    assert rank1_interval["wall_gap_ms"] == pytest.approx(0.380)
    assert rank1_interval["kernel_sum_ms"] == pytest.approx(0.100)
    assert rank1_interval["gpu_busy_ms"] == pytest.approx(0.100)
    assert rank1_interval["gpu_uncovered_gap_ms"] == pytest.approx(0.280)


def test_profile_summary_staleness_rejects_old_trace_references(tmp_path):
    actual_dir = tmp_path / "actual"
    profile_dir = actual_dir / "torch_profile"
    profile_dir.mkdir(parents=True)
    current_trace = profile_dir / "current-TP-0.trace.json"
    current_trace.write_text("{}", encoding="utf-8")
    (actual_dir / "torch_profile_manifest.json").write_text(
        json.dumps({"trace_files": [str(current_trace)]}),
        encoding="utf-8",
    )
    stale_rows = [
        {
            "profile_trace_file": str(profile_dir / "old-TP-0.trace.json"),
            "profile_rank_summaries": [],
        }
    ]

    stale, reason = profile_summary_staleness(actual_dir, stale_rows)

    assert stale is True
    assert reason == "profile_summary_references_missing_trace"
