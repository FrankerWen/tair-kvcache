from types import SimpleNamespace

from hisim.simulation.sglang import sglang_bench


def test_cpu_minimal_replay_uses_single_rank_scheduler_shell(monkeypatch):
    monkeypatch.setattr(sglang_bench, "_minimal_replay_enabled", lambda: True)
    monkeypatch.setattr(
        sglang_bench,
        "_replay_overlap_configured",
        lambda: False,
    )
    server_args = SimpleNamespace(
        device="cpu",
        tp_size=8,
        ep_size=8,
        dp_size=1,
        moe_a2a_backend="none",
        attention_backend="fa3",
        disable_cuda_graph=False,
        disable_overlap_schedule=False,
        max_total_tokens=816792,
        chunked_prefill_size=8192,
    )

    sglang_bench._normalize_minimal_replay_args(server_args)

    assert server_args.tp_size == 1
    assert server_args.ep_size == 1
    assert server_args.dp_size == 1
    assert server_args.disable_cuda_graph is True
    assert server_args.attention_backend == "torch_native"
    assert server_args.max_total_tokens == 816792
    assert server_args.chunked_prefill_size == 8192
