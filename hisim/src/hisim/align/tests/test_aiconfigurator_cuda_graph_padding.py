from types import SimpleNamespace

from hisim.time_predictor.aiconfigurator import resolve_cuda_graph_batch_size


def config(*, enabled=True, padding=True, sizes=None):
    return SimpleNamespace(
        cuda_graph_enabled=enabled,
        cuda_graph_padding_enabled=padding,
        cuda_graph_batch_sizes=sizes or [],
    )


def test_resolves_next_cuda_graph_capture_batch_size():
    sched = config(sizes=[1, 2, 4, 8, 12, 16, 24, 32])

    assert resolve_cuda_graph_batch_size(5, sched) == 8
    assert resolve_cuda_graph_batch_size(19, sched) == 24
    assert resolve_cuda_graph_batch_size(24, sched) == 24


def test_keeps_logical_batch_when_padding_is_disabled_or_out_of_range():
    sizes = [1, 2, 4, 8]

    assert resolve_cuda_graph_batch_size(5, config(enabled=False, sizes=sizes)) == 5
    assert resolve_cuda_graph_batch_size(5, config(padding=False, sizes=sizes)) == 5
    assert resolve_cuda_graph_batch_size(9, config(sizes=sizes)) == 9
