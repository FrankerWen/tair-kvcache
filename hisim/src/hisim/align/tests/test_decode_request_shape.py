from types import SimpleNamespace

from hisim.align.compare_traces import normalize_actual_batches
from hisim.align.hisim_sglang_compare.event_log import batch_summary
from hisim.align.hisim_sglang_compare.trace_replay_predictor import (
    actual_forward_batches,
)
from hisim.time_predictor.base import (
    decode_past_kv_lengths,
    normalize_decode_request_info,
)


class _Mode:
    name = "DECODE"


def _req(rid: str, *, prefix_len: int, output_len: int):
    return SimpleNamespace(
        rid=rid,
        prefix_indices=[0] * prefix_len,
        output_ids=[0] * output_len,
        origin_input_ids=[0] * 512,
        cached_tokens=0,
        req_pool_idx=0,
    )


def test_decode_shape_uses_seq_lens_for_late_prefill_admission():
    reqs = [
        *[_req(f"old-{index}", prefix_len=512, output_len=1) for index in range(16)],
        *[_req(f"new-{index}", prefix_len=0, output_len=0) for index in range(8)],
    ]
    batch = SimpleNamespace(reqs=reqs, seq_lens_cpu=[513] * 24)

    assert decode_past_kv_lengths(batch, reqs) == [512] * 24
    assert normalize_decode_request_info(
        [[1, 513]] * 16 + [[1, 0]] * 8,
        [513] * 24,
    ) == [[1, 512]] * 24


def test_batch_summary_exports_physical_decode_shape():
    reqs = [
        _req("old", prefix_len=512, output_len=1),
        _req("new", prefix_len=0, output_len=0),
    ]
    batch = SimpleNamespace(
        forward_mode=_Mode(),
        reqs=reqs,
        seq_lens_cpu=[513, 513],
        extend_num_tokens=2,
    )

    summary = batch_summary(batch)

    assert summary["request_info"] == [[1, 512], [1, 512]]
    assert [request["past_kv_length"] for request in summary["requests"]] == [
        512,
        512,
    ]
    assert (
        summary["request_info_source"]
        == "seq_lens_cpu_minus_current_decode_token"
    )


def test_actual_forward_batches_normalizes_existing_trace_rows():
    requests = [
        {
            "rid": "old",
            "input_length": 1,
            "past_kv_length": 513,
        },
        {
            "rid": "new",
            "input_length": 1,
            "past_kv_length": 0,
        },
    ]
    events = [
        {
            "event": "batch_forward",
            "phase": "end",
            "batch_id": 1,
            "mode": "DECODE",
            "rank": {"tp": 0, "dp": 0, "pp": 0},
            "rid_list": ["old", "new"],
            "request_info": [[1, 513], [1, 0]],
            "requests": requests,
            "seq_lens_cpu": [513, 513],
            "start_ts": 1.0,
        }
    ]

    rows = actual_forward_batches(events)

    assert rows[0]["request_info"] == [[1, 512], [1, 512]]
    assert rows[0]["request_info_raw"] == [[1, 513], [1, 0]]
    assert [request["past_kv_length"] for request in rows[0]["requests"]] == [
        512,
        512,
    ]


def test_compare_actual_batches_normalizes_existing_trace_rows(tmp_path):
    actual_dir = tmp_path / "actual"
    actual_dir.mkdir()
    (actual_dir / "events.jsonl").write_text(
        """
{"event":"batch_forward","phase":"end","batch_id":1,"batch_index":0,"mode":"DECODE","rank":{"tp":0,"dp":0,"pp":0},"rid_list":["old","new"],"request_info":[[1,513],[1,0]],"requests":[{"rid":"old","input_length":1,"past_kv_length":513},{"rid":"new","input_length":1,"past_kv_length":0}],"seq_lens_cpu":[513,513],"start_ts":1.0,"end_ts":1.01,"duration_s":0.01}
""".lstrip(),
        encoding="utf-8",
    )
    (actual_dir / "requests.jsonl").write_text(
        """
{"rid":"old"}
{"rid":"new"}
""".lstrip(),
        encoding="utf-8",
    )

    rows = normalize_actual_batches(actual_dir)

    assert rows[0]["request_info"] == [[1, 512], [1, 512]]
    assert rows[0]["raw"]["request_info_raw"] == [[1, 513], [1, 0]]
    assert [
        request["past_kv_length"] for request in rows[0]["raw"]["requests"]
    ] == [512, 512]
