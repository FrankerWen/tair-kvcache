from validate_configured_sweep import replay_decode_shape_mismatches


def test_replay_decode_shape_mismatches_detects_stale_kv_length():
    actual = [
        {
            "batch_index": 7,
            "mode": "DECODE",
            "request_info": [[1, 512], [1, 512]],
        }
    ]
    replay = [
        {
            "batch_index": 7,
            "mode": "DECODE",
            "request_info": [[1, 0], [1, 0]],
        }
    ]

    mismatches = replay_decode_shape_mismatches(actual, replay)

    assert mismatches == [
        {
            "batch_index": 7,
            "expected": [[1, 512], [1, 512]],
            "observed": [[1, 0], [1, 0]],
        }
    ]


def test_replay_decode_shape_mismatches_accepts_normalized_shape():
    actual = [
        {
            "batch_index": 7,
            "mode": "DECODE",
            "request_info": [[1, 512], [1, 512]],
        }
    ]
    replay = [
        {
            "batch_index": 7,
            "mode": "DECODE",
            "request_info": [[1, 512], [1, 512]],
        }
    ]

    assert replay_decode_shape_mismatches(actual, replay) == []


def test_replay_decode_shape_mismatches_ignores_extend_rows():
    actual = [
        {
            "batch_index": 0,
            "mode": "EXTEND",
            "request_info": [[512, 0]],
        }
    ]
    replay = [
        {
            "batch_index": 0,
            "mode": "EXTEND",
            "request_info": [[256, 0]],
        }
    ]

    assert replay_decode_shape_mismatches(actual, replay) == []
