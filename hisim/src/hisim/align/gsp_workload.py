#!/usr/bin/env python3
"""Canonical strict-token generated-shared-prefix workloads.

The builder mirrors the useful semantics of SGLang's generated-shared-prefix
workload (one independent system prefix per group and one independent question
per request) without performing a text decode/re-tokenize round trip.  The
resulting JSONL is suitable for both real serving and HiSim collection replay.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import tempfile
from pathlib import Path
from typing import Any, Iterable, Sequence

WORKLOAD_SCHEMA = "hisim_gsp_workload.v1"
MANIFEST_SCHEMA = "hisim_gsp_workload_manifest.v1"

DEFAULT_INPUT_LENGTH = 32_768
DEFAULT_OUTPUT_LENGTH = 128
DEFAULT_SHARED_PREFIX_LENGTH = 29_491
DEFAULT_VOCAB_SIZE = 32_000
DEFAULT_SEED = 11
SESSION_PREFIX_WARMUP_RID_PREFIX = "session_prefix_warmup"
SESSION_PREFIX_WARMUP_OUTPUT_LENGTH = 1

ORDER_POLICIES = ("legacy", "blocked", "mixed", "round_robin")
ROW_FIELDS = (
    "rid",
    "group_id",
    "occurrence_id",
    "input_ids",
    "input_length",
    "output_length",
    "shared_prefix_length",
    "shared_prefix_id",
    "dispatch_index",
    "timestamp",
)


def manifest_path_for(workload_path: str | Path) -> Path:
    """Return the default sidecar manifest path for a workload."""

    return Path(workload_path).with_suffix(".manifest.json")


def load_workload(path: str | Path) -> list[dict[str, Any]]:
    """Load a canonical workload JSONL, rejecting non-object rows."""

    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"workload row {line_number} is not a JSON object")
            rows.append(row)
    return rows


def load_manifest(
    workload_path: str | Path, manifest_path: str | Path | None = None
) -> dict[str, Any]:
    """Load a manifest path, or the sidecar associated with a workload path."""

    source_path = Path(workload_path)
    if manifest_path is not None:
        path = Path(manifest_path)
    elif source_path.name.endswith(".manifest.json"):
        path = source_path
    else:
        path = manifest_path_for(source_path)
    with path.open("r", encoding="utf-8") as stream:
        manifest = json.load(stream)
    if not isinstance(manifest, dict):
        raise ValueError(f"manifest is not a JSON object: {path}")
    return manifest


def build_session_prefix_warmup_rows(
    workload_path: str | Path,
) -> list[dict[str, Any]]:
    """Build one excluded prefix-only warmup request per prefix group.

    The measured canonical workload remains byte-for-byte identical across all
    consumers.  Warmup rows are derived from it so that real SGLang and HiSim
    can establish the same RadixCache state before measured requests arrive.
    """

    manifest = load_manifest(workload_path)
    if not bool(manifest.get("session_prefix_prewarm", False)):
        return []

    rows = load_workload(workload_path)
    expected_num_groups = int(manifest.get("num_groups") or 0)
    expected_group_sizes = manifest.get("group_sizes")
    if expected_group_sizes is not None:
        expected_group_sizes = [int(value) for value in expected_group_sizes]
        if len(expected_group_sizes) != expected_num_groups:
            raise ValueError(
                "session prefix prewarm group_sizes length does not match num_groups"
            )
    else:
        expected_prompts_per_group = int(
            manifest.get("prompts_per_group") or 0
        )
        expected_group_sizes = [expected_prompts_per_group] * expected_num_groups
    rows_by_group: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        rows_by_group.setdefault(int(row["group_id"]), []).append(row)
    if expected_num_groups != len(rows_by_group):
        raise ValueError(
            "session prefix prewarm group count mismatch: "
            f"manifest={expected_num_groups}, workload={len(rows_by_group)}"
        )
    observed_group_sizes = [
        len(rows_by_group.get(group_id, []))
        for group_id in range(expected_num_groups)
    ]
    if observed_group_sizes != expected_group_sizes:
        raise ValueError(
            "session prefix prewarm group sizes do not match workload rows: "
            f"manifest={expected_group_sizes}, workload={observed_group_sizes}"
        )

    prefix_ids: set[str] = set()
    warmup_rows: list[dict[str, Any]] = []
    for dispatch_index, (group_id, group_rows) in enumerate(rows_by_group.items()):
        representative = group_rows[0]
        prefix_len = int(representative.get("shared_prefix_length") or 0)
        input_ids = list(representative.get("input_ids") or [])
        prefix_tokens = input_ids[:prefix_len]
        prefix_id = str(representative.get("shared_prefix_id") or "")
        if prefix_len <= 0 or prefix_len > len(input_ids):
            raise ValueError(
                "invalid session prefix length for "
                f"rid={representative.get('rid')}: {prefix_len}"
            )
        for row in group_rows:
            row_input_ids = list(row.get("input_ids") or [])
            if int(row.get("shared_prefix_length") or 0) != prefix_len:
                raise ValueError(
                    f"session prefix length differs within group {group_id}"
                )
            if str(row.get("shared_prefix_id") or "") != prefix_id:
                raise ValueError(f"session prefix id differs within group {group_id}")
            if row_input_ids[:prefix_len] != prefix_tokens:
                raise ValueError(
                    f"session prefix tokens differ within group {group_id}"
                )
        if not prefix_id or prefix_id in prefix_ids:
            raise ValueError(
                "session prefix prewarm requires a distinct non-empty prefix id "
                f"per group: group_id={group_id}"
            )
        prefix_ids.add(prefix_id)
        warmup_rows.append(
            {
                "rid": (
                    f"{SESSION_PREFIX_WARMUP_RID_PREFIX}_"
                    f"{representative['rid']}"
                ),
                "group_id": group_id,
                "occurrence_id": -1,
                "input_ids": prefix_tokens,
                "input_length": prefix_len,
                "output_length": SESSION_PREFIX_WARMUP_OUTPUT_LENGTH,
                "shared_prefix_length": 0,
                "shared_prefix_id": None,
                "dispatch_index": dispatch_index,
                "timestamp": 0.0,
            }
        )
    return warmup_rows


def build_session_prefix_warmup_payload(
    workload_path: str | Path, *, stream: bool
) -> dict[str, Any] | None:
    """Return the deterministic prefix-only batched /generate payload."""

    rows = build_session_prefix_warmup_rows(workload_path)
    if not rows:
        return None
    return {
        "input_ids": [list(row["input_ids"]) for row in rows],
        "rid": [str(row["rid"]) for row in rows],
        "sampling_params": {
            "temperature": 0.0,
            "max_new_tokens": SESSION_PREFIX_WARMUP_OUTPUT_LENGTH,
            "ignore_eos": True,
        },
        "stream": bool(stream),
    }


def compute_workload_sha256(path: str | Path) -> str:
    """Hash the exact bytes consumed by workload readers."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _hash_json(value: Any) -> str:
    return hashlib.sha256(_canonical_json_bytes(value)).hexdigest()


def _derived_seed(content_seed: int, component: str, *indices: int) -> int:
    identity = ":".join(
        [str(content_seed), component, *(str(item) for item in indices)]
    )
    return int.from_bytes(hashlib.sha256(identity.encode("ascii")).digest(), "big")


def _marker(content_seed: int, component: str, index: int, max_token_id: int) -> int:
    offset = _derived_seed(content_seed, component) % max_token_id
    return 1 + ((offset + index) % max_token_id)


def _token_sequence(
    *,
    content_seed: int,
    component: str,
    indices: tuple[int, ...],
    length: int,
    marker: int,
    max_token_id: int,
) -> list[int]:
    if length == 0:
        return []
    rng = random.Random(_derived_seed(content_seed, component, *indices))
    return [marker, *(rng.randint(1, max_token_id) for _ in range(length - 1))]


def _shared_prefix_id(input_ids: Sequence[int]) -> str | None:
    if not input_ids:
        return None
    digest = hashlib.sha256()
    for token_id in input_ids:
        digest.update(str(int(token_id)).encode("ascii"))
        digest.update(b",")
    return f"sha256:{digest.hexdigest()}"


def _resolve_group_sizes(
    *,
    num_groups: int,
    prompts_per_group: int,
    num_prompts: int | None,
) -> list[int]:
    if num_groups <= 0:
        raise ValueError("num_groups must be > 0")
    if prompts_per_group <= 0:
        raise ValueError("prompts_per_group must be > 0")
    if num_prompts is None:
        num_prompts = num_groups * prompts_per_group
    if num_prompts < num_groups:
        raise ValueError("num_prompts must be >= num_groups")
    if num_prompts > num_groups * prompts_per_group:
        raise ValueError(
            "num_prompts exceeds num_groups * prompts_per_group capacity"
        )

    base, remainder = divmod(num_prompts, num_groups)
    group_sizes = [
        base + (1 if group_id < remainder else 0)
        for group_id in range(num_groups)
    ]
    if max(group_sizes) != prompts_per_group:
        raise ValueError(
            "prompts_per_group must equal ceil(num_prompts / num_groups)"
        )
    return group_sizes


def _validate_config(
    *,
    order_policy: str,
    group_sizes: Sequence[int],
    request_rate: float,
    input_length: int,
    output_length: int,
    shared_prefix_length: int,
    vocab_size: int,
    rid_prefix: str,
) -> None:
    if order_policy not in ORDER_POLICIES:
        raise ValueError(
            f"order_policy must be one of {ORDER_POLICIES}, got {order_policy!r}"
        )
    num_groups = len(group_sizes)
    num_prompts = sum(group_sizes)
    if order_policy == "legacy" and num_groups != 1:
        raise ValueError("legacy order_policy requires num_groups=1")
    if order_policy in ("mixed", "round_robin") and num_prompts > 1 and num_groups < 2:
        raise ValueError(
            f"{order_policy} order_policy requires num_groups>=2 "
            "when there is more than one request"
        )
    if input_length <= 0:
        raise ValueError("input_length must be > 0")
    if output_length < 0:
        raise ValueError("output_length must be >= 0")
    if not 0 <= shared_prefix_length <= input_length:
        raise ValueError("shared_prefix_length must be in [0, input_length]")
    if num_groups > 1 and shared_prefix_length == 0:
        raise ValueError("multiple groups require a non-empty shared prefix")
    unique_suffix_length = input_length - shared_prefix_length
    if num_prompts > 1 and unique_suffix_length == 0:
        raise ValueError("multiple requests require a non-empty unique suffix")
    if vocab_size < 2:
        raise ValueError("vocab_size must be >= 2")
    max_token_id = vocab_size - 1
    if num_groups > max_token_id:
        raise ValueError(
            "num_groups exceeds the token space available for distinct prefix markers"
        )
    if num_prompts > max_token_id:
        raise ValueError(
            "num_prompts exceeds the token space available for distinct suffix markers"
        )
    if not rid_prefix or any(char.isspace() for char in rid_prefix):
        raise ValueError("rid_prefix must be non-empty and contain no whitespace")
    if math.isnan(request_rate) or request_rate <= 0:
        raise ValueError("request_rate must be > 0 or inf")


def _content_rows(
    *,
    group_sizes: Sequence[int],
    input_length: int,
    output_length: int,
    shared_prefix_length: int,
    content_seed: int,
    vocab_size: int,
    rid_prefix: str,
) -> list[dict[str, Any]]:
    max_token_id = vocab_size - 1
    suffix_length = input_length - shared_prefix_length
    prefixes: list[list[int]] = []
    prefix_ids: list[str | None] = []
    num_groups = len(group_sizes)
    for group_id in range(num_groups):
        prefix = _token_sequence(
            content_seed=content_seed,
            component="prefix",
            indices=(group_id,),
            length=shared_prefix_length,
            marker=_marker(content_seed, "prefix-marker", group_id, max_token_id),
            max_token_id=max_token_id,
        )
        prefixes.append(prefix)
        prefix_ids.append(_shared_prefix_id(prefix))

    rows: list[dict[str, Any]] = []
    for group_id, group_size in enumerate(group_sizes):
        for occurrence_id in range(group_size):
            request_index = len(rows)
            suffix = _token_sequence(
                content_seed=content_seed,
                component="suffix",
                indices=(group_id, occurrence_id),
                length=suffix_length,
                marker=_marker(
                    content_seed, "suffix-marker", request_index, max_token_id
                ),
                max_token_id=max_token_id,
            )
            rows.append(
                {
                    "rid": (f"{rid_prefix}_g{group_id:04d}_o{occurrence_id:04d}"),
                    "group_id": group_id,
                    "occurrence_id": occurrence_id,
                    "input_ids": prefixes[group_id] + suffix,
                    "input_length": input_length,
                    "output_length": output_length,
                    "shared_prefix_length": shared_prefix_length,
                    "shared_prefix_id": prefix_ids[group_id],
                }
            )
    return rows


def _dispatch_identities(
    *,
    order_policy: str,
    group_sizes: Sequence[int],
    order_seed: int,
) -> list[tuple[int, int]]:
    num_groups = len(group_sizes)
    if order_policy in ("legacy", "blocked"):
        return [
            (group_id, occurrence_id)
            for group_id, group_size in enumerate(group_sizes)
            for occurrence_id in range(group_size)
        ]

    if order_policy == "round_robin":
        return [
            (group_id, occurrence_id)
            for occurrence_id in range(max(group_sizes))
            for group_id, group_size in enumerate(group_sizes)
            if occurrence_id < group_size
        ]

    rng = random.Random(order_seed)
    dispatch: list[tuple[int, int]] = []
    previous_group: int | None = None
    for occurrence_id in range(max(group_sizes)):
        round_groups = [
            group_id
            for group_id, group_size in enumerate(group_sizes)
            if occurrence_id < group_size
        ]
        rng.shuffle(round_groups)
        if (
            len(round_groups) > 1
            and previous_group is not None
            and round_groups[0] == previous_group
        ):
            swap_index = next(
                index
                for index, group_id in enumerate(round_groups[1:], start=1)
                if group_id != previous_group
            )
            round_groups[0], round_groups[swap_index] = (
                round_groups[swap_index],
                round_groups[0],
            )
        dispatch.extend((group_id, occurrence_id) for group_id in round_groups)
        previous_group = round_groups[-1]
    return dispatch


def _unit_arrival_gaps(num_prompts: int, arrival_seed: int) -> list[float]:
    rng = random.Random(arrival_seed)
    return [rng.expovariate(1.0) for _ in range(max(num_prompts - 1, 0))]


def _arrival_timestamps(unit_gaps: Sequence[float], request_rate: float) -> list[float]:
    timestamps = [0.0]
    if math.isinf(request_rate):
        return timestamps * (len(unit_gaps) + 1)
    current = 0.0
    for gap in unit_gaps:
        current += gap / request_rate
        timestamps.append(current)
    return timestamps


def _hash_content(rows: Iterable[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for row in rows:
        content_row = {key: row[key] for key in ROW_FIELDS[:8]}
        digest.update(_canonical_json_bytes(content_row))
        digest.update(b"\n")
    return digest.hexdigest()


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def materialize_workload(
    workload_path: str | Path,
    *,
    order_policy: str,
    num_groups: int,
    prompts_per_group: int,
    num_prompts: int | None = None,
    content_seed: int = DEFAULT_SEED,
    order_seed: int = DEFAULT_SEED,
    arrival_seed: int = DEFAULT_SEED,
    request_rate: float = float("inf"),
    input_length: int = DEFAULT_INPUT_LENGTH,
    output_length: int = DEFAULT_OUTPUT_LENGTH,
    shared_prefix_length: int = DEFAULT_SHARED_PREFIX_LENGTH,
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    rid_prefix: str = "gsp",
    manifest_path: str | Path | None = None,
    session_prefix_prewarm: bool = False,
) -> dict[str, Any]:
    """Build a canonical GSP JSONL and return its sidecar manifest.

    For finite ``request_rate``, one deterministic Exp(1) gap sequence is
    divided by the rate.  Thus different RPS points can share the same
    ``arrival_base_sha256`` while changing only the time scale.
    """

    workload_path = Path(workload_path)
    resolved_manifest_path = (
        Path(manifest_path)
        if manifest_path is not None
        else manifest_path_for(workload_path)
    )
    if workload_path.resolve() == resolved_manifest_path.resolve():
        raise ValueError("workload_path and manifest_path must be different")

    request_rate = float(request_rate)
    group_sizes = _resolve_group_sizes(
        num_groups=num_groups,
        prompts_per_group=prompts_per_group,
        num_prompts=num_prompts,
    )
    _validate_config(
        order_policy=order_policy,
        group_sizes=group_sizes,
        request_rate=request_rate,
        input_length=input_length,
        output_length=output_length,
        shared_prefix_length=shared_prefix_length,
        vocab_size=vocab_size,
        rid_prefix=rid_prefix,
    )
    content_rows = _content_rows(
        group_sizes=group_sizes,
        input_length=input_length,
        output_length=output_length,
        shared_prefix_length=shared_prefix_length,
        content_seed=content_seed,
        vocab_size=vocab_size,
        rid_prefix=rid_prefix,
    )
    rows_by_identity = {
        (row["group_id"], row["occurrence_id"]): row for row in content_rows
    }
    dispatch = _dispatch_identities(
        order_policy=order_policy,
        group_sizes=group_sizes,
        order_seed=order_seed,
    )
    unit_gaps = _unit_arrival_gaps(len(content_rows), arrival_seed)
    timestamps = _arrival_timestamps(unit_gaps, request_rate)

    dispatched_rows: list[dict[str, Any]] = []
    for dispatch_index, (identity, timestamp) in enumerate(zip(dispatch, timestamps)):
        row = dict(rows_by_identity[identity])
        row["dispatch_index"] = dispatch_index
        row["timestamp"] = timestamp
        dispatched_rows.append(row)

    workload_bytes = b"".join(
        _canonical_json_bytes(row) + b"\n" for row in dispatched_rows
    )
    workload_sha256 = hashlib.sha256(workload_bytes).hexdigest()
    content_sha256 = _hash_content(content_rows)
    arrival_base_sha256 = _hash_json(unit_gaps)
    suffix_length = input_length - shared_prefix_length
    num_prompts = len(content_rows)
    request_rate_value: float | str = (
        "inf" if math.isinf(request_rate) else request_rate
    )

    manifest: dict[str, Any] = {
        "schema": MANIFEST_SCHEMA,
        "workload_schema": WORKLOAD_SCHEMA,
        "workload_path": str(workload_path),
        "manifest_path": str(resolved_manifest_path),
        "shape": {
            "input_length": input_length,
            "output_length": output_length,
            "shared_prefix_length": shared_prefix_length,
            "unique_suffix_length": suffix_length,
        },
        "G": num_groups,
        "K": prompts_per_group,
        "N": num_prompts,
        "num_groups": num_groups,
        "prompts_per_group": prompts_per_group,
        "group_sizes": group_sizes,
        "min_prompts_per_group": min(group_sizes),
        "max_prompts_per_group": max(group_sizes),
        "uniform_prompts_per_group": len(set(group_sizes)) == 1,
        "independent_prefix_ratio": num_groups / num_prompts,
        "num_prompts": num_prompts,
        "input_length": input_length,
        "output_length": output_length,
        "shared_prefix_length": shared_prefix_length,
        "unique_suffix_length": suffix_length,
        "prompt_unique_kv_tokens": (
            num_groups * shared_prefix_length + num_prompts * suffix_length
        ),
        "estimated_total_kv_tokens": (
            num_groups * shared_prefix_length
            + num_prompts * suffix_length
            + num_prompts * output_length
        ),
        "content_seed": content_seed,
        "order_seed": order_seed,
        "arrival_seed": arrival_seed,
        "order_policy": order_policy,
        "request_rate": request_rate_value,
        "timestamp_unit": "s",
        "vocab_size": vocab_size,
        "rid_prefix": rid_prefix,
        "session_prefix_prewarm": bool(session_prefix_prewarm),
        "session_prefix_warmup_request_count": (
            num_groups if session_prefix_prewarm else 0
        ),
        "session_prefix_warmup_kv_tokens": (
            num_groups
            * (shared_prefix_length + SESSION_PREFIX_WARMUP_OUTPUT_LENGTH)
            if session_prefix_prewarm
            else 0
        ),
        "session_prefix_warmup_output_length": (
            SESSION_PREFIX_WARMUP_OUTPUT_LENGTH if session_prefix_prewarm else 0
        ),
        "content_hash": content_sha256,
        "content_sha256": content_sha256,
        "arrival_base_hash": arrival_base_sha256,
        "arrival_base_sha256": arrival_base_sha256,
        "workload_sha256": workload_sha256,
    }

    _atomic_write_bytes(workload_path, workload_bytes)
    manifest_bytes = (
        json.dumps(
            manifest, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False
        ).encode("utf-8")
        + b"\n"
    )
    _atomic_write_bytes(resolved_manifest_path, manifest_bytes)
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a canonical strict-token generated-shared-prefix workload."
    )
    parser.add_argument("--workload-path", type=Path, required=True)
    parser.add_argument("--manifest-path", type=Path)
    parser.add_argument("--order-policy", choices=ORDER_POLICIES, required=True)
    parser.add_argument("--num-groups", type=int, required=True)
    parser.add_argument("--prompts-per-group", type=int, required=True)
    parser.add_argument("--num-prompts", type=int)
    parser.add_argument("--content-seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--order-seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--arrival-seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--request-rate", type=float, default=float("inf"))
    parser.add_argument("--input-length", type=int, default=DEFAULT_INPUT_LENGTH)
    parser.add_argument("--output-length", type=int, default=DEFAULT_OUTPUT_LENGTH)
    parser.add_argument(
        "--shared-prefix-length", type=int, default=DEFAULT_SHARED_PREFIX_LENGTH
    )
    parser.add_argument("--vocab-size", type=int, default=DEFAULT_VOCAB_SIZE)
    parser.add_argument("--rid-prefix", default="gsp")
    parser.add_argument("--session-prefix-prewarm", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    manifest = materialize_workload(
        args.workload_path,
        manifest_path=args.manifest_path,
        order_policy=args.order_policy,
        num_groups=args.num_groups,
        prompts_per_group=args.prompts_per_group,
        num_prompts=args.num_prompts,
        content_seed=args.content_seed,
        order_seed=args.order_seed,
        arrival_seed=args.arrival_seed,
        request_rate=args.request_rate,
        input_length=args.input_length,
        output_length=args.output_length,
        shared_prefix_length=args.shared_prefix_length,
        vocab_size=args.vocab_size,
        rid_prefix=args.rid_prefix,
        session_prefix_prewarm=args.session_prefix_prewarm,
    )
    print(json.dumps(manifest, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
