import hashlib
import json
from collections import Counter
from hisim.dataset.base_dataset import BaseDataset, GenericRequest
from hisim.utils import get_logger

logger = get_logger("hisim")


def shared_prefix_metadata(input_ids: list[int], prefix_len: int) -> dict:
    """Build stable metadata for radix-cache-aware memory estimation."""
    prefix_len = min(max(int(prefix_len or 0), 0), len(input_ids))
    if prefix_len == 0:
        return {"shared_prefix_length": 0, "shared_prefix_id": None}
    digest = hashlib.sha256()
    for token_id in input_ids[:prefix_len]:
        digest.update(str(int(token_id)).encode("ascii"))
        digest.update(b",")
    return {
        "shared_prefix_length": prefix_len,
        "shared_prefix_id": f"sha256:{digest.hexdigest()}",
    }


def explicit_shared_prefix_metadata(row: dict) -> dict | None:
    """Return normalized structural metadata when a row declares it explicitly.

    Presence is intentional: an explicit zero disables the legacy
    ``final_prefix_cache_len`` inference for that request.  A positive length
    may omit the id for compatibility, in which case a content-addressed id is
    derived from the declared prefix tokens.
    """
    has_length = "shared_prefix_length" in row
    has_id = "shared_prefix_id" in row
    if not has_length and not has_id:
        return None
    if not has_length:
        raise ValueError("shared_prefix_id requires an explicit shared_prefix_length")

    try:
        prefix_len = int(row.get("shared_prefix_length", 0) or 0)
    except (TypeError, ValueError) as exc:
        raise ValueError("shared_prefix_length must be an integer") from exc
    if prefix_len < 0:
        raise ValueError("shared_prefix_length must be non-negative")

    input_ids = list(row.get("input_ids") or [])
    if prefix_len > len(input_ids):
        raise ValueError(
            "shared_prefix_length exceeds the number of input_ids: "
            f"{prefix_len} > {len(input_ids)}"
        )
    if prefix_len == 0:
        return {"shared_prefix_length": 0, "shared_prefix_id": None}

    prefix_id = row.get("shared_prefix_id")
    if prefix_id is None or str(prefix_id).strip() == "":
        return shared_prefix_metadata(input_ids, prefix_len)
    return {
        "shared_prefix_length": prefix_len,
        "shared_prefix_id": str(prefix_id),
    }


def infer_shared_prefix_metadata(rows: list[dict]) -> list[dict]:
    """Resolve explicit metadata, falling back to observed-cache inference.

    The request that first materializes a radix prefix may report zero reused
    tokens even though later requests share its token prefix. Use all observed
    positive reuse lengths as candidate trie depths and group by prefix content.
    Explicit structural metadata always wins, including an explicit zero; the
    measured ``final_prefix_cache_len`` field is never used to replace it.
    """
    metadata = [shared_prefix_metadata([], 0) for _ in rows]
    unresolved = set()
    for index, row in enumerate(rows):
        explicit = explicit_shared_prefix_metadata(row)
        if explicit is None:
            unresolved.add(index)
        else:
            metadata[index] = explicit

    candidates = sorted(
        {
            int(row.get("final_prefix_cache_len", 0) or 0)
            for index, row in enumerate(rows)
            if index in unresolved
            if int(row.get("final_prefix_cache_len", 0) or 0) > 0
        },
        reverse=True,
    )
    for prefix_len in candidates:
        by_index = {
            index: shared_prefix_metadata(list(row.get("input_ids") or []), prefix_len)
            for index, row in enumerate(rows)
            if len(row.get("input_ids") or []) >= prefix_len
        }
        counts = Counter(
            item["shared_prefix_id"]
            for item in by_index.values()
            if item["shared_prefix_id"] is not None
        )
        for index, item in by_index.items():
            if index in unresolved and counts[item["shared_prefix_id"]] >= 2:
                metadata[index] = item
                unresolved.discard(index)
    return metadata


class HisimCollectionDataset(BaseDataset):
    def __init__(self, tokenizer, args):
        super().__init__(tokenizer, args)
        self._name = "hisim_collection"
        self.dataset = self._load_dataset(args.filepath)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        if isinstance(index, slice):
            start, stop, step = index.indices(len(self))
            return [self[i] for i in range(start, stop, step)]

        if index >= len(self):
            raise IndexError

        return self.dataset[index]

    def _load_dataset(self, filepath: str) -> list[GenericRequest]:
        raw_data = []
        with open(filepath) as f:
            line = f.readline()
            while line:
                raw_data.append(json.loads(line))
                line = f.readline()

        if len(raw_data) == 0:
            logger.warning(f"Dataset is empty: {filepath}")
            return []

        min_created_ts = float("inf")
        # Adapted with the old version.
        time_field_name = (
            "created_time" if "created_time" in raw_data[0] else "timestamp"
        )
        for req in raw_data:
            min_created_ts = min(min_created_ts, req[time_field_name])

        dataset = []
        prefix_metadata = infer_shared_prefix_metadata(raw_data)
        # align timestamp
        for req_index, req in enumerate(raw_data):
            input_ids = req["input_ids"]
            output_length = req.get("output_length", req.get("requested_output_length"))
            if output_length is None:
                output_length = req.get("actual_output_length")
            if output_length is None and req.get("output_ids") is not None:
                output_length = len(req["output_ids"])
            if output_length is None:
                raise KeyError(
                    "hisim_collection requests must include output_length, "
                    "requested_output_length, actual_output_length, or output_ids"
                )
            custom_params = {
                "created_time": req[time_field_name] - min_created_ts,
            }
            custom_params.update(prefix_metadata[req_index])
            for key in ("queue_start", "queue_end", "finish_time"):
                if req.get(key) is not None:
                    custom_params[key] = req[key] - min_created_ts
            for key in (
                "rid",
                "input_length",
                "output_length",
                "requested_output_length",
                "actual_output_length",
                "final_prefix_cache_len",
            ):
                if req.get(key) is not None:
                    custom_params[key] = req[key]
            replay_req = GenericRequest(
                token_ids=input_ids,
                input_length=int(
                    req.get("input_length", len(input_ids)) or len(input_ids)
                ),
                output_length=int(output_length),
                custom_params=custom_params,
            )
            if req.get("rid") is not None:
                # SGLangBenchmarkRunner forwards rid via getattr(req, "rid", None).
                replay_req.rid = req["rid"]
            dataset.append(replay_req)

        return dataset
