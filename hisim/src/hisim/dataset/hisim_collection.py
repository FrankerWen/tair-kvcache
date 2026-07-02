import json
from hisim.dataset.base_dataset import BaseDataset, GenericRequest
from hisim.utils import get_logger


logger = get_logger("hisim")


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
        # align timestamp
        for req in raw_data:
            input_ids = req["input_ids"]
            output_length = req.get(
                "output_length", req.get("requested_output_length")
            )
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
