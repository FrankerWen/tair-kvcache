from hisim.dataset.base_dataset import BaseDataset, GenericRequest
import random
from random import randint


class RandomIDsDataset(BaseDataset):
    def __init__(self, tokenizer, args):
        super().__init__(tokenizer, args)
        self._name = "random_ids"

    def __len__(self):
        return self.args.num_prompts

    def _rng(self, index: int):
        if self.args.seed is None:
            return None
        return random.Random(int(self.args.seed) + index)

    def __getitem__(self, index):
        if isinstance(index, slice):
            start, stop, step = index.indices(len(self))
            return [self[i] for i in range(start, stop, step)]

        if index >= len(self):
            raise IndexError

        min_id, max_id = (
            int(self.tokenizer.vocab_size * 0.25),
            int(self.tokenizer.vocab_size * 0.75),
        )

        rng = self._rng(index)
        rand = rng.randint if rng is not None else randint
        input_len = rand(self.args.min_input_len, self.args.max_input_len)
        input_ids = [rand(min_id, max_id) for _ in range(input_len)]

        return GenericRequest(
            token_ids=input_ids,
            input_length=input_len,
            output_length=rand(self.args.min_output_len, self.args.max_output_len),
        )


class RandomDataset(RandomIDsDataset):
    def __init__(self, tokenizer, args):
        super().__init__(tokenizer, args)
        self.cached: list[GenericRequest] = []
        self._name = "random"

    def __len__(self):
        return self.args.num_prompts

    def __getitem__(self, index) -> GenericRequest:
        if isinstance(index, slice):
            reqs = super().__getitem__(index)
            for req in reqs:
                if req.token_ids is not None:
                    req.prompt = self.tokenizer.decode(
                        req.token_ids, skip_special_tokens=True
                    )
                    req.token_ids = None
            return reqs
        else:
            req = super().__getitem__(index)
            if req.token_ids is not None:
                req.prompt = self.tokenizer.decode(
                    req.token_ids, skip_special_tokens=True
                )
                req.token_ids = None
            return req


class IdenticalIDsDataset(BaseDataset):
    """
    A dataset where all requests have the exact same content.

    This is used to simulate scenarios where identical input tokens are used,
    such as benchmarking decoding latency without prefill overhead.
    """

    def __init__(self, tokenizer, args):
        super().__init__(tokenizer, args)
        self._name = "identical_ids"

    def __len__(self):
        return self.args.num_prompts

    def __getitem__(self, index) -> GenericRequest:
        if isinstance(index, slice):
            start, stop, step = index.indices(len(self))
            return [self[i] for i in range(start, stop, step)]

        if index >= len(self):
            raise IndexError

        req_id = int(self.tokenizer.vocab_size * 0.5)  # avoid the special tokens.
        rng = (
            random.Random(int(self.args.seed) + index)
            if self.args.seed is not None
            else None
        )
        rand = rng.randint if rng is not None else randint
        input_len = rand(self.args.min_input_len, self.args.max_input_len)
        input_ids = [req_id] * input_len

        return GenericRequest(
            token_ids=input_ids,
            input_length=input_len,
            output_length=rand(self.args.min_output_len, self.args.max_output_len),
        )
