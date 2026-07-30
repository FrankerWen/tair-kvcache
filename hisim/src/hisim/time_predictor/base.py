from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from hisim.simulation.types import SchedulerConfig
from hisim.spec.model import ModelInfo
from hisim.spec.accelerator import AcceleratorInfo
from hisim.utils import get_logger


logger = get_logger("hisim")


def _integer_sequence(value) -> list[int]:
    if value is None:
        return []
    if hasattr(value, "tolist"):
        try:
            value = value.tolist()
        except Exception:
            return []
    if not isinstance(value, (list, tuple)):
        return []
    values = []
    for item in value:
        try:
            values.append(int(item))
        except (TypeError, ValueError):
            return []
    return values


def normalize_decode_request_info(
    request_info: list[list[int]],
    seq_lens_cpu,
) -> list[list[int]]:
    """Use SGLang's physical decode sequence lengths when they are available.

    ``seq_lens_cpu`` includes the token being processed by the current decode
    forward. AIC's ``RuntimeConfig.isl`` is the KV length before that token and
    its generation phase queries ``s=isl+1``, so the normalized past-KV length
    is ``seq_len-1``.

    This matters at the first decode after a later chunked-prefill admission:
    SGLang's request object can still expose empty ``prefix_indices`` and
    ``output_ids`` even though ``seq_lens_cpu`` already contains the full
    prompt. Reusing those stale request fields can otherwise turn a physical
    513-token decode into an AIC query near sequence length 1.
    """

    seq_lens = _integer_sequence(seq_lens_cpu)
    if len(seq_lens) != len(request_info):
        return [list(item) for item in request_info]
    return [[1, max(seq_len - 1, 0)] for seq_len in seq_lens]


def decode_past_kv_lengths(batch, reqs: list) -> list[int]:
    """Return physical pre-token KV lengths for a live SGLang decode batch."""

    seq_lens = _integer_sequence(getattr(batch, "seq_lens_cpu", None))
    if len(seq_lens) == len(reqs):
        return [max(seq_len - 1, 0) for seq_len in seq_lens]

    lengths = []
    for req in reqs:
        prefix_indices = getattr(req, "prefix_indices", None)
        output_ids = getattr(req, "output_ids", None)
        origin_input_ids = getattr(req, "origin_input_ids", None)
        if origin_input_ids is None:
            origin_input_ids = getattr(req, "input_ids", None)
        prefix_len = len(prefix_indices) if prefix_indices is not None else 0
        output_len = len(output_ids) if output_ids is not None else 0
        origin_input_len = (
            len(origin_input_ids) if origin_input_ids is not None else 0
        )
        prior_output_len = max(output_len - 1, 0)
        lengths.append(
            max(
                prefix_len + prior_output_len,
                origin_input_len + prior_output_len,
            )
        )
    return lengths


@dataclass
class FakeRequest:
    input_length: int = 0
    past_kv_length: int = 0
    shared_prefix_length: int = 0
    shared_prefix_id: str | None = None


@dataclass
class ScheduleBatch:
    reqs: list[FakeRequest] = field(default_factory=list)

    def __repr__(self) -> str:
        return f"batch_size={len(self.reqs)},reqs={[(req.input_length, req.past_kv_length) for req in self.reqs]}"

    def __eq__(self, batch: "ScheduleBatch"):
        if self.batch_size != batch.batch_size:
            return False

        req1, req2 = [], []
        for idx in range(self.batch_size):
            req1.append((self.reqs[idx].input_length, self.reqs[idx].past_kv_length))

            req2.append((batch.reqs[idx].input_length, batch.reqs[idx].past_kv_length))

        return sorted(req1) == sorted(req2)

    def request_info(self) -> list[list[int, int]]:
        # The request information organized in the format `(input_len, past_kv_len)`
        return [[req.input_length, req.past_kv_length] for req in self.reqs]

    def unique_kv_cache_tokens(self, *, per_request_extra: int = 0) -> int:
        """Return resident KV tokens after deduplicating known shared prefixes.

        Requests without an explicit prefix identity remain fully independent.
        This keeps the historical conservative estimate for ordinary workloads
        while allowing radix-cache-aware simulations to count each shared prefix
        group once.
        """
        if per_request_extra < 0:
            raise ValueError("per_request_extra must be non-negative")

        unique_tokens = 0
        shared_by_group: dict[str, int] = {}
        for req in self.reqs:
            sequence_tokens = max(int(req.past_kv_length), 0) + per_request_extra
            shared_tokens = min(max(int(req.shared_prefix_length), 0), sequence_tokens)
            if shared_tokens > 0 and req.shared_prefix_id:
                unique_tokens += sequence_tokens - shared_tokens
                group_id = str(req.shared_prefix_id)
                shared_by_group[group_id] = max(
                    shared_by_group.get(group_id, 0), shared_tokens
                )
            else:
                unique_tokens += sequence_tokens
        return unique_tokens + sum(shared_by_group.values())

    @property
    def num_context_tokens(self) -> int:
        return sum(req.input_length for req in self.reqs)

    @property
    def total_past_kv_length(self) -> int:
        return sum(req.past_kv_length for req in self.reqs)

    @property
    def batch_size(self) -> int:
        return len(self.reqs)

    def is_empty(self) -> bool:
        return len(self.reqs) == 0

    def is_prefill(self) -> bool:
        return not self.is_decode()

    def is_decode(self) -> bool:
        for req in self.reqs:
            if req.input_length > 1:
                return False
        return True

    @property
    def num_ctx_requests(self) -> int:
        return self.batch_size if self.is_prefill() else 0

    @property
    def num_gen_requests(self) -> int:
        return self.batch_size if self.is_decode() else 0


class InferTimePredictor(ABC):
    def __init__(
        self,
        model: ModelInfo,
        hw: AcceleratorInfo,
        config: SchedulerConfig,
        *args,
        **kwargs,
    ):
        self.model: ModelInfo = model
        self.hw: AcceleratorInfo = hw
        self.config: SchedulerConfig = config

    @abstractmethod
    def predict_infer_time(self, batch: ScheduleBatch) -> float:
        # Return the inference time in seconds. Return a negative value if an exception occurs (e.g., out of memory).
        pass
