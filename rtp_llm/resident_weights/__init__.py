"""Out-of-process resident weights and Host-RAM checkpoint shard cache.

Exports resident-weight APIs lazily (PEP 562) so pure-stdlib entrypoints such as
``python -m rtp_llm.resident_weights.ckpt_store`` never pull ``torch`` or CUDA.
"""

import importlib
from typing import Any

_WEIGHTS_EXPORTS = frozenset(
    {
        "ResidentWeights",
        "RestoredTensor",
        "WeightDict",
        "checkpoint_digest",
        "prepare_host_for_cuda",
        "resident_init_scalar",
        "resident_init_tensors",
        "resident_weights_of",
        "retain_host_file",
        "should_consume_loaded",
        "uses_resident_weights",
        "writable_view",
    }
)

__all__ = ["GLOBAL_SCOPE", *sorted(_WEIGHTS_EXPORTS)]


def __getattr__(name: str) -> Any:
    if name == "GLOBAL_SCOPE":
        val = importlib.import_module("rtp_llm.resident_weights.store").GLOBAL_SCOPE
    elif name in _WEIGHTS_EXPORTS:
        val = getattr(importlib.import_module("rtp_llm.resident_weights.weights"), name)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = val
    return val
