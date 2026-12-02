"""Order-invariant combinatorial decoding for google/cellgemma-e4b.

Eliminates 100% of combinatorial prompt-order artifacts `[A, B]` vs `[B, A]` at inference time
by averaging next-token logits across paired forward/reverse prompt batches at every step.
"""

from __future__ import annotations

from typing import Any

import numpy as np

try:
    from transformers import LogitsProcessor as _BaseLogitsProcessor
except ImportError:  # pragma: no cover - allows lightweight NumPy-only usage
    class _BaseLogitsProcessor:  # type: ignore[no-redef]
        pass


def symmetrize_logits_pair(scores: Any) -> Any:
    """Average logits across adjacent `(A->B, B->A)` pairs in a batch of size `2 * k`.

    Supports both `torch.Tensor` and `numpy.ndarray`. Raises `ValueError` on odd batch sizes
    or non-finite scores.
    """
    if hasattr(scores, "shape") and len(scores.shape) < 2:
        raise ValueError(f"Expected 2D logits (batch, vocab), got shape {scores.shape}")

    batch = scores.shape[0]
    if batch == 0 or batch % 2 != 0:
        raise ValueError(
            f"SymmetrizedComboLogitsProcessor requires an even non-zero batch size [A->B, B->A], got {batch}"
        )

    if hasattr(scores, "clone") and hasattr(scores, "isfinite"):  # torch.Tensor
        if not bool(scores.isfinite().all()):
            raise ValueError("Non-finite logits encountered in SymmetrizedComboLogitsProcessor")
        out = scores.clone()
        mean_logits = 0.5 * (scores[0::2] + scores[1::2])
        out[0::2] = mean_logits
        out[1::2] = mean_logits
        return out

    arr = np.asarray(scores, dtype=np.float32)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite logits encountered in SymmetrizedComboLogitsProcessor")
    out_np = arr.copy()
    mean_np = 0.5 * (arr[0::2] + arr[1::2])
    out_np[0::2] = mean_np
    out_np[1::2] = mean_np
    return out_np


class SymmetrizedComboLogitsProcessor(_BaseLogitsProcessor):
    """Drop-in Hugging Face `LogitsProcessor` enforcing exact `[A, B] == [B, A]` commutativity.

    Usage:
        inputs = tokenizer([prompt_ab, prompt_ba], return_tensors="pt", padding=True).to(device)
        out = model.generate(
            **inputs,
            do_sample=False,
            logits_processor=LogitsProcessorList([SymmetrizedComboLogitsProcessor()]),
        )
    """

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        return symmetrize_logits_pair(scores)
