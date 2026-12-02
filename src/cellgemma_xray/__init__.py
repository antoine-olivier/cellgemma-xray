"""cellgemma-xray: Mechanistic reliability patches for google/cellgemma-e4b."""

from .monotone_decoder import (
    VerifiedMonotoneDecoder,
    pava_nonincreasing,
    project_monotone_signed,
)
from .symmetrize import (
    SymmetrizedComboLogitsProcessor,
    symmetrize_logits_pair,
)

__all__ = [
    "VerifiedMonotoneDecoder",
    "pava_nonincreasing",
    "project_monotone_signed",
    "SymmetrizedComboLogitsProcessor",
    "symmetrize_logits_pair",
]
__version__ = "0.1.0"
