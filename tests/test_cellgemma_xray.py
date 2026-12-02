"""Verification suite for cellgemma-xray patches (100% 13-decoder corpus + polarity + fail-loud)."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from cellgemma_xray import (
    SymmetrizedComboLogitsProcessor,
    VerifiedMonotoneDecoder,
    pava_nonincreasing,
    project_monotone_signed,
    symmetrize_logits_pair,
)

import os

ASSETS_DIR = Path(
    os.environ.get("CELLGEMMA_DECODERS_DIR", "data/hf_assets/decoders")
)
ALL_13_DECODERS = [
    "tahoe", "sciplex", "emeraldbay", "l1000",
    "k562", "hepg2", "jurkat", "rpe1",
    "norman", "vcc", "parse", "dong", "tisch",
]


def _load_safetensors_np(path: Path) -> dict[str, np.ndarray]:
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
        data_start = 8 + header_len
        dtype_map = {"F32": np.float32, "F16": np.float16, "F64": np.float64, "I64": np.int64, "I32": np.int32}
        tensors: dict[str, np.ndarray] = {}
        for k, meta in header.items():
            if k == "__metadata__":
                continue
            s0, s1 = meta["data_offsets"]
            f.seek(data_start + s0)
            raw = f.read(s1 - s0)
            if meta["dtype"] == "BF16":
                u16 = np.frombuffer(raw, dtype=np.uint16)
                arr = (u16.astype(np.uint32) << 16).view(np.float32).reshape(meta["shape"])
            else:
                arr = np.frombuffer(raw, dtype=dtype_map[meta["dtype"]]).reshape(meta["shape"]).astype(np.float32)
            tensors[k] = arr
    return tensors


def _eval_decoder_np(tensors: dict[str, np.ndarray], features: np.ndarray, ctrl_expr: np.ndarray) -> np.ndarray:
    eps = 1e-6
    x = np.concatenate([features, ctrl_expr.reshape(-1, 1)], axis=1).astype(np.float32)
    x = (x - tensors["bn0.running_mean"]) / np.sqrt(tensors["bn0.running_var"] + 1e-5) * tensors["bn0.weight"] + tensors["bn0.bias"]
    lin_indices = sorted(
        int(k.split(".")[1])
        for k in tensors
        if k.startswith("mlp.") and k.endswith(".weight") and tensors[k].ndim == 2
    )
    for idx_i, li in enumerate(lin_indices):
        x = x @ tensors[f"mlp.{li}.weight"].T + tensors[f"mlp.{li}.bias"]
        if idx_i < len(lin_indices) - 1:
            x = np.maximum(0.0, x)
    ctrl = ctrl_expr.reshape(-1, 1)
    ctrl_safe = ctrl - np.where(x >= 0, eps, -eps)
    neg_delta = ctrl_safe * (np.exp(np.clip(x / ctrl_safe, -88.0, 88.0)) - 1.0)
    return (np.where(x > 0, x, neg_delta) + eps).flatten()


def test_pava_polarity_and_edges():
    # +GENE polarity: non-increasing and >= 0
    up_raw = np.array([2.0, 1.5, 1.8, 0.2, -0.5, -1.2], dtype=np.float32)
    up_fixed = project_monotone_signed(up_raw, is_up=True)
    assert np.all(up_fixed >= 0.0)
    assert np.all(np.diff(up_fixed) <= 1e-6)

    # -GENE polarity: non-decreasing and <= 0
    dn_raw = np.array([-2.0, -1.5, -1.8, -0.2, 0.5, 1.2], dtype=np.float32)
    dn_fixed = project_monotone_signed(dn_raw, is_up=False)
    assert np.all(dn_fixed <= 0.0)
    assert np.all(np.diff(dn_fixed) >= -1e-6)

    # Empty & single element
    assert pava_nonincreasing(np.array([], dtype=np.float32)).size == 0
    assert np.allclose(project_monotone_signed(np.array([-0.4]), is_up=True), [0.0])


def test_pava_fail_loud_on_nan_and_bad_shape():
    with pytest.raises(ValueError, match="Non-finite"):
        pava_nonincreasing(np.array([1.0, np.nan, 0.2]))
    with pytest.raises(ValueError, match="1D"):
        pava_nonincreasing(np.zeros((2, 2)))


def test_symmetrize_combo_exact_commutativity_and_fail_loud():
    proc = SymmetrizedComboLogitsProcessor()
    # Arbitrary asymmetric logits for (A->B) vs (B->A)
    rng = np.random.default_rng(42)
    scores_ab = rng.standard_normal((1, 200)).astype(np.float32)
    scores_ba = rng.standard_normal((1, 200)).astype(np.float32)

    out_fwd = proc(None, np.vstack([scores_ab, scores_ba]))
    out_rev = proc(None, np.vstack([scores_ba, scores_ab]))

    assert np.array_equal(out_fwd[0], out_fwd[1])
    assert np.array_equal(out_fwd[0], out_rev[0])
    assert int(np.argmax(out_fwd[0])) == int(np.argmax(out_rev[0]))

    # Fail-loud on odd batch or NaN
    with pytest.raises(ValueError, match="even non-zero"):
        symmetrize_logits_pair(np.zeros((3, 10), dtype=np.float32))
    with pytest.raises(ValueError, match="Non-finite"):
        symmetrize_logits_pair(np.array([[1.0, np.inf], [0.5, 0.2]], dtype=np.float32))


@pytest.mark.skipif(not ASSETS_DIR.exists(), reason="Local 13 ExpressionDecoder safetensors not present")
def test_all_13_real_decoders_invariant_sweep():
    raw_up_inversions = 0
    raw_dn_inversions = 0
    fixed_up_inversions = 0
    fixed_dn_inversions = 0
    fixed_mono_violations = 0
    max_top25_mae = 0.0

    for name in ALL_13_DECODERS:
        tensors = _load_safetensors_np(ASSETS_DIR / name / "model.safetensors")
        bn_m = tensors["bn0.running_mean"]
        n_up = max(50, int(round(float(bn_m[2]))))
        n_dn = max(50, int(round(float(bn_m[3]))))
        ctrl_val = max(0.1, float(bn_m[12]))

        def _base(feats, ctrl, _t=tensors):
            return _eval_decoder_np(_t, feats, ctrl)

        wrapped = VerifiedMonotoneDecoder(_base)

        # Build combined +GENE and -GENE batch in exact official feature layout
        feats_up = np.zeros((n_up, 12), dtype=np.float32)
        feats_up[:, 0] = 1.0
        feats_up[:, 1] = np.arange(n_up, dtype=np.float32)
        feats_up[:, 2] = float(n_up)
        feats_up[:, 3] = float(n_dn)
        feats_up[:, 11] = 1.0

        feats_dn = np.zeros((n_dn, 12), dtype=np.float32)
        feats_dn[:, 0] = 0.0
        feats_dn[:, 1] = np.arange(n_dn, dtype=np.float32)
        feats_dn[:, 2] = float(n_up)
        feats_dn[:, 3] = float(n_dn)
        feats_dn[:, 11] = 1.0

        feats = np.vstack([feats_up, feats_dn])
        ctrl = np.full(n_up + n_dn, ctrl_val, dtype=np.float32)

        raw = _base(feats, ctrl)
        fixed = wrapped(feats, ctrl)

        raw_up, raw_dn = raw[:n_up], raw[n_up:]
        fix_up, fix_dn = fixed[:n_up], fixed[n_up:]

        if np.any(raw_up < -1e-5):
            raw_up_inversions += 1
        if np.any(raw_dn > 1e-5):
            raw_dn_inversions += 1
        if np.any(fix_up < -1e-6):
            fixed_up_inversions += 1
        if np.any(fix_dn > 1e-6):
            fixed_dn_inversions += 1
        if np.any(np.diff(fix_up) > 1e-5) or np.any(np.diff(fix_dn) < -1e-5):
            fixed_mono_violations += 1

        top25_mae = float(np.mean(np.abs(raw_up[:25] - fix_up[:25])))
        max_top25_mae = max(max_top25_mae, top25_mae)

    assert raw_up_inversions == 13
    assert raw_dn_inversions == 13
    assert fixed_up_inversions == 0
    assert fixed_dn_inversions == 0
    assert fixed_mono_violations == 0
    assert max_top25_mae < 1e-5
