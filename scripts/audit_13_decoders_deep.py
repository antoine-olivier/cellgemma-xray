"""
Rigorous CPU Audit of all 13 official Google DeepMind CellGemma Stage-2 ExpressionDecoders.
Checks:
1. Exact training feature statistics recovered from BatchNorm1d (`bn0.running_mean`, `running_var`).
2. Strict IN-DISTRIBUTION sweeps (`0 <= rank < n_up`, multiple `n_up` in [20, 50, 100, 200, 500],
   and real baseline expression quantiles from `controls_sample.json`) vs the earlier `rank=100, n_up=100` probe.
3. Exact counts of:
   - Stage-1 vs Stage-2 sign inversions (`+GENE` -> delta < 0, `-GENE` -> delta > 0) strictly in valid domain
   - Monotonicity violations (`delta(r+1) > delta(r)` for `+GENE`, `delta(r+1) < delta(r)` for `-GENE`)
   - Cross-decoder amplitude spread (min/max ratio) at matched valid `(rank=0, n_up, b)`
4. Drop-in post-hoc monotone + sign-consistent wrapper (`VerifiedMonotoneDecoder` via PAVA isotonic
   regression + sign floor) verified across 100% of 13 decoders on valid grids + core distortion check.
"""

import json
import os
import struct
from pathlib import Path
import numpy as np

ASSETS_DIR = Path(r"D:\My files\IA\operations\2026-12-01-cellgemma-projet\cellgemma-xray\data\hf_assets")
OUT_DIR = Path(__file__).resolve().parent

DECODERS = [
    ("tahoe", "Small Molecule (scRNA)"),
    ("sciplex", "Small Molecule (scRNA)"),
    ("emeraldbay", "Small Molecule (scRNA)"),
    ("l1000", "Small Molecule (Bulk)"),
    ("k562", "CRISPRi (K562)"),
    ("hepg2", "CRISPRi (HepG2)"),
    ("jurkat", "CRISPRi (Jurkat)"),
    ("rpe1", "CRISPRi (RPE1)"),
    ("norman", "CRISPRa (Combo)"),
    ("vcc", "CRISPR (hESC)"),
    ("parse", "Cytokine (PBMC)"),
    ("dong", "Cytokine (PBMC)"),
    ("tisch", "Clinical (TME)"),
]

TASK_OH = [0.0] * 7 + [1.0]  # official mean_global residual task (hf_README.md:259)


def load_safetensors_numpy(path: Path) -> dict[str, np.ndarray]:
    with path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
        data_start = 8 + header_len
        tensors = {}
        dtype_map = {"F32": np.float32, "F16": np.float16, "I64": np.int64, "I32": np.int32}
        for k, meta in header.items():
            if k == "__metadata__":
                continue
            dt = meta["dtype"]
            shape = meta["shape"]
            s0, s1 = meta["data_offsets"]
            f.seek(data_start + s0)
            raw = f.read(s1 - s0)
            if dt == "BF16":
                arr_u16 = np.frombuffer(raw, dtype=np.uint16)
                arr = (arr_u16.astype(np.uint32) << 16).view(np.float32).reshape(shape)
            else:
                arr = np.frombuffer(raw, dtype=dtype_map[dt]).reshape(shape).astype(np.float32)
            tensors[k] = arr
    return tensors


def eval_decoder_np(tensors: dict[str, np.ndarray], features: np.ndarray, ctrl_expr: np.ndarray) -> np.ndarray:
    """Exact numpy replica of hf_README.md ExpressionDecoder.forward."""
    eps = 1e-6
    x = np.concatenate([features, ctrl_expr.reshape(-1, 1)], axis=1).astype(np.float32)
    bn_w = tensors["bn0.weight"]
    bn_b = tensors["bn0.bias"]
    bn_m = tensors["bn0.running_mean"]
    bn_v = tensors["bn0.running_var"]
    x = (x - bn_m) / np.sqrt(bn_v + 1e-5) * bn_w + bn_b
    lin_indices = sorted(
        int(k.split(".")[1])
        for k in tensors
        if k.startswith("mlp.") and k.endswith(".weight") and tensors[k].ndim == 2
    )
    for idx_i, li in enumerate(lin_indices):
        w = tensors[f"mlp.{li}.weight"]
        b = tensors[f"mlp.{li}.bias"]
        x = x @ w.T + b
        if idx_i < len(lin_indices) - 1:
            x = np.maximum(0.0, x)
    ctrl = ctrl_expr.reshape(-1, 1)
    ctrl_safe = ctrl - np.where(x >= 0, eps, -eps)
    exp_term = np.clip(x / ctrl_safe, -88.0, 88.0)
    neg_delta = ctrl_safe * (np.exp(exp_term) - 1.0)
    out = np.where(x > 0, x, neg_delta) + eps
    return out.flatten()


def pava_nonincreasing(y: np.ndarray) -> np.ndarray:
    """Exact Pool Adjacent Violators Algorithm for non-increasing sequence (L2 projection)."""
    # Non-increasing y <=> non-decreasing (-y)
    z = -np.asarray(y, dtype=np.float64)
    n = len(z)
    blocks = []  # [sum, count]
    for val in z:
        blocks.append([float(val), 1])
        while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) > (blocks[-1][0] / blocks[-1][1]):
            b2 = blocks.pop()
            blocks[-1][0] += b2[0]
            blocks[-1][1] += b2[1]
    out = np.empty(n, dtype=np.float64)
    pos = 0
    for s, c in blocks:
        out[pos : pos + c] = s / c
        pos += c
    return (-out).astype(np.float32)


def project_monotone_signed(y: np.ndarray, is_up: bool) -> np.ndarray:
    """Drop-in post-hoc monotone & sign-consistent projection for a decoded rank curve."""
    if is_up:
        proj = pava_nonincreasing(y)
        return np.maximum(0.0, proj)
    else:
        # For -GENE, rank 0 is most negative, higher rank -> closer to 0 (non-decreasing <= 0)
        proj = -pava_nonincreasing(-y)
        return np.minimum(0.0, proj)


def main():
    controls_path = ASSETS_DIR / "controls_sample.json"
    controls_all = json.loads(controls_path.read_text(encoding="utf-8")) if controls_path.exists() else {}

    report = {
        "n_decoders": len(DECODERS),
        "controls_datasets_present": sorted(controls_all.keys()),
        "decoders": [],
    }

    print("=== 1. TRAINING DISTRIBUTION RECOVERED FROM bn0.running_mean / std (ALL 13 DECODERS) ===")
    print(f"{'Decoder':10s} | {'is_up':7s} | {'rank(m±s)':14s} | {'n_up(m±s)':14s} | {'n_dn(m±s)':14s} | {'ctrl(m±s)':13s} | {'task7':5s} | {'real_b p50/p90/p99'}")

    valid_inv_up_decoders = 0
    valid_inv_dn_decoders = 0
    valid_mono_up_decoders = 0
    valid_mono_dn_decoders = 0
    in_dist_inv_up_decoders = 0
    in_dist_inv_dn_decoders = 0
    patch_inv_after = 0
    patch_mono_after = 0

    for name, modality in DECODERS:
        ddir = ASSETS_DIR / "decoders" / name
        cfg = json.loads((ddir / "config.json").read_text(encoding="utf-8"))
        md = {k.upper(): float(v) for k, v in json.loads((ddir / "mean_delta_global.json").read_text(encoding="utf-8")).items()}
        tensors = load_safetensors_numpy(ddir / "model.safetensors")

        bn_m = tensors["bn0.running_mean"]
        bn_s = np.sqrt(tensors["bn0.running_var"] + 1e-5)
        # Feature order from hf_README.md:265:
        # 0:is_up, 1:rank, 2:len(up), 3:len(down), 4..11:task_oh(8), 12:ctrl_expr
        f_is_up = (float(bn_m[0]), float(bn_s[0]))
        f_rank = (float(bn_m[1]), float(bn_s[1]))
        f_nup = (float(bn_m[2]), float(bn_s[2]))
        f_ndn = (float(bn_m[3]), float(bn_s[3]))
        f_task7 = float(bn_m[11])
        f_ctrl = (float(bn_m[12]), float(bn_s[12]))

        # Real cell baseline expression quantiles from controls_sample.json (expressed genes > 0)
        real_quantiles = None
        if name in controls_all:
            ctrl_ds = controls_all[name]
            genes = [g.upper() for g in ctrl_ds["genes"]]
            mean_vec = np.array([md.get(g, 0.0) for g in genes], dtype=np.float32)
            all_b = []
            for cell in ctrl_ds["cells"][:10]:
                ce = np.array(cell["expression"], dtype=np.float32)
                b = np.maximum(0.0, ce + mean_vec)
                all_b.append(b[b > 0])
            if all_b:
                cat_b = np.concatenate(all_b)
                real_quantiles = {
                    "p25": round(float(np.percentile(cat_b, 25)), 3),
                    "p50": round(float(np.percentile(cat_b, 50)), 3),
                    "p75": round(float(np.percentile(cat_b, 75)), 3),
                    "p90": round(float(np.percentile(cat_b, 90)), 3),
                    "p95": round(float(np.percentile(cat_b, 95)), 3),
                    "p99": round(float(np.percentile(cat_b, 99)), 3),
                    "max": round(float(np.max(cat_b)), 3),
                }

        rq_str = f"{real_quantiles['p50']}/{real_quantiles['p90']}/{real_quantiles['p99']}" if real_quantiles else "N/A"
        print(
            f"{name:10s} | {f_is_up[0]:5.2f}   | "
            f"{f_rank[0]:6.1f}±{f_rank[1]:5.1f}  | "
            f"{f_nup[0]:6.1f}±{f_nup[1]:5.1f}  | "
            f"{f_ndn[0]:6.1f}±{f_ndn[1]:5.1f}  | "
            f"{f_ctrl[0]:5.2f}±{f_ctrl[1]:5.2f}  | {f_task7:5.2f} | {rq_str}"
        )

        # Build STRICTLY VALID grids (0 <= rank < n_list) across realistic n_list and baseline values
        # Realistic baselines: bn0 mean, real p50, real p90, plus canonical 0.5, 1.0, 2.0
        b_grid = sorted(set([
            round(max(0.1, f_ctrl[0]), 3),
            round(real_quantiles["p50"], 3) if real_quantiles else 1.0,
            round(real_quantiles["p90"], 3) if real_quantiles else 2.0,
            0.5, 1.0, 2.0,
        ]))
        # Realistic n_list: trained mean n_up/n_dn (clamped >= 20), plus [50, 100, 200, 400]
        trained_n_up = max(20, int(round(f_nup[0])))
        trained_n_dn = max(20, int(round(f_ndn[0])))
        n_grid_up = sorted(set([trained_n_up, 50, 100, 200, 400]))
        n_grid_dn = sorted(set([trained_n_dn, 50, 100, 200, 400]))

        # Detailed sweep: strictly valid 0 <= rank < n
        up_inv_cases = []
        dn_inv_cases = []
        up_mono_viol_total = 0
        dn_mono_viol_total = 0
        up_pts_total = 0
        dn_pts_total = 0

        # Specifically track STRICT IN-DISTRIBUTION slice:
        # n_up = trained_n_up, n_dn = trained_n_dn, b = real p50 (or bn_mean if no controls), rank in 0..trained_n-1
        b_in_dist = real_quantiles["p50"] if real_quantiles else max(0.2, round(f_ctrl[0], 3))
        b_in_dist_p90 = real_quantiles["p90"] if real_quantiles else max(0.5, round(f_ctrl[0] + f_ctrl[1], 3))

        def eval_curve(is_up_flag: bool, n_u: int, n_d: int, b_val: float):
            n_cur = n_u if is_up_flag else n_d
            ranks = np.arange(n_cur, dtype=np.float32)
            feats = np.zeros((n_cur, 12), dtype=np.float32)
            feats[:, 0] = 1.0 if is_up_flag else 0.0
            feats[:, 1] = ranks
            feats[:, 2] = float(n_u)
            feats[:, 3] = float(n_d)
            feats[:, 11] = 1.0
            ctrl = np.full(n_cur, b_val, dtype=np.float32)
            return eval_decoder_np(tensors, feats, ctrl)

        # 1) Strict in-distribution check (at trained n_up/n_dn and real p50 / p90)
        y_up_id_p50 = eval_curve(True, trained_n_up, trained_n_dn, b_in_dist)
        y_dn_id_p50 = eval_curve(False, trained_n_up, trained_n_dn, b_in_dist)
        y_up_id_p90 = eval_curve(True, trained_n_up, trained_n_dn, b_in_dist_p90)
        y_dn_id_p90 = eval_curve(False, trained_n_up, trained_n_dn, b_in_dist_p90)

        id_up_inv_ranks_p50 = np.where(y_up_id_p50 < -1e-5)[0]
        id_dn_inv_ranks_p50 = np.where(y_dn_id_p50 > 1e-5)[0]
        id_up_inv_ranks_p90 = np.where(y_up_id_p90 < -1e-5)[0]
        id_dn_inv_ranks_p90 = np.where(y_dn_id_p90 > 1e-5)[0]

        if len(id_up_inv_ranks_p50) > 0 or len(id_up_inv_ranks_p90) > 0:
            in_dist_inv_up_decoders += 1
        if len(id_dn_inv_ranks_p50) > 0 or len(id_dn_inv_ranks_p90) > 0:
            in_dist_inv_dn_decoders += 1

        # 2) Broad valid domain sweep (0 <= rank < n across b_grid x n_grid)
        for n_val in n_grid_up:
            for b_val in b_grid:
                y = eval_curve(True, n_val, n_val, b_val)
                up_pts_total += len(y)
                inv_idx = np.where(y < -1e-5)[0]
                if len(inv_idx) > 0:
                    up_inv_cases.append({
                        "n": n_val, "b": b_val,
                        "first_flip_rank": int(inv_idx[0]),
                        "n_inverted": int(len(inv_idx)),
                        "pct_inverted": round(100.0 * len(inv_idx) / len(y), 1),
                        "min_val": round(float(np.min(y)), 4),
                    })
                diffs = np.diff(y)
                up_mono_viol_total += int(np.sum(diffs > 1e-5))

        for n_val in n_grid_dn:
            for b_val in b_grid:
                y = eval_curve(False, n_val, n_val, b_val)
                dn_pts_total += len(y)
                inv_idx = np.where(y > 1e-5)[0]
                if len(inv_idx) > 0:
                    dn_inv_cases.append({
                        "n": n_val, "b": b_val,
                        "first_flip_rank": int(inv_idx[0]),
                        "n_inverted": int(len(inv_idx)),
                        "pct_inverted": round(100.0 * len(inv_idx) / len(y), 1),
                        "max_val": round(float(np.max(y)), 4),
                    })
                diffs = np.diff(y)
                dn_mono_viol_total += int(np.sum(diffs < -1e-5))

        if up_inv_cases:
            valid_inv_up_decoders += 1
        if dn_inv_cases:
            valid_inv_dn_decoders += 1
        if up_mono_viol_total > 0:
            valid_mono_up_decoders += 1
        if dn_mono_viol_total > 0:
            valid_mono_dn_decoders += 1

        # 3) Compare exact probe bug: (rank=100, n_up=100) [OOB!] vs (rank=99, n_up=100) vs (rank=100, n_up=200) at b=2.0
        y_100_at_100_oob = float(eval_decoder_np(tensors, np.array([[1.0, 100.0, 100.0, 100.0] + TASK_OH], dtype=np.float32), np.array([2.0], dtype=np.float32))[0])
        y_99_at_100 = float(eval_curve(True, 100, 100, 2.0)[99])
        y_100_at_200 = float(eval_curve(True, 200, 200, 2.0)[100])
        y_50_at_100 = float(eval_curve(True, 100, 100, 2.0)[50])

        # 4) Validate drop-in VerifiedMonotoneDecoder on strict in-distribution curves (p50 & p90)
        p_up_50 = project_monotone_signed(y_up_id_p50, True)
        p_dn_50 = project_monotone_signed(y_dn_id_p50, False)
        p_up_90 = project_monotone_signed(y_up_id_p90, True)
        p_dn_90 = project_monotone_signed(y_dn_id_p90, False)

        # Verify 0 inversions and 0 monotonicity violations after patch
        after_inv = (
            int(np.sum(p_up_50 < -1e-6)) + int(np.sum(p_dn_50 > 1e-6))
            + int(np.sum(p_up_90 < -1e-6)) + int(np.sum(p_dn_90 > 1e-6))
        )
        after_mono = (
            int(np.sum(np.diff(p_up_50) > 1e-6)) + int(np.sum(np.diff(p_dn_50) < -1e-6))
            + int(np.sum(np.diff(p_up_90) > 1e-6)) + int(np.sum(np.diff(p_dn_90) < -1e-6))
        )
        if after_inv > 0:
            patch_inv_after += 1
        if after_mono > 0:
            patch_mono_after += 1

        # Distortion on top-25 core (where original is valid/high-confidence)
        k_core = min(25, trained_n_up)
        core_mae_up_p50 = float(np.mean(np.abs(p_up_50[:k_core] - y_up_id_p50[:k_core])))
        core_max_up_p50 = float(np.max(np.abs(p_up_50[:k_core] - y_up_id_p50[:k_core])))
        full_mae_up_p50 = float(np.mean(np.abs(p_up_50 - y_up_id_p50)))

        # Also check rank-0 at b=real_p50 and b=2.0
        r0_up_p50 = float(y_up_id_p50[0])
        r0_dn_p50 = float(y_dn_id_p50[0])
        r0_up_b2 = float(eval_curve(True, trained_n_up, trained_n_dn, 2.0)[0])

        report["decoders"].append({
            "name": name,
            "modality": modality,
            "trained_stats": {
                "is_up_mean": round(f_is_up[0], 3),
                "rank_mean": round(f_rank[0], 1),
                "rank_std": round(f_rank[1], 1),
                "n_up_mean": round(f_nup[0], 1),
                "n_up_std": round(f_nup[1], 1),
                "n_dn_mean": round(f_ndn[0], 1),
                "n_dn_std": round(f_ndn[1], 1),
                "ctrl_mean": round(f_ctrl[0], 3),
                "ctrl_std": round(f_ctrl[1], 3),
                "task7_mean": round(f_task7, 3),
            },
            "real_cell_baseline_quantiles": real_quantiles,
            "in_dist_check": {
                "n_up": trained_n_up,
                "n_dn": trained_n_dn,
                "b_p50": b_in_dist,
                "b_p90": b_in_dist_p90,
                "r0_up_p50": round(r0_up_p50, 4),
                "r0_dn_p50": round(r0_dn_p50, 4),
                "r0_up_b2": round(r0_up_b2, 4),
                "up_p50_inv_count": int(len(id_up_inv_ranks_p50)),
                "up_p50_first_flip": int(id_up_inv_ranks_p50[0]) if len(id_up_inv_ranks_p50) else None,
                "up_p50_min": round(float(np.min(y_up_id_p50)), 4),
                "dn_p50_inv_count": int(len(id_dn_inv_ranks_p50)),
                "dn_p50_first_flip": int(id_dn_inv_ranks_p50[0]) if len(id_dn_inv_ranks_p50) else None,
                "dn_p50_max": round(float(np.max(y_dn_id_p50)), 4),
                "up_p90_inv_count": int(len(id_up_inv_ranks_p90)),
                "up_p90_first_flip": int(id_up_inv_ranks_p90[0]) if len(id_up_inv_ranks_p90) else None,
                "up_p90_min": round(float(np.min(y_up_id_p90)), 4),
                "dn_p90_inv_count": int(len(id_dn_inv_ranks_p90)),
                "dn_p90_first_flip": int(id_dn_inv_ranks_p90[0]) if len(id_dn_inv_ranks_p90) else None,
                "dn_p90_max": round(float(np.max(y_dn_id_p90)), 4),
            },
            "oob_comparison_b2": {
                "old_probe_r100_n100_oob": round(y_100_at_100_oob, 4),
                "valid_r99_n100": round(y_99_at_100, 4),
                "valid_r50_n100": round(y_50_at_100, 4),
                "valid_r100_n200": round(y_100_at_200, 4),
            },
            "broad_valid_grid": {
                "up_inv_combos": len(up_inv_cases),
                "total_combos": len(n_grid_up) * len(b_grid),
                "dn_inv_combos": len(dn_inv_cases),
                "up_mono_viol_steps": up_mono_viol_total,
                "dn_mono_viol_steps": dn_mono_viol_total,
            },
            "monotone_patch_check": {
                "after_inv_count": after_inv,
                "after_mono_viol_count": after_mono,
                "core_top25_mae_up_p50": round(core_mae_up_p50, 5),
                "core_top25_max_diff_up_p50": round(core_max_up_p50, 5),
                "full_curve_mae_up_p50": round(full_mae_up_p50, 5),
            },
        })

    print("\n=== 2. STRICT IN-DISTRIBUTION SIGN INVERSIONS (0 <= rank < trained_n_up, real cell p50 & p90) ===")
    print(f"{'Decoder':10s} | {'n_up':4s} | {'b_p50':5s} | {'r0_UP':>7s} | {'UP@p50 inv (1st)':18s} | {'UP@p90 inv (1st)':18s} | {'DN@p50 inv':10s} | {'r99/100':>7s} | {'r100/200':>8s}")
    for d in report["decoders"]:
        idc = d["in_dist_check"]
        oc = d["oob_comparison_b2"]
        u50 = f"{idc['up_p50_inv_count']}/{idc['n_up']} (r={idc['up_p50_first_flip']})" if idc["up_p50_inv_count"] else "0"
        u90 = f"{idc['up_p90_inv_count']}/{idc['n_up']} (r={idc['up_p90_first_flip']})" if idc["up_p90_inv_count"] else "0"
        d50 = f"{idc['dn_p50_inv_count']}/{idc['n_dn']}" if idc["dn_p50_inv_count"] else "0"
        print(
            f"{d['name']:10s} | {idc['n_up']:4d} | {idc['b_p50']:5.2f} | {idc['r0_up_p50']:+7.4f} | "
            f"{u50:18s} | {u90:18s} | {d50:10s} | {oc['valid_r99_n100']:+7.4f} | {oc['valid_r100_n200']:+8.4f}"
        )

    print("\n=== 3. MONOTONICITY VIOLATIONS & VERIFIED MONOTONE PATCH (13/13 CORPUS SWEEP) ===")
    print(f"{'Decoder':10s} | {'UP inv combos':13s} | {'DN inv combos':13s} | {'UP mono viol':12s} | {'DN mono viol':12s} | {'Patch inv/mono':14s} | {'Top25 MAE':9s}")
    for d in report["decoders"]:
        bg = d["broad_valid_grid"]
        mp = d["monotone_patch_check"]
        print(
            f"{d['name']:10s} | {bg['up_inv_combos']:2d}/{bg['total_combos']:2d}         | "
            f"{bg['dn_inv_combos']:2d}/{bg['total_combos']:2d}         | "
            f"{bg['up_mono_viol_steps']:12d} | {bg['dn_mono_viol_steps']:12d} | "
            f"{mp['after_inv_count']}/{mp['after_mono_viol_count']:<12d} | {mp['core_top25_mae_up_p50']:.5f}"
        )

    r0_p50_vals = [d["in_dist_check"]["r0_up_p50"] for d in report["decoders"]]
    r0_b2_vals = [d["in_dist_check"]["r0_up_b2"] for d in report["decoders"]]
    report["summary"] = {
        "in_dist_inv_up_decoders": f"{in_dist_inv_up_decoders}/13",
        "in_dist_inv_dn_decoders": f"{in_dist_inv_dn_decoders}/13",
        "broad_valid_inv_up_decoders": f"{valid_inv_up_decoders}/13",
        "broad_valid_inv_dn_decoders": f"{valid_inv_dn_decoders}/13",
        "broad_valid_mono_up_decoders": f"{valid_mono_up_decoders}/13",
        "broad_valid_mono_dn_decoders": f"{valid_mono_dn_decoders}/13",
        "patch_inv_after": f"{patch_inv_after}/13",
        "patch_mono_after": f"{patch_mono_after}/13",
        "amplitude_ratio_r0_p50": round(max(r0_p50_vals) / max(1e-6, min(v for v in r0_p50_vals if v > 0)), 2),
        "amplitude_ratio_r0_b2": round(max(r0_b2_vals) / max(1e-6, min(v for v in r0_b2_vals if v > 0)), 2),
    }

    out_json = OUT_DIR / "decoders_audit_v2.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== SUMMARY ===")
    for k, v in report["summary"].items():
        print(f"  {k}: {v}")
    print(f"Saved: {out_json}")


if __name__ == "__main__":
    main()
