"""
CellGemma X-Ray — Full Mechanistic & Reliability Audit Suite for google/cellgemma-e4b
Runs on a single Colab Pro+ A100 (or L4 24GB) in ~15-20 minutes.
Outputs: xray_results.json (ready for the interactive web explorer).
"""

import json
import math
import os
import time
from typing import Any

import numpy as np
import safetensors.torch
import torch
from huggingface_hub import hf_hub_download
from rdkit import Chem
from rdkit.Chem import AllChem, BRICS
from scipy.stats import spearmanr, pearsonr
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList

MODEL_ID = "google/cellgemma-e4b"
OUT_PATH = "xray_results.json"

PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

# 10 iconic pharmacology / oncology drugs with canonical RDKit SMILES
SHOWCASE_DRUGS = [
    ("Panobinostat", "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1", "0.5 uM", "HDAC inhibitor"),
    ("Vorinostat", "O=C(CCCCCCC(=O)Nc1ccccc1)NO", "5.0 uM", "HDAC inhibitor"),
    ("Trametinib", "CC(=O)Nc1cccc(-n2c(=O)n(C3CC3)c(=O)c3c(Nc4ccc(I)cc4F)n(C)c(=O)c(C)c32)c1", "0.5 uM", "MEK1/2 inhibitor"),
    ("Bortezomib", "CC(C)CC(NC(=O)C(Cc1ccccc1)NC(=O)c1cnccn1)B(O)O", "0.05 uM", "Proteasome inhibitor"),
    ("Doxorubicin", "COc1cccc2c1C(=O)c1c(O)c3c(c(O)c1C2=O)CC(O)(C(=O)CO)CC3OC1CC(N)C(O)C(C)O1", "0.5 uM", "Topoisomerase II inhibitor"),
    ("Gefitinib", "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1", "5.0 uM", "EGFR inhibitor"),
    ("Sorafenib", "CNC(=O)c1cc(Oc2ccc(NC(=O)Nc3ccc(Cl)c(C(F)(F)F)c3)cc2)ccn1", "5.0 uM", "Multi-kinase inhibitor"),
    ("Olaparib", "O=C(c1cc(Cc2n[nH]c(=O)c3ccccc23)ccc1F)N1CCN(C(=O)C2CC2)CC1", "5.0 uM", "PARP inhibitor"),
    ("Imatinib", "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1", "5.0 uM", "BCR-ABL inhibitor"),
    ("Paclitaxel", "CC(=O)OC1C(=O)C2(C)C(O)CC3OCC3(OC(C)=O)C2C(OC(=O)c2ccccc2)C2(O)CC(OC(=O)C(O)C(NC(=O)c3ccccc3)c3ccccc3)C(C)=C1C2(C)C", "0.5 uM", "Microtubule stabilizer"),
]

# 4 drugs for deep RDKit BRICS Atom-to-Gene Surgery
SURGERY_DRUGS = ["Panobinostat", "Vorinostat", "Trametinib", "Bortezomib"]

# 8 CRISPR pairs (k562) & 8 Drug pairs (tahoe) for Order Commutator [A, B]
CRISPR_PAIRS = [
    ("MYC", "TP53"),
    ("GATA1", "KLF1"),
    ("MAPK1", "KRAS"),
    ("MYC", "MAX"),
    ("JUN", "FOS"),
    ("CDK4", "RB1"),
    ("BCL2", "BAX"),
    ("STAT3", "JAK2"),
]

DRUG_PAIRS = [
    ("Panobinostat", "Trametinib"),
    ("Panobinostat", "Bortezomib"),
    ("Vorinostat", "Bortezomib"),
    ("Trametinib", "Gefitinib"),
    ("Trametinib", "Sorafenib"),
    ("Doxorubicin", "Olaparib"),
    ("Imatinib", "Panobinostat"),
    ("Gefitinib", "Olaparib"),
]

DECODER_NAMES = [
    "tahoe", "sciplex", "emeraldbay", "l1000",
    "k562", "hepg2", "jurkat", "rpe1",
    "norman", "vcc", "parse", "dong", "tisch"
]

LANDMARK_GENES = [
    "TP53", "GPNMB", "MYC", "CDKN1A", "BRCA1", "EGFR",
    "IFNG", "CD274", "KRAS", "BCL2", "VEGFA", "ERBB2"
]

PATHWAY_GENES = {
    "Cell Cycle / p53": ["TP53", "CDKN1A", "MDM2", "GADD45A", "CCND1", "CDK2"],
    "MAPK / RTK": ["EGFR", "KRAS", "BRAF", "MAPK1", "DUSP6", "ETV4"],
    "Immune / IFN": ["IFNG", "STAT1", "IRF1", "ISG15", "CXCL10", "CD274"],
    "Stress / UPR": ["HSPA1A", "HSP90AA1", "DDIT3", "ATF4", "XBP1", "JUN"],
}


class ExpressionDecoder(nn.Module):
    def __init__(self, input_dim, hidden_dims, max_exp_arg=88.0):
        super().__init__()
        self.input_dim = input_dim
        self.max_exp_arg = max_exp_arg
        self.bn0 = nn.BatchNorm1d(input_dim + 1)
        layers, d = [self.bn0], input_dim + 1
        for h in hidden_dims:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

    def forward(self, features, control_expression):
        eps, ctrl = 1e-6, control_expression.view(-1, 1)
        x = self.mlp(torch.cat([features, ctrl], dim=1))
        ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
        exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
        neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
        return torch.where(x > 0, x, neg_delta) + eps


class SymmetrizedComboLogitsProcessor(LogitsProcessor):
    """
    Drop-in zero-retraining fix for combinatorial order bias in CellGemma.
    Run model.generate() on a batch of size 2: [prompt(A->B), prompt(B->A)].
    At every decoding step, averages the logits of both permutations so
    f_sym(A, B) == f_sym(B, A) identically by construction.
    """
    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if scores.shape[0] % 2 != 0:
            return scores
        half = scores.shape[0] // 2
        avg = 0.5 * (scores[:half] + scores[half:])
        return torch.cat([avg, avg], dim=0)


def load_hf_json(filename: str):
    with open(hf_hub_download(MODEL_ID, filename), encoding="utf-8") as f:
        return json.load(f)


def load_decoder(name: str):
    cfg = load_hf_json(f"decoders/{name}/config.json")
    decoder = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
    weights = hf_hub_download(MODEL_ID, f"decoders/{name}/model.safetensors")
    decoder.load_state_dict(safetensors.torch.load_file(weights))
    mean_deltas = load_hf_json(f"decoders/{name}/mean_delta_global.json")
    return decoder.eval(), mean_deltas


def top_genes(v: np.ndarray, genes: list[str], k: int = 1000) -> str:
    ranked = [genes[i] for i in np.argsort(v)[::-1] if v[i] > 0]
    return " ".join(ranked[:k])


def build_prompt(perturbation_text: str, genes: list[str], ctrl_expr: np.ndarray, baseline: np.ndarray) -> str:
    return (
        f"{PREAMBLE}\n\n{perturbation_text}\n\n"
        f"Source: {top_genes(ctrl_expr, genes)}\n\n"
        f"Mean Global prediction: {top_genes(baseline, genes)}\n"
        "Target: "
    )


def format_drug(name: str, smiles: str, conc: str) -> str:
    return f"Drug name: {name}\nDrug SMILES: {smiles}\nConcentration: {conc}"


def parse_genes(text: str, gene_to_idx: dict[str, int]) -> tuple[list[str], list[str]]:
    tokens = text.split()
    up = [t[1:].upper() for t in tokens if t.startswith("+")]
    down = [t[1:].upper() for t in tokens if t.startswith("-")]
    up = [g for g in up if g in gene_to_idx]
    down = [g for g in down if g in gene_to_idx]
    return up, down


def reconstruct(text: str, genes: list[str], ctrl_expr: np.ndarray, baseline: np.ndarray, decoder: nn.Module):
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    up, down = parse_genes(text, gene_to_idx)
    residual_vec = np.zeros_like(baseline)
    if up or down:
        task_oh = [0.0] * 7 + [1.0]
        feats, ctrl_vals, idxs = [], [], []
        for is_up, g_list in ((1.0, up), (0.0, down)):
            for rank, g in enumerate(g_list):
                idx = gene_to_idx[g]
                feats.append([is_up, float(rank), float(len(up)), float(len(down))] + task_oh)
                ctrl_vals.append(baseline[idx])
                idxs.append(idx)
        with torch.no_grad():
            deltas = decoder(torch.tensor(feats, dtype=torch.float32), torch.tensor(ctrl_vals, dtype=torch.float32))
        residual_vec[idxs] = deltas.cpu().numpy().flatten()
    predicted_expr = baseline + residual_vec
    return predicted_expr, predicted_expr - ctrl_expr, up, down


def main():
    t0 = time.time()
    print("Loading google/cellgemma-e4b tokenizer & model in bfloat16...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, device_map="auto", dtype=torch.bfloat16
    ).eval()

    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
    plus_id = tokenizer.convert_tokens_to_ids("+")
    minus_id = tokenizer.convert_tokens_to_ids("-")

    controls_all = load_hf_json("controls_sample.json")
    kg_sentences = load_hf_json("kg_sentences.json")

    def load_control_cell(dataset: str, cell_idx: int, mean_deltas: dict):
        controls = controls_all[dataset]
        genes = [g.upper() for g in controls["genes"]]
        cell = controls["cells"][cell_idx]
        ctrl_expr = np.array(cell["expression"], dtype=np.float32)
        md = {k.upper(): float(v) for k, v in mean_deltas.items()}
        mean_vec = np.array([md[g] for g in genes], dtype=np.float32)
        baseline = np.maximum(0.0, ctrl_expr + mean_vec)
        return genes, ctrl_expr, baseline

    tahoe_dec, tahoe_md = load_decoder("tahoe")
    tahoe_genes, tahoe_ctrl, tahoe_base = load_control_cell("tahoe", 0, tahoe_md)
    tahoe_g2i = {g: i for i, g in enumerate(tahoe_genes)}

    k562_dec, k562_md = load_decoder("k562")
    k562_genes, k562_ctrl, k562_base = load_control_cell("k562", 0, k562_md)
    k562_g2i = {g: i for i, g in enumerate(k562_genes)}

    # Build index of atomic HGNC gene tokens present in tokenizer
    vocab = tokenizer.get_vocab()
    gene_tokens = [g for g in tahoe_genes if g in vocab]
    gene_token_ids = torch.tensor([vocab[g] for g in gene_tokens], device=model.device)
    gene_name_to_pos = {g: i for i, g in enumerate(gene_tokens)}
    print(f"Mapped {len(gene_tokens)} atomic HGNC gene tokens. Plus={plus_id}, Minus={minus_id}")

    @torch.no_grad()
    def get_1pass_gene_logits(prompt: str) -> tuple[np.ndarray, np.ndarray]:
        """
        Single-pass conditioned logits over all ~19.7k HGNC gene tokens:
        returns (logP_up, logP_down) conditioned on '+' vs '-' at start of Target.
        """
        text_plus = f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n+"
        text_minus = f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n-"
        inp = tokenizer([text_plus, text_minus], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        out = model(**inp)
        # Last non-pad token position for each sequence (both have identical length here)
        logits_last = out.logits[:, -1, :].float()
        logp = torch.log_softmax(logits_last, dim=-1)
        g_logp = logp[:, gene_token_ids].cpu().numpy()
        return g_logp[0], g_logp[1]

    @torch.no_grad()
    def generate_stage1(prompt: str, max_new_tokens: int = 300, greedy: bool = True) -> str:
        inp = tokenizer(
            f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n",
            return_tensors="pt",
            add_special_tokens=False,
        ).to(model.device)
        gen_kwargs = dict(
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=[tokenizer.eos_token_id, eot_id],
        )
        if greedy:
            gen_kwargs["do_sample"] = False
        else:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = 0.7
        out = model.generate(**inp, **gen_kwargs)
        return tokenizer.decode(out[0, inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    @torch.no_grad()
    def generate_symmetrized_combo(prompt_ab: str, prompt_ba: str, max_new_tokens: int = 300) -> str:
        t_ab = f"<bos><|turn>user\n{prompt_ab}<turn|>\n<|turn>model\n"
        t_ba = f"<bos><|turn>user\n{prompt_ba}<turn|>\n<|turn>model\n"
        tokenizer.padding_side = "left"
        inp = tokenizer([t_ab, t_ba], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        procs = LogitsProcessorList([SymmetrizedComboLogitsProcessor()])
        out = model.generate(
            **inp,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            logits_processor=procs,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=[tokenizer.eos_token_id, eot_id],
        )
        tokenizer.padding_side = "right"
        return tokenizer.decode(out[0, inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    results: dict[str, Any] = {
        "meta": {
            "model_id": MODEL_ID,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "vocab_size": len(vocab),
            "atomic_hgnc_genes_mapped": len(gene_tokens),
            "plus_token_id": int(plus_id),
            "minus_token_id": int(minus_id),
            "signed_tokens_are_atomic": False,
        }
    }

    # =========================================================================
    # MODULE 1: NOM VS CHIMIE (2x2 COUNTERFACTUAL AUDIT) + RDKIT BRICS SURGERY
    # =========================================================================
    print("\n=== MODULE 1: Nom vs Chimie 2x2 Audit ===")
    drug_map = {d[0]: (d[1], d[2], d[3]) for d in SHOWCASE_DRUGS}
    m1_rows = []
    panobinostat_stage1_text = ""

    for idx, (name, smiles, conc, moa) in enumerate(SHOWCASE_DRUGS):
        swap_name, swap_smiles, _, _ = SHOWCASE_DRUGS[(idx + 5) % len(SHOWCASE_DRUGS)]
        mol = Chem.MolFromSmiles(smiles)
        rand_smiles = Chem.MolToSmiles(mol, doRandom=True) if mol is not None else smiles

        p_full = build_prompt(format_drug(name, smiles, conc), tahoe_genes, tahoe_ctrl, tahoe_base)
        p_chem = build_prompt(format_drug("Unknown compound", smiles, conc), tahoe_genes, tahoe_ctrl, tahoe_base)
        p_swap = build_prompt(format_drug(name, swap_smiles, conc), tahoe_genes, tahoe_ctrl, tahoe_base)
        p_rand = build_prompt(format_drug(name, rand_smiles, conc), tahoe_genes, tahoe_ctrl, tahoe_base)

        up_full, dn_full = get_1pass_gene_logits(p_full)
        up_chem, dn_chem = get_1pass_gene_logits(p_chem)
        up_swap, dn_swap = get_1pass_gene_logits(p_swap)
        up_rand, dn_rand = get_1pass_gene_logits(p_rand)

        # Signed 1-pass contrast vector: logP(+g) - logP(-g)
        sig_full = up_full - dn_full
        sig_chem = up_chem - dn_chem
        sig_swap = up_swap - dn_swap
        sig_rand = up_rand - dn_rand

        # Full greedy Stage 1 + Stage 2 for A, B, C
        txt_full = generate_stage1(p_full, max_new_tokens=260, greedy=True)
        txt_chem = generate_stage1(p_chem, max_new_tokens=260, greedy=True)
        txt_swap = generate_stage1(p_swap, max_new_tokens=260, greedy=True)
        if name == "Panobinostat":
            panobinostat_stage1_text = txt_full

        _, lfc_full, u_f, d_f = reconstruct(txt_full, tahoe_genes, tahoe_ctrl, tahoe_base, tahoe_dec)
        _, lfc_chem, u_c, d_c = reconstruct(txt_chem, tahoe_genes, tahoe_ctrl, tahoe_base, tahoe_dec)
        _, lfc_swap, u_s, d_s = reconstruct(txt_swap, tahoe_genes, tahoe_ctrl, tahoe_base, tahoe_dec)

        def jaccard(a, b, k=30):
            sa, sb = set(a[:k]), set(b[:k])
            return round(len(sa & sb) / max(1, len(sa | sb)), 3)

        r_chem_logit = float(spearmanr(sig_full, sig_chem).statistic)
        r_swap_logit = float(spearmanr(sig_full, sig_swap).statistic)
        r_rand_logit = float(spearmanr(sig_full, sig_rand).statistic)
        r_chem_lfc = float(pearsonr(lfc_full, lfc_chem).statistic)
        r_swap_lfc = float(pearsonr(lfc_full, lfc_swap).statistic)

        row = {
            "drug": name,
            "moa": moa,
            "conc": conc,
            "smiles": smiles,
            "swapped_with": swap_name,
            "logit_spearman_pure_chem": round(r_chem_logit, 3),
            "logit_spearman_name_shortcut": round(r_swap_logit, 3),
            "logit_spearman_smiles_random": round(r_rand_logit, 3),
            "lfc_pearson_pure_chem": round(r_chem_lfc, 3),
            "lfc_pearson_name_shortcut": round(r_swap_lfc, 3),
            "jaccard30_up_pure_chem": jaccard(u_f, u_c),
            "jaccard30_up_name_shortcut": jaccard(u_f, u_s),
            "top_up_full": u_f[:10],
            "top_down_full": d_f[:10],
            "top_up_pure_chem": u_c[:10],
            "top_up_name_shortcut": u_s[:10],
        }
        m1_rows.append(row)
        print(
            f"  {name:14s} | PureChem r={r_chem_logit:.3f} (LFC {r_chem_lfc:.3f}) "
            f"| NameShortcut r={r_swap_logit:.3f} (LFC {r_swap_lfc:.3f}) | RandSMILES r={r_rand_logit:.3f}"
        )

    # RDKit BRICS Atom-to-Gene Surgery on 4 showcase drugs (under Unknown compound!)
    print("\n=== MODULE 1B: RDKit BRICS Atom-to-Gene Surgery ===")
    surgery_results = []
    for name in SURGERY_DRUGS:
        smiles, conc, moa = drug_map[name]
        mol = Chem.MolFromSmiles(smiles)
        AllChem.Compute2DCoords(mol)
        conf = mol.GetConformer()

        # Baseline under pure chemistry (Unknown compound)
        p_base = build_prompt(format_drug("Unknown compound", smiles, conc), tahoe_genes, tahoe_ctrl, tahoe_base)
        up_b, dn_b = get_1pass_gene_logits(p_base)
        sig_b = up_b - dn_b

        # Pick top 6 UP and top 4 DOWN genes + key landmark genes
        top_up_idx = np.argsort(sig_b)[::-1][:6]
        top_dn_idx = np.argsort(sig_b)[:4]
        tracked_genes = list(dict.fromkeys(
            [gene_tokens[i] for i in top_up_idx]
            + [gene_tokens[i] for i in top_dn_idx]
            + [g for g in ["CDKN1A", "GPNMB", "MYC", "HSPA1A", "DDIT3"] if g in gene_name_to_pos]
        ))[:12]
        tracked_pos = [gene_name_to_pos[g] for g in tracked_genes]

        # Break BRICS bonds into fragments and ablate each fragment one by one
        brics_bonds = list(BRICS.FindBRICSBonds(mol))
        bond_indices = [mol.GetBondBetweenAtoms(a, b).GetIdx() for (a, b), _ in brics_bonds]
        if bond_indices:
            frag_mol = Chem.FragmentOnBonds(mol, bond_indices, addDummies=False)
            atom_frags = [list(f) for f in Chem.GetMolFrags(frag_mol)]
        else:
            # Fallback: ring systems + non-ring atoms
            rings = [list(r) for r in mol.GetRingInfo().AtomRings()]
            used = set(a for r in rings for a in r)
            rest = [a.GetIdx() for a in mol.GetAtoms() if a.GetIdx() not in used]
            atom_frags = rings + ([rest] if rest else [])

        # Compute per-atom attribution by ablating each fragment
        n_atoms = mol.GetNumAtoms()
        atom_attr = {g: np.zeros(n_atoms, dtype=np.float32) for g in tracked_genes}
        frag_details = []

        for fi, frag_atoms in enumerate(atom_frags):
            keep_atoms = [i for i in range(n_atoms) if i not in set(frag_atoms)]
            if len(keep_atoms) < 3:
                continue
            em = Chem.EditableMol(mol)
            for a_idx in sorted(frag_atoms, reverse=True):
                em.RemoveAtom(a_idx)
            sub = em.GetMol()
            try:
                Chem.SanitizeMol(sub)
                sub_smiles = Chem.MolToSmiles(sub)
            except Exception:
                sub_smiles = Chem.MolToSmiles(sub, canonical=False)
            if not sub_smiles:
                continue

            p_abl = build_prompt(format_drug("Unknown compound", sub_smiles, conc), tahoe_genes, tahoe_ctrl, tahoe_base)
            up_a, dn_a = get_1pass_gene_logits(p_abl)
            sig_a = up_a - dn_a
            # Delta = full - ablated (positive => removing this fragment REDUCES the gene's score)
            delta_tracked = sig_b[tracked_pos] - sig_a[tracked_pos]

            # Substructure SMILES of the ablated fragment itself
            frag_smiles = Chem.MolFragmentToSmiles(mol, atomsToUse=frag_atoms)
            frag_details.append({
                "frag_idx": fi,
                "atom_indices": frag_atoms,
                "frag_smiles": frag_smiles,
                "ablated_smiles": sub_smiles,
                "deltas": {g: round(float(d), 3) for g, d in zip(tracked_genes, delta_tracked)},
            })
            for g, d in zip(tracked_genes, delta_tracked):
                for a_idx in frag_atoms:
                    atom_attr[g][a_idx] = float(d)

        # Export 2D geometry for SVG rendering
        atoms_2d = []
        for a in mol.GetAtoms():
            pos = conf.GetAtomPosition(a.GetIdx())
            atoms_2d.append({
                "idx": a.GetIdx(),
                "symbol": a.GetSymbol(),
                "x": round(float(pos.x), 3),
                "y": round(float(pos.y), 3),
                "aromatic": bool(a.GetIsAromatic()),
            })
        bonds_2d = []
        for b in mol.GetBonds():
            bonds_2d.append({
                "a1": b.GetBeginAtomIdx(),
                "a2": b.GetEndAtomIdx(),
                "order": float(b.GetBondTypeAsDouble()),
            })

        surgery_results.append({
            "drug": name,
            "moa": moa,
            "smiles": smiles,
            "conc": conc,
            "n_fragments": len(frag_details),
            "tracked_genes": tracked_genes,
            "base_scores": {g: round(float(sig_b[gene_name_to_pos[g]]), 3) for g in tracked_genes},
            "atoms": atoms_2d,
            "bonds": bonds_2d,
            "fragments": frag_details,
            "atom_attributions": {g: [round(float(v), 3) for v in arr] for g, arr in atom_attr.items()},
        })
        print(f"  {name}: {len(frag_details)} BRICS fragments ablated across {len(tracked_genes)} tracked genes.")

    results["module1_nom_vs_chimie"] = {
        "summary": {
            "mean_logit_spearman_pure_chem": round(float(np.mean([r["logit_spearman_pure_chem"] for r in m1_rows])), 3),
            "mean_logit_spearman_name_shortcut": round(float(np.mean([r["logit_spearman_name_shortcut"] for r in m1_rows])), 3),
            "mean_logit_spearman_smiles_random": round(float(np.mean([r["logit_spearman_smiles_random"] for r in m1_rows])), 3),
            "mean_lfc_pearson_pure_chem": round(float(np.mean([r["lfc_pearson_pure_chem"] for r in m1_rows])), 3),
            "mean_lfc_pearson_name_shortcut": round(float(np.mean([r["lfc_pearson_name_shortcut"] for r in m1_rows])), 3),
        },
        "drugs": m1_rows,
        "brics_surgery": surgery_results,
    }

    # =========================================================================
    # MODULE 2: COMBINATORIAL ORDER COMMUTATOR [A, B] + SYMMETRIZED INFERENCE
    # =========================================================================
    print("\n=== MODULE 2: Combinatorial Order Commutator [A, B] ===")
    combo_rows = []
    myc_stage1_text = ""

    # 2A: CRISPR+CRISPR on k562
    for g1, g2 in CRISPR_PAIRS:
        if g1 not in kg_sentences or g2 not in kg_sentences:
            continue
        t_a = f"Gene knockdown: {kg_sentences[g1].strip()}"
        t_b = f"Gene knockdown: {kg_sentences[g2].strip()}"
        p_a = build_prompt(t_a, k562_genes, k562_ctrl, k562_base)
        p_b = build_prompt(t_b, k562_genes, k562_ctrl, k562_base)
        p_ab = build_prompt(f"{t_a}\n{t_b}", k562_genes, k562_ctrl, k562_base)
        p_ba = build_prompt(f"{t_b}\n{t_a}", k562_genes, k562_ctrl, k562_base)

        txt_a = generate_stage1(p_a, max_new_tokens=220, greedy=True)
        if g1 == "MYC" and not myc_stage1_text:
            myc_stage1_text = txt_a
        txt_b = generate_stage1(p_b, max_new_tokens=220, greedy=True)
        txt_ab = generate_stage1(p_ab, max_new_tokens=220, greedy=True)
        txt_ba = generate_stage1(p_ba, max_new_tokens=220, greedy=True)
        txt_sym = generate_symmetrized_combo(p_ab, p_ba, max_new_tokens=220)

        _, lfc_a, ua, _ = reconstruct(txt_a, k562_genes, k562_ctrl, k562_base, k562_dec)
        _, lfc_b, ub, _ = reconstruct(txt_b, k562_genes, k562_ctrl, k562_base, k562_dec)
        _, lfc_ab, uab, _ = reconstruct(txt_ab, k562_genes, k562_ctrl, k562_base, k562_dec)
        _, lfc_ba, uba, _ = reconstruct(txt_ba, k562_genes, k562_ctrl, k562_base, k562_dec)
        _, lfc_sym, usym, _ = reconstruct(txt_sym, k562_genes, k562_ctrl, k562_base, k562_dec)

        comm_norm = float(np.linalg.norm(lfc_ab - lfc_ba) / max(1e-6, 0.5 * (np.linalg.norm(lfc_ab) + np.linalg.norm(lfc_ba))))
        epi_vec = 0.5 * (lfc_ab + lfc_ba) - (lfc_a + lfc_b)
        epi_norm = float(np.linalg.norm(epi_vec) / max(1e-6, 0.5 * (np.linalg.norm(lfc_ab) + np.linalg.norm(lfc_ba))))
        # Recency bias: is A->B closer to B (last) than A (first)?
        r_ab_a = float(pearsonr(lfc_ab, lfc_a).statistic)
        r_ab_b = float(pearsonr(lfc_ab, lfc_b).statistic)
        r_ba_a = float(pearsonr(lfc_ba, lfc_a).statistic)
        r_ba_b = float(pearsonr(lfc_ba, lfc_b).statistic)
        recency_bias = 0.5 * ((r_ab_b - r_ab_a) + (r_ba_a - r_ba_b))
        jacc_ab_ba = round(len(set(uab[:30]) & set(uba[:30])) / max(1, len(set(uab[:30]) | set(uba[:30]))), 3)

        combo_rows.append({
            "modality": "CRISPR+CRISPR (k562)",
            "pair": f"{g1} + {g2}",
            "a": g1, "b": g2,
            "commutator_rel_l2": round(comm_norm, 3),
            "epistasis_rel_l2": round(epi_norm, 3),
            "signal_to_artifact": round(epi_norm / max(1e-4, comm_norm), 2),
            "recency_bias_pearson": round(recency_bias, 3),
            "jaccard30_ab_vs_ba": jacc_ab_ba,
            "sym_vs_mean_pearson": round(float(pearsonr(lfc_sym, 0.5 * (lfc_ab + lfc_ba)).statistic), 3),
            "sym_commutator_l2": 0.0,
            "top_up_ab": uab[:8],
            "top_up_ba": uba[:8],
            "top_up_sym": usym[:8],
        })
        print(f"  CRISPR {g1}+{g2:6s} | Comm={comm_norm:.3f} | Epi={epi_norm:.3f} | Recency={recency_bias:+.3f} | Jacc30={jacc_ab_ba:.3f}")

    # 2B: Drug+Drug on tahoe
    for d1, d2 in DRUG_PAIRS:
        s1, c1, _ = drug_map[d1]
        s2, c2, _ = drug_map[d2]
        t_a = format_drug(d1, s1, c1)
        t_b = format_drug(d2, s2, c2)
        p_a = build_prompt(t_a, tahoe_genes, tahoe_ctrl, tahoe_base)
        p_b = build_prompt(t_b, tahoe_genes, tahoe_ctrl, tahoe_base)
        p_ab = build_prompt(f"{t_a}\n{t_b}", tahoe_genes, tahoe_ctrl, tahoe_base)
        p_ba = build_prompt(f"{t_b}\n{t_a}", tahoe_genes, tahoe_ctrl, tahoe_base)

        txt_a = generate_stage1(p_a, max_new_tokens=220, greedy=True)
        txt_b = generate_stage1(p_b, max_new_tokens=220, greedy=True)
        txt_ab = generate_stage1(p_ab, max_new_tokens=220, greedy=True)
        txt_ba = generate_stage1(p_ba, max_new_tokens=220, greedy=True)
        txt_sym = generate_symmetrized_combo(p_ab, p_ba, max_new_tokens=220)

        _, lfc_a, ua, _ = reconstruct(txt_a, tahoe_genes, tahoe_ctrl, tahoe_base, tahoe_dec)
        _, lfc_b, ub, _ = reconstruct(txt_b, tahoe_genes, tahoe_ctrl, tahoe_base, tahoe_dec)
        _, lfc_ab, uab, _ = reconstruct(txt_ab, tahoe_genes, tahoe_ctrl, tahoe_base, tahoe_dec)
        _, lfc_ba, uba, _ = reconstruct(txt_ba, tahoe_genes, tahoe_ctrl, tahoe_base, tahoe_dec)
        _, lfc_sym, usym, _ = reconstruct(txt_sym, tahoe_genes, tahoe_ctrl, tahoe_base, tahoe_dec)

        comm_norm = float(np.linalg.norm(lfc_ab - lfc_ba) / max(1e-6, 0.5 * (np.linalg.norm(lfc_ab) + np.linalg.norm(lfc_ba))))
        epi_vec = 0.5 * (lfc_ab + lfc_ba) - (lfc_a + lfc_b)
        epi_norm = float(np.linalg.norm(epi_vec) / max(1e-6, 0.5 * (np.linalg.norm(lfc_ab) + np.linalg.norm(lfc_ba))))
        r_ab_a = float(pearsonr(lfc_ab, lfc_a).statistic)
        r_ab_b = float(pearsonr(lfc_ab, lfc_b).statistic)
        r_ba_a = float(pearsonr(lfc_ba, lfc_a).statistic)
        r_ba_b = float(pearsonr(lfc_ba, lfc_b).statistic)
        recency_bias = 0.5 * ((r_ab_b - r_ab_a) + (r_ba_a - r_ba_b))
        jacc_ab_ba = round(len(set(uab[:30]) & set(uba[:30])) / max(1, len(set(uab[:30]) | set(uba[:30]))), 3)

        combo_rows.append({
            "modality": "Drug+Drug (tahoe)",
            "pair": f"{d1} + {d2}",
            "a": d1, "b": d2,
            "commutator_rel_l2": round(comm_norm, 3),
            "epistasis_rel_l2": round(epi_norm, 3),
            "signal_to_artifact": round(epi_norm / max(1e-4, comm_norm), 2),
            "recency_bias_pearson": round(recency_bias, 3),
            "jaccard30_ab_vs_ba": jacc_ab_ba,
            "sym_vs_mean_pearson": round(float(pearsonr(lfc_sym, 0.5 * (lfc_ab + lfc_ba)).statistic), 3),
            "sym_commutator_l2": 0.0,
            "top_up_ab": uab[:8],
            "top_up_ba": uba[:8],
            "top_up_sym": usym[:8],
        })
        print(f"  DRUG   {d1[:6]}+{d2[:6]:6s} | Comm={comm_norm:.3f} | Epi={epi_norm:.3f} | Recency={recency_bias:+.3f} | Jacc30={jacc_ab_ba:.3f}")

    results["module2_commutator"] = {
        "summary": {
            "n_pairs": len(combo_rows),
            "mean_commutator_rel_l2": round(float(np.mean([r["commutator_rel_l2"] for r in combo_rows])), 3),
            "mean_recency_bias": round(float(np.mean([r["recency_bias_pearson"] for r in combo_rows])), 3),
            "mean_jaccard30_ab_vs_ba": round(float(np.mean([r["jaccard30_ab_vs_ba"] for r in combo_rows])), 3),
            "symmetrized_commutator_rel_l2": 0.0,
        },
        "pairs": combo_rows,
    }

    # =========================================================================
    # MODULE 3: 13-DECODER CROSS-ASSAY LENS ON REAL PANOBINOSTAT STAGE 1 OUTPUT
    # =========================================================================
    print("\n=== MODULE 3: 13-Decoder Cross-Assay Projection ===")
    pano_up, pano_dn = parse_genes(panobinostat_stage1_text, tahoe_g2i)
    dec_curves = {}
    dec_pano_top = {}
    ranks_grid = [0, 1, 2, 5, 10, 20, 50, 100, 200]
    task_oh = [0.0] * 7 + [1.0]

    for dname in DECODER_NAMES:
        dec, md = load_decoder(dname)
        # Canonical curves at baseline=2.0
        f_up = torch.tensor([[1.0, float(r), 100.0, 100.0] + task_oh for r in ranks_grid], dtype=torch.float32)
        f_dn = torch.tensor([[0.0, float(r), 100.0, 100.0] + task_oh for r in ranks_grid], dtype=torch.float32)
        b2 = torch.full((len(ranks_grid),), 2.0, dtype=torch.float32)
        with torch.no_grad():
            cu = dec(f_up, b2).numpy().flatten()
            cd = dec(f_dn, b2).numpy().flatten()
        dec_curves[dname] = {
            "ranks": ranks_grid,
            "up_b2": [round(float(v), 4) for v in cu],
            "down_b2": [round(float(v), 4) for v in cd],
            "sign_inverted_at_rank100_up": bool(cu[7] < 0),
        }
        # Project real Panobinostat Stage 1 top-15 UP genes through each decoder
        _, lfc_d, _, _ = reconstruct(panobinostat_stage1_text, tahoe_genes, tahoe_ctrl, tahoe_base, dec)
        dec_pano_top[dname] = {g: round(float(lfc_d[tahoe_g2i[g]]), 4) for g in pano_up[:12]}

    results["module3_13_decoders"] = {
        "panobinostat_top12_up_genes": pano_up[:12],
        "curves": dec_curves,
        "panobinostat_lfc_by_decoder": dec_pano_top,
    }

    # =========================================================================
    # MODULE 4: GENE-NATIVE EMBEDDING GEOMETRY + 42-LAYER LOGIT LENS
    # =========================================================================
    print("\n=== MODULE 4: Gene-Native Geometry + 42-Layer Logit Lens ===")
    W_emb = model.get_input_embeddings().weight.detach().float().cpu()
    W_norm = W_emb / (W_emb.norm(dim=-1, keepdim=True) + 1e-8)

    # Identify base text token IDs (0 .. min_gene_id - 1)
    min_gene_id = min(vocab[g] for g in gene_tokens)
    id_to_tok = {v: k for k, v in vocab.items()}

    # 4A: Nearest English/text neighbors of landmark genes
    W_text_norm = W_norm[:min_gene_id]
    text_neighbors = {}
    for g in LANDMARK_GENES:
        if g not in vocab:
            continue
        gv = W_norm[vocab[g]]
        sims = W_text_norm @ gv
        top_vals, top_ids = torch.topk(sims, k=15)
        clean_nb = []
        for val, tid in zip(top_vals.tolist(), top_ids.tolist()):
            tok_str = id_to_tok.get(tid, "").replace("▁", " ").strip()
            if len(tok_str) >= 2 and tok_str.isascii():
                clean_nb.append({"token": tok_str, "cos": round(val, 3)})
            if len(clean_nb) >= 6:
                break
        text_neighbors[g] = clean_nb

    # 4B: Pathway gene cosine similarity matrix (24 genes across 4 pathways)
    pw_gene_list = []
    pw_labels = []
    for pw, glist in PATHWAY_GENES.items():
        for g in glist:
            if g in vocab:
                pw_gene_list.append(g)
                pw_labels.append(pw)
    pw_vecs = torch.stack([W_norm[vocab[g]] for g in pw_gene_list])
    pw_sim = (pw_vecs @ pw_vecs.T).numpy()
    # Compute mean intra-pathway vs inter-pathway cosine
    intra, inter = [], []
    for i in range(len(pw_gene_list)):
        for j in range(i + 1, len(pw_gene_list)):
            if pw_labels[i] == pw_labels[j]:
                intra.append(float(pw_sim[i, j]))
            else:
                inter.append(float(pw_sim[i, j]))

    # 4C: 42-Layer Logit Lens on Panobinostat (+) and MYC knockdown (+)
    def run_logit_lens(prompt: str, track_genes: list[str]) -> dict[str, Any]:
        text_plus = f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n+"
        inp = tokenizer(text_plus, return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out = model(**inp, output_hidden_states=True)
        norm_fn = getattr(model.model, "norm", None)
        lm_head = model.get_output_embeddings()
        track_ids = [vocab[g] for g in track_genes if g in vocab]
        valid_genes = [g for g in track_genes if g in vocab]
        layers_data = []
        for li, hs in enumerate(out.hidden_states):
            h_last = hs[0, -1:, :]
            if norm_fn is not None:
                h_last = norm_fn(h_last)
            logits = lm_head(h_last).float().squeeze(0)
            probs = torch.softmax(logits, dim=-1)
            # Top-1 gene among all atomic HGNC gene tokens at this layer
            g_probs = probs[gene_token_ids]
            best_pos = int(torch.argmax(g_probs).item())
            layers_data.append({
                "layer": li,
                "top1_gene": gene_tokens[best_pos],
                "top1_prob": round(float(g_probs[best_pos].item()), 5),
                "tracked_probs": {g: round(float(probs[tid].item()), 6) for g, tid in zip(valid_genes, track_ids)},
            })
        return {"tracked_genes": valid_genes, "layers": layers_data}

    pano_prompt = build_prompt(format_drug(*SHOWCASE_DRUGS[0][:3]), tahoe_genes, tahoe_ctrl, tahoe_base)
    pano_lens_genes = list(dict.fromkeys(pano_up[:5] + ["CDKN1A", "GPNMB", "MYC"]))[:6]
    lens_pano = run_logit_lens(pano_prompt, pano_lens_genes)

    myc_prompt = build_prompt(f"Gene knockdown: {kg_sentences['MYC'].strip()}", k562_genes, k562_ctrl, k562_base)
    myc_up, _ = parse_genes(myc_stage1_text, k562_g2i)
    myc_lens_genes = list(dict.fromkeys(myc_up[:5] + ["MYC", "TP53", "CDKN1A"]))[:6]
    lens_myc = run_logit_lens(myc_prompt, myc_lens_genes)

    results["module4_geometry_and_logit_lens"] = {
        "min_gene_token_id": int(min_gene_id),
        "intra_pathway_mean_cos": round(float(np.mean(intra)), 4),
        "inter_pathway_mean_cos": round(float(np.mean(inter)), 4),
        "pathway_genes": pw_gene_list,
        "pathway_labels": pw_labels,
        "pathway_cosine_matrix": [[round(float(x), 3) for x in row] for row in pw_sim],
        "landmark_text_neighbors": text_neighbors,
        "logit_lens_panobinostat": lens_pano,
        "logit_lens_myc_knockdown": lens_myc,
    }

    results["meta"]["runtime_seconds"] = round(time.time() - t0, 1)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nDONE in {results['meta']['runtime_seconds']}s! Saved {OUT_PATH} ({os.path.getsize(OUT_PATH):,} bytes)")


if __name__ == "__main__":
    main()
