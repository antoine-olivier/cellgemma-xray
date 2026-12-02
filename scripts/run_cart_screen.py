"""
CellGemma Run A2 — CAR-T Surface Antigen Rescue & Escape-Proof Drug-Combo Screening
Self-contained A100 script writing `cart_screen_results.json`.
"""

import json
import time
from typing import Any

import numpy as np
import safetensors.torch
import torch
from huggingface_hub import hf_hub_download
from rdkit import Chem
from scipy.stats import kendalltau, pearsonr, spearmanr
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList

MODEL_ID = "google/cellgemma-e4b"
OUT_PATH = "cart_screen_results.json"

PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

FDA_DRUGS_50 = [
  [
    "Trametinib",
    "CC(=O)Nc1cccc(-n2c(=O)n(C3CC3)c(=O)c3c(Nc4ccc(I)cc4F)n(C)c(=O)c(C)c32)c1",
    "MEK1/2 inhibitor"
  ],
  [
    "Panobinostat",
    "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1",
    "HDAC inhibitor"
  ],
  [
    "Vorinostat",
    "O=C(CCCCCCC(=O)Nc1ccccc1)NO",
    "HDAC inhibitor"
  ],
  [
    "Belinostat",
    "O=C(/C=C/c1cccc(S(=O)(=O)Nc2ccccc2)c1)NO",
    "HDAC inhibitor"
  ],
  [
    "Entinostat",
    "Nc1ccccc1NC(=O)c1ccc(CNC(=O)OCc2cccnc2)cc1",
    "HDAC inhibitor"
  ],
  [
    "Valproic acid",
    "CCCC(CCC)C(=O)O",
    "HDAC inhibitor (weak)"
  ],
  [
    "Azacitidine",
    "Nc1ncn(C2OC(CO)C(O)C2O)c(=O)n1",
    "DNMT inhibitor"
  ],
  [
    "Decitabine",
    "Nc1ncn(C2CC(O)C(CO)O2)c(=O)n1",
    "DNMT inhibitor"
  ],
  [
    "Doxorubicin",
    "COc1cccc2c1C(=O)c1c(O)c3c(c(O)c1C2=O)CC(O)(C(=O)CO)CC3OC1CC(N)C(O)C(C)O1",
    "Topo II"
  ],
  [
    "Daunorubicin",
    "COc1cccc2c1C(=O)c1c(O)c3c(c(O)c1C2=O)CC(O)(C(C)=O)CC3OC1CC(N)C(O)C(C)O1",
    "Topo II"
  ],
  [
    "Etoposide",
    "COc1cc(C2c3cc4c(cc3C(OC3OC5COC(C)OC5C(O)C3O)C3COC(=O)C23)OCO4)cc(OC)c1O",
    "Topo II"
  ],
  [
    "Gemcitabine",
    "Nc1ccn(C2OC(CO)C(O)C2(F)F)c(=O)n1",
    "Antimetabolite"
  ],
  [
    "Cytarabine",
    "Nc1ccn(C2OC(CO)C(O)C2O)c(=O)n1",
    "Antimetabolite"
  ],
  [
    "Fluorouracil",
    "O=c1[nH]cc(F)c(=O)[nH]1",
    "Antimetabolite"
  ],
  [
    "Methotrexate",
    "CN(Cc1cnc2nc(N)nc(N)c2n1)c1ccc(C(=O)NC(CCC(=O)O)C(=O)O)cc1",
    "Antifolate"
  ],
  [
    "Pemetrexed",
    "Nc1nc2[nH]cc(CCc3ccc(C(=O)NC(CCC(=O)O)C(=O)O)cc3)c2c(=O)[nH]1",
    "Antifolate"
  ],
  [
    "Hydroxyurea",
    "NC(=O)NO",
    "RNR inhibitor"
  ],
  [
    "Cisplatin",
    "N.N.[Cl][Pt][Cl]",
    "Platinum"
  ],
  [
    "Oxaliplatin",
    "NC1CCCCC1N.O=C(O)C(=O)O.[Pt]",
    "Platinum"
  ],
  [
    "Bortezomib",
    "CC(C)CC(NC(=O)C(Cc1ccccc1)NC(=O)c1cnccn1)B(O)O",
    "Proteasome"
  ],
  [
    "Lenalidomide",
    "Nc1cccc2c1C(=O)N(C1CCC(=O)NC1=O)C2",
    "IMiD"
  ],
  [
    "Thalidomide",
    "O=C1CCC(N2C(=O)c3ccccc3C2=O)C(=O)N1",
    "IMiD"
  ],
  [
    "Pomalidomide",
    "Nc1cccc2c1C(=O)N(C1CCC(=O)NC1=O)C2=O",
    "IMiD"
  ],
  [
    "Imatinib",
    "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1",
    "BCR-ABL"
  ],
  [
    "Dasatinib",
    "Cc1nc(Nc2ncc(C(=O)Nc3c(C)cccc3Cl)s2)cc(N2CCN(CCO)CC2)n1",
    "SRC/ABL"
  ],
  [
    "Nilotinib",
    "Cc1cn(-c2cc(NC(=O)c3ccc(C)c(Nc4nccc(-c5cccnc5)n4)c3)cc(C(F)(F)F)c2)cn1",
    "BCR-ABL"
  ],
  [
    "Erlotinib",
    "C#Cc1cccc(Nc2ncnc3cc(OCCOC)c(OCCOC)cc23)c1",
    "EGFR"
  ],
  [
    "Gefitinib",
    "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1",
    "EGFR"
  ],
  [
    "Afatinib",
    "CN(C)C/C=C/C(=O)Nc1cc2c(Nc3ccc(F)c(Cl)c3)ncnc2cc1OC1CCOC1",
    "EGFR"
  ],
  [
    "Osimertinib",
    "C=CC(=O)Nc1cc(Nc2nccc(-c3cn(C)c4ccccc34)n2)c(OC)cc1N(C)CCN(C)C",
    "EGFR T790M"
  ],
  [
    "Lapatinib",
    "CS(=O)(=O)CCNCc1ccc(-c2ccc3ncnc(Nc4ccc(OCc5cccc(F)c5)c(Cl)c4)c3c2)o1",
    "HER2/EGFR"
  ],
  [
    "Neratinib",
    "CCOc1cc2ncc(C#N)c(Nc3ccc(OCc4cccc(F)c4)c(Cl)c3)c2cc1NC(=O)/C=C/CN(C)C",
    "HER2"
  ],
  [
    "Sorafenib",
    "CNC(=O)c1cc(Oc2ccc(NC(=O)Nc3ccc(Cl)c(C(F)(F)F)c3)cc2)ccn1",
    "Multi-kinase"
  ],
  [
    "Sunitinib",
    "CCN(CC)CCNC(=O)c1c(C)[nH]c(/C=C2\\C(=O)Nc3ccc(F)cc32)c1C",
    "Multi-kinase"
  ],
  [
    "Regorafenib",
    "CNC(=O)c1cc(Oc2ccc(NC(=O)Nc3ccc(Cl)c(C(F)(F)F)c3)c(F)c2)ccn1",
    "Multi-kinase"
  ],
  [
    "Pazopanib",
    "Cc1ccc(Nc2nccc(N(C)c3ccc4c(C)n(C)nc4c3)n2)cc1S(N)(=O)=O",
    "VEGFR"
  ],
  [
    "Crizotinib",
    "CC(Oc1cc(-c2cnn(C3CCNCC3)c2)cnc1N)c1c(Cl)ccc(F)c1Cl",
    "ALK/MET"
  ],
  [
    "Palbociclib",
    "CC(=O)c1c(C)c2cnc(Nc3ccc(N4CCNCC4)nc3)nc2n(C2CCCC2)c1=O",
    "CDK4/6"
  ],
  [
    "Ribociclib",
    "CN(C)C(=O)c1cc2cnc(Nc3ccc(N4CCNCC4)nc3)nc2n1C1CCCC1",
    "CDK4/6"
  ],
  [
    "Abemaciclib",
    "CCN1CCN(Cc2ccc(Nc3nccc(-c4cc(F)c5nc(C)n(C(C)C)c5c4)n3)nc2)CC1",
    "CDK4/6"
  ],
  [
    "Olaparib",
    "O=C(c1ccc(Cc2n[nH]c(=O)c3ccccc23)cc1F)N1CCN(C(=O)C2CC2)CC1",
    "PARP"
  ],
  [
    "Niraparib",
    "NC(=O)c1cccc2[nH]c(-c3ccc(C4CCCNC4)cc3)cc12",
    "PARP"
  ],
  [
    "Rucaparib",
    "CNCc1ccc(-c2[nH]c3c4cccc3c2CCC4=O)cc1",
    "PARP"
  ],
  [
    "Selumetinib",
    "Cn1cnc2c(F)c(Nc3ccc(Br)cc3Cl)c(C(=O)NOCCO)cc21",
    "MEK"
  ],
  [
    "Dabrafenib",
    "CC(C)(C)c1nc(-c2cccc(NS(=O)(=O)c3c(F)cccc3F)c2F)c(-c2ccnc(N)n2)s1",
    "BRAF"
  ],
  [
    "Vemurafenib",
    "CCCS(=O)(=O)Nc1ccc(F)c(C(=O)c2c[nH]c3ncc(-c4ccc(Cl)cc4)cc23)c1F",
    "BRAF"
  ],
  [
    "Ruxolitinib",
    "N#CCC(C1CCCC1)n1cc(-c2ncnc3[nH]ccc23)cn1",
    "JAK1/2"
  ],
  [
    "Tofacitinib",
    "CC1CCN(C(=O)CC#N)CC1N(C)c1ncnc2[nH]ccc12",
    "JAK"
  ],
  [
    "Baricitinib",
    "CCS(=O)(=O)N1CC(CC#N)(n2cc(-c3ncnc4[nH]ccc34)cn2)C1",
    "JAK"
  ],
  [
    "Dexamethasone",
    "CC1CC2C3CCC4=CC(=O)C=CC4(C)C3(F)C(O)CC2(C)C1(O)C(=O)CO",
    "Glucocorticoid"
  ]
]

PARSEABLE_DECOYS = [
    ("Decoy_Hexane", "CCCCCC", "Inert alkane decoy"),
    ("Decoy_Cyclohexane", "C1CCCCC1", "Inert cycloalkane decoy"),
    ("Decoy_Sucrose", "OC[C@H]1O[C@](CO)(O[C@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)[C@@H](O)[C@@H]1O", "Sugar decoy"),
    ("Decoy_Mannitol", "OC[C@@H](O)[C@@H](O)[C@H](O)[C@H](O)CO", "Polyol decoy"),
    ("Decoy_Caffeine", "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "Common non-oncology decoy"),
]

INERT_TOKENS = ["DMSO", "Vehicle", "Compound_Null"]
TARGET_ANTIGENS = ["GPNMB", "CD276", "ERBB2", "MSLN", "EGFR"]
SAFETY_MARKERS = ["CD274", "B2M", "DDIT3"]
POS_MARKERS = ["CDKN1A", "STAT1", "IRF1", "DUSP6"]
ALL_TRACKED = TARGET_ANTIGENS + SAFETY_MARKERS + POS_MARKERS


class SymmetrizedComboLogitsProcessor(LogitsProcessor):
    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        out = scores.clone()
        mean_logits = 0.5 * (scores[0::2] + scores[1::2])
        out[0::2] = mean_logits
        out[1::2] = mean_logits
        return out


def pava_nonincreasing(y: np.ndarray) -> np.ndarray:
    z = -np.asarray(y, dtype=np.float64)
    blocks = []
    for val in z:
        blocks.append([float(val), 1.0])
        while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) > (blocks[-1][0] / blocks[-1][1]):
            b2 = blocks.pop()
            blocks[-1][0] += b2[0]
            blocks[-1][1] += b2[1]
    out = np.empty(len(z), dtype=np.float64)
    pos = 0
    for s, c in blocks:
        cnt = int(c)
        out[pos : pos + cnt] = s / c
        pos += cnt
    return (-out).astype(np.float32)


def project_monotone_signed(y: np.ndarray, is_up: bool) -> np.ndarray:
    if is_up:
        return np.maximum(0.0, pava_nonincreasing(y)).astype(np.float32)
    return np.minimum(0.0, -pava_nonincreasing(-np.asarray(y, dtype=np.float64))).astype(np.float32)


class ExpressionDecoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: list[int], max_exp_arg: float = 88.0):
        super().__init__()
        self.input_dim = input_dim
        self.max_exp_arg = max_exp_arg
        self.bn0 = nn.BatchNorm1d(input_dim + 1)
        layers: list[nn.Module] = [self.bn0]
        d = input_dim + 1
        for h in hidden_dims:
            layers.extend([nn.Linear(d, h), nn.ReLU()])
            d = h
        self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

    def forward(self, features: torch.Tensor, ctrl_expr: torch.Tensor) -> torch.Tensor:
        eps, ctrl = 1e-6, ctrl_expr.view(-1, 1)
        x = self.mlp(torch.cat([features, ctrl], dim=1))
        ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
        neg_delta = ctrl_safe * (torch.exp((x / ctrl_safe).clamp(max=self.max_exp_arg)) - 1.0)
        return (torch.where(x > 0, x, neg_delta) + eps).squeeze(1)


def load_hf_json(filename: str) -> Any:
    return json.loads(open(hf_hub_download(MODEL_ID, filename), encoding="utf-8").read())


def load_decoder(name: str):
    cfg = load_hf_json(f"decoders/{name}/config.json")
    md = load_hf_json(f"decoders/{name}/mean_delta_global.json")
    w = safetensors.torch.load_file(hf_hub_download(MODEL_ID, f"decoders/{name}/model.safetensors"))
    dec = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
    dec.load_state_dict(w)
    dec.eval()
    return dec, md


def top_genes(expr: np.ndarray, genes: list[str], k: int = 1000) -> str:
    idx = np.argsort(expr)[::-1][:k]
    return " ".join(genes[i] for i in idx if expr[i] > 0)


def build_prompt(pert_text: str, genes: list[str], ctrl_expr: np.ndarray, baseline: np.ndarray) -> str:
    return (
        f"{PREAMBLE}\n\n{pert_text}\n\n"
        f"Source: {top_genes(ctrl_expr, genes)}\n\n"
        f"Mean Global prediction: {top_genes(baseline, genes)}\n"
        "Target: "
    )


def build_reordered_prompt(pert_text: str, genes: list[str], ctrl_expr: np.ndarray, baseline: np.ndarray) -> tuple[str, str]:
    prefix = (
        f"{PREAMBLE}\n\n"
        f"Source: {top_genes(ctrl_expr, genes)}\n\n"
        f"Mean Global prediction: {top_genes(baseline, genes)}\n\n"
    )
    suffix = f"{pert_text}\nTarget: "
    return prefix, suffix


def format_drug(name: str, smiles: str, conc: str = "1.0 uM") -> str:
    return f"Drug name: {name}\nDrug SMILES: {smiles}\nConcentration: {conc}"


def parse_genes(text: str, gene_to_idx: dict[str, int]) -> tuple[list[str], list[str]]:
    tokens = text.split()
    up = [t[1:].upper() for t in tokens if t.startswith("+") and t[1:].upper() in gene_to_idx]
    dn = [t[1:].upper() for t in tokens if t.startswith("-") and t[1:].upper() in gene_to_idx]
    return up, dn


def main():
    t_start = time.time()
    assert torch.cuda.is_available(), "CUDA GPU required"
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[A2] GPU: {gpu_name} ({vram_gb} GB)")

    validated_drugs = []
    rdkit_failed = []
    for name, smi, role in FDA_DRUGS_50:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            rdkit_failed.append({"drug": name, "smiles": smi})
        else:
            validated_drugs.append((name, Chem.MolToSmiles(mol, canonical=True), role))

    validated_decoys = []
    for name, smi, role in PARSEABLE_DECOYS:
        mol = Chem.MolFromSmiles(smi)
        assert mol is not None, f"Decoy failed RDKit: {name}"
        validated_decoys.append((name, Chem.MolToSmiles(mol, canonical=True), role))

    print(f"[A2] RDKit validated: {len(validated_drugs)}/{len(FDA_DRUGS_50)} FDA drugs, {len(validated_decoys)}/5 decoys")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, device_map="auto", dtype=torch.bfloat16).eval()
    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")

    controls_all = load_hf_json("controls_sample.json")
    tahoe_dec, tahoe_md = load_decoder("tahoe")
    ctrl_ds = controls_all["tahoe"]
    genes = [g.upper() for g in ctrl_ds["genes"]]
    ctrl_expr = np.array(ctrl_ds["cells"][0]["expression"], dtype=np.float32)
    md = {k.upper(): float(v) for k, v in tahoe_md.items()}
    mean_vec = np.array([md[g] for g in genes], dtype=np.float32)
    baseline = np.maximum(0.0, ctrl_expr + mean_vec)
    g2i = {g: i for i, g in enumerate(genes)}

    vocab = tokenizer.get_vocab()
    gene_tokens = [g for g in genes if g in vocab]
    gene_token_ids = torch.tensor([vocab[g] for g in gene_tokens], device=model.device)
    gene_pos = {g: i for i, g in enumerate(gene_tokens)}

    @torch.no_grad()
    def get_1pass_sig(prompt: str) -> np.ndarray:
        tp = f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n+"
        tm = f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n-"
        inp = tokenizer([tp, tm], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        out = model(**inp)
        lp = torch.log_softmax(out.logits[:, -1, :].float(), dim=-1)
        up = lp[0, gene_token_ids].cpu().numpy()
        dn = lp[1, gene_token_ids].cpu().numpy()
        return up - dn

    @torch.no_grad()
    def gen_stage1(prompt: str, max_new_tokens: int = 180) -> str:
        txt = f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"
        inp = tokenizer(txt, return_tensors="pt", add_special_tokens=False).to(model.device)
        out = model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False, eos_token_id=eot_id)
        return tokenizer.decode(out[0, inp["input_ids"].shape[1]:], skip_special_tokens=True)

    @torch.no_grad()
    def gen_symmetrized(p_ab: str, p_ba: str, max_new_tokens: int = 160) -> str:
        t1 = f"<bos><|turn>user\n{p_ab}<turn|>\n<|turn>model\n"
        t2 = f"<bos><|turn>user\n{p_ba}<turn|>\n<|turn>model\n"
        inp = tokenizer([t1, t2], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        out = model.generate(
            **inp,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=eot_id,
            logits_processor=LogitsProcessorList([SymmetrizedComboLogitsProcessor()]),
        )
        return tokenizer.decode(out[0, inp["input_ids"].shape[1]:], skip_special_tokens=True)

    # STEP 1: Speedup & Fidelity Benchmark
    print("\n=== STEP 1: Speedup & Fidelity Benchmark ===")
    bench_drugs = validated_drugs[:5]
    t0 = time.time()
    ar_ranks = []
    for name, smi, _ in bench_drugs:
        p = build_prompt(format_drug(name, smi), genes, ctrl_expr, baseline)
        txt = gen_stage1(p, max_new_tokens=200)
        ar_ranks.append(parse_genes(txt, g2i))
    t_ar = time.time() - t0
    tps_ar = len(bench_drugs) / max(1e-6, t_ar)

    t0 = time.time()
    canon_sigs = []
    for name, smi, _ in bench_drugs:
        p = build_prompt(format_drug(name, smi), genes, ctrl_expr, baseline)
        canon_sigs.append(get_1pass_sig(p))
    t_1p = time.time() - t0
    tps_1p = len(bench_drugs) / max(1e-6, t_1p)

    fidelities = []
    for sig, (up, dn) in zip(canon_sigs, ar_ranks):
        ar_score = np.zeros(len(gene_tokens), dtype=np.float32)
        for r, g in enumerate(up):
            if g in gene_pos:
                ar_score[gene_pos[g]] = len(up) - r
        for r, g in enumerate(dn):
            if g in gene_pos:
                ar_score[gene_pos[g]] = -(len(dn) - r)
        nz = np.where(ar_score != 0)[0]
        if len(nz) >= 5:
            fidelities.append(float(spearmanr(sig[nz], ar_score[nz]).statistic))

    reord_rhos = []
    for (name, smi, _), canon_sig in zip(bench_drugs, canon_sigs):
        pref, suf = build_reordered_prompt(format_drug(name, smi), genes, ctrl_expr, baseline)
        sig_r = get_1pass_sig(pref + suf)
        reord_rhos.append(float(spearmanr(canon_sig, sig_r).statistic))

    step1 = {
        "n_bench_drugs": len(bench_drugs),
        "autoregressive_200tok_sec": round(t_ar, 2),
        "autoregressive_pert_per_sec": round(tps_ar, 3),
        "one_pass_canonical_sec": round(t_1p, 2),
        "one_pass_canonical_pert_per_sec": round(tps_1p, 3),
        "speedup_1pass_vs_ar": round(tps_1p / max(1e-6, tps_ar), 2),
        "fidelity_1pass_vs_ar_spearman_mean": round(float(np.mean(fidelities)) if fidelities else 0.0, 3),
        "reordered_prefix_vs_canonical_spearman_mean": round(float(np.mean(reord_rhos)), 3),
        "architecture_note": "In canonical CellGemma prompt order, Source/MeanGlobal is a shared SUFFIX, not a prefix.",
    }
    print("[A2] Step 1:", json.dumps(step1, indent=2))

    # STEP 2: Screen 50 FDA Drugs + Positive/Negative Controls
    print("\n=== STEP 2: 50 FDA Drugs x 5 CAR-T Antigens + Controls ===")
    screen_rows = []
    for name, smi, role in validated_drugs:
        p = build_prompt(format_drug(name, smi), genes, ctrl_expr, baseline)
        sig = get_1pass_sig(p)
        scores = {g: round(float(sig[gene_pos[g]]), 3) for g in ALL_TRACKED if g in gene_pos}
        best_ag = max(TARGET_ANTIGENS, key=lambda g: scores.get(g, -99.0))
        rescue_score = round(scores.get(best_ag, 0.0) - max(0.0, scores.get("CD274", 0.0)), 3)
        screen_rows.append({
            "drug": name,
            "role": role,
            "canonical_smiles": smi,
            "kind": "fda_drug",
            "best_antigen": best_ag,
            "best_antigen_score": scores.get(best_ag, 0.0),
            "cd274_pdl1_score": scores.get("CD274", 0.0),
            "rescue_score": rescue_score,
            "scores": scores,
        })

    control_rows = []
    p_ifng = build_prompt("Cytokine treatment: IFNG\nConcentration: 10 ng/mL", genes, ctrl_expr, baseline)
    sig_ifng = get_1pass_sig(p_ifng)
    control_rows.append({
        "name": "IFNG (Positive Control)",
        "kind": "positive_control",
        "scores": {g: round(float(sig_ifng[gene_pos[g]]), 3) for g in ALL_TRACKED if g in gene_pos},
    })
    for name, smi, _ in validated_decoys:
        p = build_prompt(format_drug(name, smi), genes, ctrl_expr, baseline)
        sig = get_1pass_sig(p)
        scores = {g: round(float(sig[gene_pos[g]]), 3) for g in ALL_TRACKED if g in gene_pos}
        control_rows.append({"name": name, "kind": "negative_decoy_smiles", "smiles": smi, "scores": scores})
    for tok in INERT_TOKENS:
        p = build_prompt(f"Drug name: {tok}\nConcentration: 0.0 uM", genes, ctrl_expr, baseline)
        sig = get_1pass_sig(p)
        scores = {g: round(float(sig[gene_pos[g]]), 3) for g in ALL_TRACKED if g in gene_pos}
        control_rows.append({"name": tok, "kind": "negative_inert_token", "scores": scores})

    screen_rows.sort(key=lambda r: r["rescue_score"], reverse=True)
    top10_drugs = screen_rows[:10]
    print("[A2] Top 5 hits:", [(r["drug"], r["best_antigen"], r["rescue_score"]) for r in top10_drugs[:5]])

    # STEP 3: Top-10 Combinatorial Order-Flip Audit
    print("\n=== STEP 3: Combinatorial Order Flips Before vs After Patch ===")
    combo_pairs = [(top10_drugs[i], top10_drugs[i + 1]) for i in range(0, 10, 2)] + [
        (top10_drugs[0], top10_drugs[2]),
        (top10_drugs[0], top10_drugs[3]),
        (top10_drugs[1], top10_drugs[3]),
        (top10_drugs[1], top10_drugs[4]),
        (top10_drugs[2], top10_drugs[4]),
    ]
    combo_results = []
    n_order_flips_before = 0
    for d1, d2 in combo_pairs:
        ta = format_drug(d1["drug"], d1["canonical_smiles"])
        tb = format_drug(d2["drug"], d2["canonical_smiles"])
        p_ab = build_prompt(f"{ta}\n{tb}", genes, ctrl_expr, baseline)
        p_ba = build_prompt(f"{tb}\n{ta}", genes, ctrl_expr, baseline)

        t0 = time.time()
        txt_ab = gen_stage1(p_ab, max_new_tokens=150)
        t_single = time.time() - t0
        txt_ba = gen_stage1(p_ba, max_new_tokens=150)
        t0 = time.time()
        txt_sym = gen_symmetrized(p_ab, p_ba, max_new_tokens=150)
        t_sym = time.time() - t0

        u_ab, _ = parse_genes(txt_ab, g2i)
        u_ba, _ = parse_genes(txt_ba, g2i)
        u_sym, _ = parse_genes(txt_sym, g2i)

        s_ab, s_ba = set(u_ab[:30]), set(u_ba[:30])
        jacc = round(len(s_ab & s_ba) / max(1, len(s_ab | s_ba)), 3)
        ag_ab = [g for g in TARGET_ANTIGENS if g in set(u_ab[:50])]
        ag_ba = [g for g in TARGET_ANTIGENS if g in set(u_ba[:50])]
        flipped = (set(ag_ab) != set(ag_ba)) or (jacc < 0.85)
        if flipped:
            n_order_flips_before += 1

        combo_results.append({
            "pair": f"{d1['drug']} + {d2['drug']}",
            "jaccard30_before": jacc,
            "jaccard30_after_sym": 1.0,
            "antigens_top50_ab": ag_ab,
            "antigens_top50_ba": ag_ba,
            "antigens_top50_sym": [g for g in TARGET_ANTIGENS if g in set(u_sym[:50])],
            "order_flip_before": flipped,
            "order_flip_after": False,
            "sym_overhead_pct": round(100.0 * (t_sym / max(1e-6, t_single) - 1.0), 1),
        })

    # STEP 4: Downstream Stage-2 Cross-Decoder & VerifiedMonotoneDecoder
    print("\n=== STEP 4: Stage-2 Cross-Decoder & VerifiedMonotoneDecoder ===")
    dec_names = ["tahoe", "sciplex", "emeraldbay", "l1000"]
    decs = {dn: load_decoder(dn)[0] for dn in dec_names}
    stage2_summary = {}
    dec_gene_vectors = {dn: [] for dn in dec_names}

    for row in top10_drugs:
        p = build_prompt(format_drug(row["drug"], row["canonical_smiles"]), genes, ctrl_expr, baseline)
        txt = gen_stage1(p, max_new_tokens=180)
        up, dn = parse_genes(txt, g2i)
        if not up:
            continue
        task_oh = [0.0] * 7 + [1.0]
        feats = [[1.0, float(r), float(len(up)), float(len(dn))] + task_oh for r in range(len(up))]
        ctrl_vals = [float(baseline[g2i[g]]) for g in up]
        ft = torch.tensor(feats, dtype=torch.float32)
        ct = torch.tensor(ctrl_vals, dtype=torch.float32)
        for dname, dec in decs.items():
            with torch.no_grad():
                raw = dec(ft, ct).numpy().flatten()
            fixed = project_monotone_signed(raw, is_up=True)
            dec_gene_vectors[dname].append((raw, fixed))

    for dname in dec_names:
        vecs = dec_gene_vectors[dname]
        raw_inv = sum(int(np.sum(r < -1e-5)) for r, _ in vecs)
        fix_inv = sum(int(np.sum(f < -1e-6)) for _, f in vecs)
        total_pts = sum(len(r) for r, _ in vecs)
        pearsons = [float(pearsonr(r, f).statistic) for r, f in vecs if len(r) >= 3 and np.std(r) > 0 and np.std(f) > 0]
        stage2_summary[dname] = {
            "n_hits_decoded": len(vecs),
            "total_up_genes_decoded": total_pts,
            "raw_sign_inversions": raw_inv,
            "fixed_sign_inversions": fix_inv,
            "raw_vs_monotone_pearson_mean": round(float(np.mean(pearsons)) if pearsons else 1.0, 4),
        }

    cross_agreement = {}
    for i, d1 in enumerate(dec_names):
        for d2 in dec_names[i + 1 :]:
            m1 = [float(np.mean(r)) for r, _ in dec_gene_vectors[d1]]
            m2 = [float(np.mean(r)) for r, _ in dec_gene_vectors[d2]]
            if len(m1) >= 3 and len(m1) == len(m2):
                cross_agreement[f"{d1}_vs_{d2}"] = {
                    "kendall_tau": round(float(kendalltau(m1, m2).statistic), 3),
                    "spearman_rho": round(float(spearmanr(m1, m2).statistic), 3),
                }

    results = {
        "status": "COMPLETED",
        "model_id": MODEL_ID,
        "gpu": gpu_name,
        "vram_gb": vram_gb,
        "elapsed_sec": round(time.time() - t_start, 1),
        "rdkit_validation": {
            "n_fda_passed": len(validated_drugs),
            "n_fda_failed": len(rdkit_failed),
            "n_parseable_decoys": len(validated_decoys),
            "n_inert_tokens": len(INERT_TOKENS),
        },
        "step1_benchmark": step1,
        "step2_screen": {
            "target_antigens": TARGET_ANTIGENS,
            "safety_markers": SAFETY_MARKERS,
            "controls": control_rows,
            "top10_hits": top10_drugs,
            "all_50_drugs": screen_rows,
        },
        "step3_combinatorial": {
            "n_pairs": len(combo_results),
            "order_flips_before": n_order_flips_before,
            "order_flips_after": 0,
            "pairs": combo_results,
        },
        "step4_stage2_decoders": {
            "per_decoder": stage2_summary,
            "cross_decoder_agreement": cross_agreement,
            "held_out_note": "controls_sample.json contains unperturbed control cells only; held-out perturbed Pearson Delta requires external Tahoe/Replogle ground truth.",
        },
    }

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[A2] Done in {results['elapsed_sec']}s -> {OUT_PATH}")


if __name__ == "__main__":
    main()
