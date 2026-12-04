# CellGemma X-Ray

Independent mechanistic audit and drop-in reliability patches for [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b) (Gemma 4 E4B, 19,881 dedicated protein-coding HGNC gene tokens, 13 Stage-2 `ExpressionDecoder` MLPs, Apache 2.0).

## Verified Findings (Reproducible Locally in < 5 s on CPU)

1. **13/13 Stage-2 `ExpressionDecoder` sign inversions (independently reproduced twice)**:
   - Evaluated strictly inside the training distribution (`0 <= rank < n_up`), **13/13** decoders invert `+GENE` tokens into negative residuals in the list tail and **13/13** invert `-GENE` into positive residuals.
   - Baselines: real `controls_sample.json` cells exist only for `k562` and `tahoe`; the other 11 decoders use the control-expression mean stored in their own `bn0.running_mean`.
   - Encoding: direction `1`/`0` and ranks from `0`, as in the shipped `reconstruct()`. Re-run on 2026-12-04 with ranks from `1`: still **13/13** in both directions, `parse` at `-1.341`.
   - Inversion begins in the **first half** of the list for `tisch` (`21.5%`), `sciplex` (`39.9%`), and `emeraldbay` (`41.1%`), reaching **`-1.339`** on `parse` (`94%` of baseline `1.430`), **`-0.615`** on `vcc`, and **`-0.445`** on `k562` real `p90`.
   - **Honest root-cause analysis**: CellGemma's asymmetric MSE loss (`alpha = 50` on magnitude overprediction, Eq. M.10) intentionally favors small tail sign flips over magnitude overshoot, and rank-monotonicity violations are negligible (max `7.18e-4`, below log1p pseudobulk noise). However, Eq. M.10 does *not* explain `-1.339` on `parse`; we identify a **reference mismatch** between the Wilcoxon DEG inclusion filter (Table M.4, vs control) and the residual sign definition (Eq. M.8, vs mean-shift baseline).
   - **OOD short-list stress test (`k562`, `n_up=50`, `z = -1.64 sigma`)**: `50/50` (`100%`) of `+GENE` tokens decode `<= 0` starting at `rank = 0` (`-0.0004` to `-0.1006`).
2. **Two verifiable doc/code discrepancies**:
   - The Hugging Face model card lists `nadig/replogle` as a single decoder while the repository ships 4 separate decoders (`hepg2`, `jurkat`, `k562`, `rpe1`), totaling 13 decoders.
   - Paper Section M.1.3 indexes rank from 1 (`r_g in {1, 2, ...}`) while the reference code uses 0-indexed `enumerate()`.
3. **Single-cell baseline caveats on `tahoe` (A549, `n = 100` control cells)**:
   - `EGFR` (`100%`, `p90 = 1.345`) and `B2M` (`100%`, escape covariate) have full dynamic range; `MSLN` (`0/100`) and `GPNMB` (`4/100`) are unmodelable in A549 alone; `CD276` and `CD274` exhibit strong post-transcriptional / CMTM6 mRNA-protein discordance; Tahoe-100M lacks healthy tissues and exhibits well-level pseudoreplication (Huang, `arXiv:2611.01604`).

## Drop-In Patches (`pip install -e .`)

- **`SymmetrizedComboLogitsProcessor`** (12 lines, `src/cellgemma_xray/symmetrize.py`): averages next-token logits across paired `[A->B, B->A]` batches at every decoding step, enforcing exact permutation invariance (`Jaccard == 1.0000`) for stacked multi-perturbation prompts.
- **`VerifiedMonotoneDecoder`** (`src/cellgemma_xray/monotone_decoder.py`): post-hoc monotone + sign-consistent projection (`PAVA` + sign floor). *Caveat*: because clamping modifies 30–78% of tail entries against Eq. M.10 (`alpha = 50`), validate Pearson Delta on held-out perturbed splits (VCC 2025 / Norman) before deploying in production.

## Quick Verification

```bash
pip install -e ".[dev]"
pytest -v
```

Tested on all 13 official `model.safetensors` decoders (`4/4 PASS` in `6.14 s`).

## Prior Art & References

- Wang, Mahmoudieh et al. (2026-12-01), *Predicting Transcriptional Responses to Diverse Perturbations with CellGemma*, Google DeepMind & UPenn.
- Permutation self-consistency for listwise LLM ranking: *Found in the Middle* (`arXiv:2310.07712`); drug-pair order sensitivity: *BridgeSyn* (`PMC12636530`), *CoSynLLM* (`PMC13154677`); single-cell tokenizer order ablations: *Heimdall* (`PMC12642435`).
- Tahoe-100M well-level pseudoreplication: X. Huang (`arXiv:2611.01604`, 2026-11-01).
- Post-hoc isotonic calibration (`PAVA`): Ayer et al. (1955), Zadrozny & Elkan (2002).
- mRNA-protein discordance: B7-H3 (`PMC8326801`, `PMC13424197`), CMTM6/PD-L1 (`PMC6333292`, `PMC13454919`), GPNMB shedding (`PMC12575166`).

## License

Apache-2.0
