# Synthèse du Contre-Audit Indépendant (Fil W1 — Claude Opus 5.5, 2026-12-02)

> **Résumé (5 lignes)**
> 1. **13/13 inversions de signe reproduites indépendamment** (`parse -1,339`, `vcc -0,615`, `k562 p90 -0,445`) ; l'inversion démarre dès la **1re moitié** sur `tisch` (21,5 %), `sciplex` (39,9 %) et `emeraldbay` (41,1 %).
> 2. **Nuance scientifique critique intégrée** : la perte asymétrique `α = 50` (Éq. M.10) explique les petites inversions et les violations de monotonicité plafonnent à `7,18 × 10⁻⁴` (sous le bruit log1p), mais **`-1,339` sur `parse` (94 % du baseline)** pointe vers une discordance de référentiel entre le filtre Wilcoxon (Table M.4, vs contrôle) et le signe du résiduel (Éq. M.8, vs baseline mean-shift).
> 3. **2 écarts doc/code confirmés** : la fiche HF cite `nadig/replogle` comme 1 décodeur alors que le dépôt en expose 4 (`hepg2`, `jurkat`, `k562`, `rpe1`) ; le papier M.1.3 indexe le rang à partir de 1 contre `enumerate()` (0-indexé) dans le code.
> 4. **Baselines `tahoe` (A549, n = 100)** : `EGFR` (`100/100`, `p90=1,345`) et `B2M` (`100/100`, covariable d'échappement) sont modélisables ; `MSLN` (`0/100`) et `GPNMB` (`4/100`) sont quasi nuls sur A549 ; `CD276`/`CD274` présentent une discordance ARNm/protéine majeure ; Tahoe-100M présente une pseudoréplication de puits (`arXiv:2611.01604`).
> 5. **Corrections appliquées au dépôt** : vocabulaire exact `19 881` gènes, `k562 n=50` requalifié en test OOD (`z = -1,64 σ`), antériorité complète citée (`arXiv:2310.07712`, `PMC12636530`, `PMC13154677`, `PMC12642435`, Ayer 1955 / Zadrozny & Elkan 2002).

- **Fil source Antinuous** : `https://antinuous.com/app/threads/8b9b5d40-af97-4342-9853-4bbe90b2e6c2`
- **Artefacts JSON indépendants copiés dans `docs/data/`** : `decoders_independent_fil_w1.json` (5 982 o), `tahoe_a549_baselines.json` (1 206 o).
