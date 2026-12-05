# StructKO User Guide

This guide explains how to prepare inputs for `StructKO`, run prospective sgRNA scoring via CLI or Python, interpret calibrated knockout penetrance and exact TreeSHAP explanations, and pair `StructKO` with genomic off-target filtering.

---

## 1. Input Requirements (`CLEAN_26` Schema)

> **Important scope note:** The `structko` package scores candidate sgRNAs from a **precomputed 26-feature table** (`CSV` or `Parquet`) built on human reference genome `hg38`. It does **not** fetch raw genomic sequences or run `inDelphi` / `RS3` end-to-end from a bare gene symbol. To inspect how each feature is derived from public reference databases, see `reproducibility/phase0_fix_rs3_tracr.py`, `reproducibility/phase2_build_features.py`, and `reproducibility/phase4_external_tiling_and_facs.py`.

All 26 columns below must be present in the input table (numeric values; missing `plddt_at_cut` or interaction values are handled natively by XGBoost). Six commercial-library placement artifacts (`rel_pos_in_exon`, `rel_exon`, `log_splice_dist`, `distance_to_last_junction`, `canonical_cds_hit`, `coding_transcript_disruption_fraction`) are intentionally excluded.

### Layer 1 — TracrRNA-Matched DNA Cleavage (1 feature)
| Feature | Description | Typical Range |
| :--- | :--- | :---: |
| `rs3_seq_matched` | Broad Rule Set 3 **sequence-only** score on the 30-nt context (`4bp + 20bp spacer + 3bp PAM + 3bp`) matched to the experimental tracrRNA (`Hsu2013` or `Chen2013`). | `[-2.5, +2.5]` |

### Layer 2 — `inDelphi` DNA Repair Outcomes (4 features)
| Feature | Description | Range |
| :--- | :--- | :---: |
| `MHless_fraction` | Microhomology-less deletion frequency (`HCT116` model, 65-nt context, cut at index 30) / 100. | `[0, 1]` |
| `frameshift_frequency` | Predicted frameshift frequency / 100. | `[0, 1]` |
| `in_frame_deletion_fraction` | Share of deletion frequency with deletion length divisible by 3: $\sum_{3 \mid |d|} p_d / \sum_d p_d$. | `[0, 1]` |
| `insertion_1bp_fraction` | Predicted 1-bp insertion frequency / 100. | `[0, 1]` |

### Layer 3 — AlphaFold2 3D Structure & Conservation Conditioned on Repair (7 features)
| Feature | Description | Range |
| :--- | :--- | :---: |
| `plddt_at_cut` | Per-residue AlphaFold2 `pLDDT` at the canonical Ensembl v110 residue (`floor(hit_offset / 3)`). Leave `NaN` if unmapped. | `[0, 100]` |
| `pfam_domain_binary` | `1` if the 1-bp cut coordinate overlaps a UCSC Pfam coding interval, else `0`. | `{0, 1}` |
| `conservation_score` | Base-level `hg38` `phastCons100way` score at the cut coordinate (`0.0` if unannotated). | `[0, 1]` |
| `inframe_x_plddt` | `in_frame_deletion_fraction * (plddt_at_cut / 100)` | `[0, 1]` |
| `inframe_x_disordered` | `in_frame_deletion_fraction * (1 - plddt_at_cut / 100)` — **#1 post-cleavage TreeSHAP driver (`21.3%`)** | `[0, 1]` |
| `inframe_x_conservation` | `in_frame_deletion_fraction * conservation_score` | `[0, 1]` |
| `inframe_x_pfam` | `in_frame_deletion_fraction * pfam_domain_binary` | `[0, 1]` |

### Layer 4 — Isoform & NMD Architecture (9 features, monotone-constrained)
| Feature | Monotone Sign | Description | Range |
| :--- | :---: | :--- | :---: |
| `tsl1_cds_disruption_fraction` | `+1` | Fraction of TSL1/canonical Ensembl v110 protein-coding isoforms disrupted at the cut site. | `[0, 1]` |
| `weighted_isoform_disruption_frac` | `+1` | Pan-human DepMap RNA-seq TPM-weighted isoform disruption fraction (falls back to TSL1 fraction if total TPM $\le 10^{-6}$). | `[0, 1]` |
| `min_lineage_isoform_disruption` | `+1` | Minimum TPM-weighted isoform disruption fraction across expressed lineages ($\text{TPM} \ge 1.0$). | `[0, 1]` |
| `n_tsl1_isoforms_log` | `0` | $\ln(1 + N_{\text{TSL1}})$ for the target gene. | `[0, ~4]` |
| `cds_5prime_fraction` | `+1` | Normalized canonical CDS cut coordinate: $\text{clip}(\text{hit\_offset} / \max(1, L_{\text{CDS}} - 1), 0, 1)$. | `[0, 1]` |
| `cds_3prime_tail_risk` | `-1` | 3′-tail truncation penalty: $\max(0, (\text{cds\_5prime\_fraction} - 0.80) / 0.20)$. | `[0, 1]` |
| `nmd_escape_55nt_flag` | `-1` | `1` for single-exon genes, cuts $< 55$ nt upstream of the last exon–exon junction, or missing canonical CDS; else `0`. | `{0, 1}` |
| `alt_atg_reinitiation_risk` | `-1` | `1` if cut lies within first 60 codons with an in-frame downstream ATG before codon 75 and before the first Pfam domain start; else `0`. | `{0, 1}` |
| `frameshift_x_nmd_competent` | `+1` | `(1 - in_frame_deletion_fraction) * (1 - nmd_escape_55nt_flag)`. | `[0, 1]` |

### Layer 5 — Gene Dosage Tolerance Context (5 features)
| Feature | Description | Typical Range |
| :--- | :--- | :---: |
| `loeuf` | gnomAD v4.1 `lof.oe_ci.upper` (MANE Select; global median imputed if absent). | `[0, 2]` |
| `protein_complex_membership` | `1` if unambiguously mapped to a Reactome complex with $\ge 2$ distinct UniProt subunits, else `0`. | `{0, 1}` |
| `ppi_core_number` | Exact $k$-core number in the undirected BioGRID human physical interaction graph (`0` if isolated). | `[0, ~60]` |
| `max_paralog_identity` | Conservative Ensembl Compara Release 111 maximum pairwise amino-acid identity (`0`–`100`). | `[0, 100]` |
| `paralog_buffer_mean` | Pan-cancer mean paralog expression buffering $B(g, c)$ (`0` if no paralogs). | `[0, 1]` |

---

## 2. Recommended Prospective Library Design Workflow

Follow this three-step protocol for compact libraries (e.g., 2–4 sgRNAs per gene):

1. **Apply an orthogonal genome-wide `hg38` specificity filter first:**
   - Retain only uniquely aligned guides (`perfect_match_sites == 1`) with zero high-risk off-targets (e.g., `OT > 90 == 0` or low aggregate CFD).
   - *Why:* Keeping off-target filtering orthogonal prevents the on-target model from selecting toxic multi-mapping guides and boosted `SSMD@4` by `+0.45` to `+0.50` on DeWeirdt 2022 (`2.93`–`3.13`).
2. **Score remaining guides with `StructKO`:**
   ```bash
   structko score \
     --input candidate_guides_filtered.csv \
     --output candidate_guides_scored.csv \
     --gene-col ensembl_gene_id \
     --with-shap
   ```
3. **Select top-ranked guides strictly *within* each gene:**
   - Sort each gene by `within_gene_rank` ascending (equivalently `structko_raw_score` descending) and take the top 2–4 guides.
   - Optionally inspect `shap_L3_3d_x_repair` and `shap_L4_isoform_nmd` to confirm that selected guides hit rigid folded cores (`pLDDT ≥ 70`) and expressed constitutive exons.

---

## 3. Choosing Between `structko` and `plain`

- **`--model structko` (default):** Fivefold gene-grouped out-of-fold mixed-effects XGBoost (`OOF-ME-XGBoost`). Ranked #1 on pre-specified internal CV (`0.37531`) and significantly beats `plain` on dense saturation tiling screens (`+0.011` to `+0.023` $\Delta\rho$ across 5/5 screens). **Recommended default.**
- **`--model plain`:** Unweighted XGBoost (`StructKO Plain`). Statistically indistinguishable from `structko` on sparse 3–4 guide commercial libraries.

---

## 4. Interpreting Outputs

| Output Column | Meaning |
| :--- | :--- |
| `structko_raw_score` | Raw fixed-effect prediction from XGBoost. **Use only to rank guides within the same gene.** |
| `structko_calibrated_penetrance` | Calibrated penetrance $\hat{E}_{ig} \in [0.05, 1.0]$ from the fivefold OOF Muñoz-blocked `q95`-normalized isotonic calibrator (pure JSON, piecewise linear). Useful for downstream screen weighting. |
| `within_gene_rank` | Integer rank (`1` = strongest predicted functional knockout guide inside that gene). |
| `within_gene_percentile` | Within-gene percentile (`1.0` = top guide in that gene). |
| `shap_base_value` | TreeSHAP expected base value (attached when `--with-shap` or `--with-feature-shap` is passed). |
| `shap_L1_cleavage` .. `shap_L5_context` | Exact TreeSHAP contributions summed by layer (`shap_base_value + sum(L1..L5) == structko_raw_score` to floating-point precision). |

---

## 5. Publishing to PyPI & Minting a Zenodo DOI (Maintainer Notes)

### Option A: Automatic PyPI release via GitHub Actions (Recommended)
1. On [pypi.org](https://pypi.org), go to **Your Account → Publishing → Add a new pending publisher**:
   - PyPI Project Name: `structko`
   - Owner: `sifullah0`
   - Repository name: `StructKO`
   - Workflow name: `publish-pypi.yml`
   - Environment name: `pypi`
2. On [zenodo.org](https://zenodo.org), link GitHub and toggle `sifullah0/StructKO` **ON**.
3. Push your commits and tag `v1.0.0`, then click **Releases → Draft a new release → Tag `v1.0.0` → Publish release** on GitHub.
   - GitHub Actions automatically builds the wheel/sdist and publishes `structko` to PyPI.
   - Zenodo automatically snapshots `v1.0.0` and mints your permanent archival DOI.

### Option B: Manual local build & upload to PyPI
```bash
pip install --upgrade build twine
python -m build
twine check dist/*
twine upload dist/*
```
