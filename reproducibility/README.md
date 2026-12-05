# Reproducing the StructKO Manuscript Pipeline

This directory contains the exact sequential scripts (`Phase 0` through `Phase 10B`) used to generate all training targets, 26 mechanistic features, trained models, benchmark tables (`results/`), audit logs (`audits/`), and publication figures (`figures/`).

---

## Environment Setup

```bash
conda env create -f environment.yml
conda activate structko
pip install -e .
```

> **Note on `Phase 0` (`rs3`) and `Phase 4` (`inDelphi`):** Computing fresh Rule Set 3 (`rs3==0.0.18`) or `inDelphi` scores from raw DNA sequences requires their respective upstream environments. If you download the precomputed Zenodo modeling tables (`download_zenodo_data.py`), you can run **Phases 8A, 8B, 8C, 9, 10, and 10B directly** in the single `structko` environment without installing `rs3` or `inDelphi`.

---

## Pipeline Execution Order

| Stage | Script | Purpose | Key Outputs |
| :---: | :--- | :--- | :--- |
| **0** | `phase0_fix_rs3_tracr.py` | Compute tracrRNA-matched RS3 scores (`Chen2013` vs. `Hsu2013`) and audit Muñoz/FACS RS3 training overlap | `data/*_rs3_tracr_corrected.csv`, `audits/phase0_*.json` |
| **1** | `phase1_build_clean_ko_targets.py` | Algorithm 1: arm median subtraction, 2 Mb amplicon masking, WGS CN regression, variant masking, vulnerability-weighted penetrance, within-gene centering | `data/*_clean_ko_targets.csv`, `audits/phase1_*.json` |
| **2** | `phase2_build_features.py` | Assemble `CLEAN_26` 5-layer features (Ensembl v110 CDS/TSL1/NMD/ATG, DepMap TPM, AlphaFold2 pLDDT, Pfam, `phastCons100way`, Layer 5) | `data/*_q1_modeling_table.csv`, `audits/phase2_*.json` |
| **3** | `phase3_train_and_ablate_ko_model.py` | Early exploratory model training & ablation baseline | Prototype diagnostics |
| **4** | `phase4_external_tiling_and_facs.py` | Build `CLEAN_26` features on DeWeirdt 2022 (`A375`) and Doench 2014 FACS (`CD33`, `FUT4`, `ANPEP`) | `data/DeWeirdt2022_hg38_base.csv`, `data/Doench2014_FACS_hg38_base.csv` |
| **6** | `phase6_merf_and_l4_refinement.py` | Mixed-effects EM and Layer 4 monotone refinement | Development audit |
| **7** | `phase7_vbc_rs3_statistical_benchmark.py` | Match official hg38 VBC Score and run initial paired statistics | `data/vbc_official_matched_scores.csv` |
| **8A** | `phase8_hardened_core_and_tiers.py` | **Core locked benchmark:** Pre-specified internal CV selection (Table 1B), locked `StructKO` & `StructKO Plain` training, Gate-3 ablations, Tiers 1–4, 200× permutation nulls | `models/phase8_*.json`, `results/phase8_tiers*.csv`, `results/phase8_gate3_*.csv`, `audits/phase8_*.json` |
| **8B** | `phase8_redesigned_phase5_rescue.py` | Fit `q95`-normalized Muñoz-blocked OOF isotonic calibrators (`StructKO`, `Plain`, `RS3`) & run post-hoc aggregation across Muñoz Regimes A–D and 30 real cell lines | `models/phase8_oof_munoz_blocked_calibrators.pkl`, `results/phase8_phase5_*.csv` |
| **8C** | `phase8c_round3_diagnostics.py` | Avana `N = 1,046 → 316` downsampling curve, `broad_selective` & parsimony checks, variance decomposition, gene-mean correlations, isoform stratification, Regime D RS3-unseen | `results/phase8c_*.csv` |
| **9** | `phase9_shap_figures_and_package.py` | Exact TreeSHAP attributions & pairwise interactions (`XGBoost 3.2.0`), regenerate Figures 1–5 | `results/phase9_treeshap_*.csv`, `figures/Fig1`–`Fig5` |
| **10** | `phase10_bioinformatics_hardening.py` | Four-way forward/reverse within-Layer-3 ablation (Table 3, Fig 6), Ensembl Release 111 paralogy guard, 5-seed variance, unconstrained Layer 4 sensitivity | `results/phase10_within_layer3_ablation.csv`, `results/phase10_paralogy_*.csv`, `figures/Fig6_*` |
| **10B** | `phase10b_guidepro_benchmark.py` | Official GuidePro FACS & independent genome-wide hg38 specificity-filtered `SSMD@4` benchmark (`align == 1`, `OT > 90 == 0`) | `results/phase10_guidepro_*.csv` |

> **Path configuration note:** The scripts in `reproducibility/` preserve the exact paths used during manuscript generation (`ROOT = Path(...)`). When reproducing on a new machine, set `ROOT` / `Q1_DIR` at the top of a script (or run from the repository root after downloading the Zenodo data bundle into `data/`).
