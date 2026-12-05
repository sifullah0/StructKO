# StructKO Datasets & Zenodo Archive Manifest

To keep the GitHub repository lightweight (`< 6 MB`) for instant cloning and `pip install`, small benchmark files live directly in `data/` and `examples/`, while large precomputed modeling tables (`2 MB`–`67 MB` each) are archived on **Zenodo**.

---

## Included Directly in GitHub

| Path | Size | Description |
| :--- | :---: | :--- |
| `examples/demo_clean26_50guides.csv` | ~25 KB | 50-guide subset (10 complete 5-guide genes from KY) with all 26 `CLEAN_26` features for smoke testing. |
| `data/Doench2014_FACS_hg38_base.csv` | 0.24 MB | Doench 2014 human surface-protein FACS benchmark (`CD33`, `FUT4`, `ANPEP`; `995` guides mapped to hg38). |
| `data/Doench2014_FACS_rs3_scores.csv` | 0.02 MB | TracrRNA-matched (`Hsu2013`) Rule Set 3 sequence-only scores for the FACS benchmark. |
| `results/*.csv` (23 files) | 0.39 MB | All summary benchmark, ablation, TreeSHAP, paralogy guard, seed stability, isoform, and post-hoc aggregation CSVs reported in the manuscript. |

---

## Large Precomputed Tables (Zenodo Data Bundle: [10.5281/zenodo.24862860](https://doi.org/10.5281/zenodo.24862860))

Download the archived `StructKO_Data_v1.0.0.tar.gz` bundle directly from [https://doi.org/10.5281/zenodo.24862860](https://doi.org/10.5281/zenodo.24862860) (or via the included helper script):
```bash
python reproducibility/download_zenodo_data.py --record-id 24862860
tar -xzf data/StructKO_Data_v1.0.0.tar.gz --strip-components=1 -C .
```

| File | Uncompressed Size | Role in Pipeline |
| :--- | :---: | :--- |
| `KY_q1_modeling_table.csv` | 66.8 MB | Complete Sanger KY (`Chen2013`) `CLEAN_26` features + clean KO targets (`12,434` eligible guides, `2,583` genes). |
| `Avana_q1_modeling_table.csv` | 53.3 MB | Complete Broad Avana (`Hsu2013`) `CLEAN_26` features + clean KO targets (`12,326` eligible guides, `3,176` genes). |
| `Munoz_q1_modeling_table.csv` | 47.5 MB | Muñoz 2016 (`Chen2013`) `CLEAN_26` features + dependency-matched targets + RS3 training overlap flags (`159` genes). |
| `DeWeirdt2022_hg38_base.csv` | 24.4 MB | Cohort 1 DeWeirdt 2022 A375 multi-tracrRNA tiling screen mapped to hg38 (`82,574` raw / `45,668` common essential guides). |
| `deweirdt_hg38_specificity.csv` | 3.7 MB | Independent genome-wide hg38 off-target specificity annotations (`perfect_match_sites`, `OT > 90`) for DeWeirdt 2022. |
| `vbc_official_matched_scores.csv` | 21.3 MB | Official hg38 precomputed VBC Scores matched by 23-mer / 20-mer sequence. |
| `depmap_transcript_tpm_cache.pkl` | 29.3 MB | Stranded DepMap RNA-seq transcript TPM cache across `2,130` cell lines and `24` lineages. |
| `external_indelphi_cache.csv` | 11.2 MB | Cached `inDelphi` (`HCT116`) 65-mer repair predictions for external cohorts. |
| `KY_clean_ko_targets.csv` / `Avana_clean_ko_targets.csv` / `Munoz_clean_ko_targets.csv` | 15.0 / 12.2 / 14.7 MB | Phase 1 arm-debiased, copy-number-cleaned, within-gene-centered KO target tables. |
| `KY_rs3_tracr_corrected.csv` / `Avana_rs3_tracr_corrected.csv` / `Munoz_rs3_tracr_corrected.csv` | 17.5 / 13.9 / 11.6 MB | Phase 0 tracrRNA-matched RS3 sequence and sequence+target scores. |
| `phase8_oof_Avana_to_KY.csv` / `phase8_oof_KY_to_Avana.csv` / `phase8_munoz_blocked_oof_calibration_table.csv` | 2.5 / 2.5 / 2.1 MB | Phase 8A/8B out-of-fold cross-library predictions and OOF calibration table. |
| `phase8_munoz_hardened_predictions.csv` | 50.1 MB | Guide-level Muñoz 2016 predictions for Regimes A–D post-hoc rescue simulations. |

---

## Upstream Public Reference Sources

All training targets and 26 features were constructed solely from publicly available human resources:
1. **DepMap CRISPR & Omics:** Sanger KY & Broad Avana raw guide LFCs, AC Chronos dependency scores, WGS relative copy number, guide SNP flags, and stranded transcript TPM ([depmap.org](https://depmap.org)).
2. **External Benchmarks:** DeWeirdt et al. (*Nat Commun* 2022), Muñoz et al. (*Cancer Discov* 2016), Doench et al. (*Nat Biotechnol* 2014).
3. **Structural, Conservation & Genomic Annotations:** AlphaFold Protein Structure Database v4 ([alphafold.ebi.ac.uk](https://alphafold.ebi.ac.uk)), Ensembl v110 (`EnsDb.Hsapiens.v110`) & Compara Release 111, UCSC `hg38` `phastCons100way` & Pfam coding intervals.
4. **Gene Context & Baselines:** gnomAD v4.1 LOEUF, Reactome complexes, BioGRID physical PPIs, Broad `rs3` (`gpp-rnd/rs3`), `inDelphi`, VBC Score (`vbc-score.org`), and official GuidePro (`guidepro.bioinformatics.mdanderson.org`).
