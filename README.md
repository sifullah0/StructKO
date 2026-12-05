# StructKO

**Predicting CRISPR/Cas9 Functional Knockout Penetrance from AlphaFold2 Protein Structure and DNA Repair Outcomes**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB.svg)](pyproject.toml)
[![CI](https://github.com/sifullah0/StructKO/actions/workflows/ci.yml/badge.svg)](https://github.com/sifullah0/StructKO/actions/workflows/ci.yml)
[![Code DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24862611.svg)](https://doi.org/10.5281/zenodo.24862611)
[![Data DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24862860.svg)](https://doi.org/10.5281/zenodo.24862860)

**`StructKO`** is a cell-line-independent mechanistic predictor of per-sgRNA CRISPR/Cas9 functional knockout penetrance across the human proteome. Trained on arm-debiased, copy-number-cleaned, strictly within-gene-centered DepMap KY and Avana screens (`>3,100` essential and selective human genes), `StructKO` pairs fivefold out-of-fold mixed-effects gradient boosting (`OOF-ME-XGBoost`) with 26 locked public human reference features (`CLEAN_26`) requiring **no target-cell-line omics at inference time**.

<p align="center">
  <img src="figures/Fig1_Tier1_DeWeirdt_and_Gate3_Ablation.png" width="90%" alt="StructKO benchmark on DeWeirdt 2022 and progressive layer ablations">
</p>

---

## Key Scientific Findings

- **AlphaFold2 local rigidity (`pLDDT`) conditioned on `inDelphi` DNA repair is the primary post-cleavage driver of functional knockout:** Adding Layer 3 (`AlphaFold2 pLDDT`, Pfam, `phastCons100way` × `inDelphi` repair) yielded `+0.054` to `+0.128` $\Delta\rho$ across all three independent cohorts (Holm $p \le 0.0013$). Four-way ablations isolated AlphaFold2 `pLDDT` beyond sequence conservation and Pfam (`+0.025` to `+0.053` total marginal $\Delta\rho$, Holm $p \le 0.021$), capturing `94%` to `100%` of Layer 3's gain when added first.
- **Exact TreeSHAP mechanism:** Across `45,668` unseen DeWeirdt 2022 guides, Layer 3 carried `32.8%` of total attribution (`inframe_x_disordered = 21.3%`), whereas all five Layer 5 gene-context features combined carried only `4.2%`.
- **Strong prospective ranking across scaffolds and assays:**

| Benchmark (100% Unseen for `StructKO`) | `StructKO` | `StructKO Plain` | `RS3 Seq+Target` | `VBC Score` | `Rule Set 2` | `Official GuidePro` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **DeWeirdt `Hsu2013`** ($\rho$, 201 genes) | **0.6003** | 0.5882 | 0.5831 | 0.4589 | 0.4483 | N/A |
| **DeWeirdt `Chen2013`** ($\rho$, 201 genes) | **0.4430** | 0.4196 | 0.3887 | 0.3439 | 0.1615 | N/A |
| **DeWeirdt `DeWeirdt2020`** ($\rho$, 201 genes) | **0.5173** | 0.4944 | 0.4757 | 0.4084 | 0.2097 | N/A |
| **Compact 4-guide `SSMD@4`** (dual hg38 filter, 3 tracrs) | **2.93–3.13** | — | 2.73–2.93 | 2.85–3.09 | — | 2.91–3.04\* |
| **FACS Protein Loss** (`CD33` / `FUT4` / `ANPEP`, $n=3$) | **0.860 / 0.842** / 0.826 | 0.821 / 0.818 / 0.823 | 0.757† / 0.737† / **0.851**† | 0.633† / 0.573† / 0.564† | 0.615† / 0.670† / 0.692† | 0.541† / 0.619† / 0.477† |

*\*`SSMD@4` under independent hg38 dual filter (`align == 1`, `OT > 90 == 0`): `StructKO` achieves the highest point estimates across all 3 tracrRNAs while statistically tying `GuidePro` ($q = 0.74$–$0.97$) and `VBC Score` ($q = 0.37$–$0.82$). †In-sample/CV for baseline (`RS3 Sequence Only` on FACS; `GuidePro` evaluated on `813` common FACS guides).*

---

## Installation

`StructKO` bundles both locked XGBoost models (`~1.05 MB`) and its version-independent pure-JSON `q95` isotonic calibrator directly inside the package (requiring only `numpy`, `pandas`, and `xgboost`).

### Install from PyPI *(once published)*
```bash
pip install structko
```

### Install directly from GitHub
```bash
pip install "git+https://github.com/sifullah0/StructKO.git"
```

### Local development install
```bash
git clone https://github.com/sifullah0/StructKO.git
cd StructKO
pip install -e ".[dev]"
pytest -v
```

---

## Quickstart

### 1. Command-Line Interface (`structko`)
Inspect the 26-feature `CLEAN_26` contract:
```bash
structko schema
```

Score the included 50-guide demo dataset (with exact per-layer TreeSHAP attributions):
```bash
structko score \
  --input examples/demo_clean26_50guides.csv \
  --output demo_scored.csv \
  --with-shap
```

Use the co-equal unweighted comparator (`StructKO Plain`) or custom RS3 column name:
```bash
structko score \
  --input examples/demo_clean26_50guides.csv \
  --output demo_plain.csv \
  --model plain \
  --rs3-seq-col rs3_seq_matched
```

### 2. Python API
```python
import pandas as pd
from structko import score_dataframe

df = pd.read_csv("examples/demo_clean26_50guides.csv")
scored = score_dataframe(
    df,
    model="structko",         # "structko" (primary OOF-ME-XGBoost) or "plain"
    gene_col="ensembl_gene_id",
    with_shap=True,           # adds shap_base_value + shap_L1..shap_L5
)

print(
    scored[
        [
            "ensembl_gene_id",
            "structko_raw_score",
            "structko_calibrated_penetrance",
            "within_gene_rank",
            "shap_L3_3d_x_repair",
        ]
    ].head(10)
)
```

For the full 26-feature schema, interpretation rules, and library design workflow, see **[USER_GUIDE.md](USER_GUIDE.md)**.

---

## Four Operational Rules & Scope Boundaries

1. **Rank strictly *within* each target gene:** `StructKO` is trained on within-gene-centered penetrance targets. Use `within_gene_rank` / `within_gene_percentile` to choose the best guides for a given gene—**never compare raw scores across different genes**.
2. **Pair with an orthogonal genome-wide off-target filter:** `StructKO` predicts on-target functional knockout penetrance only. Pre-filter candidate guides by genomic specificity (e.g., `perfect_match_sites == 1` and `OT > 90 == 0` or aggregate CFD) *before* selecting top guides.
3. **Focus on prospective design:** `StructKO` delivers its main gains when designing libraries *before* screening. Post-hoc single-screen weighting beats unweighted and RRA aggregation but ties matched `RS3` weighting across 30 real cell lines.
4. **Expect isoform gains on spliced genes and use pooled scaffolds:** Layer 4 improves alternatively spliced multi-isoform genes while adding mild noise on constitutive uniform genes; cross-library wins hold cleanly in `Avana → KY` (`Chen2013`), so the released model pools `Avana (Hsu2013) + KY (Chen2013)`.

---

## Repository Structure

```text
StructKO/
├── src/structko/                # Installable Python package & CLI (models + JSON calibrator bundled)
├── examples/                    # 50-guide CLEAN_26 demo CSV + verified reference output
├── tests/                       # Automated unit, parity, TreeSHAP additivity, and CLI tests
├── results/                     # All 23 manuscript benchmark, ablation, TreeSHAP, and audit CSVs
├── audits/                      # Five JSON leakage-guard and pipeline verification logs
├── figures/                     # All 6 publication figures (PNG + vector PDF)
├── data/                        # Small FACS benchmark files + Zenodo manifest for large tables
├── reproducibility/             # Complete Phase 0 -> Phase 10B analysis & figure generation scripts
├── USER_GUIDE.md                # Full user & maintainer documentation
├── pyproject.toml               # PyPI / PEP 621 build configuration
└── environment.yml              # Conda environment for full pipeline reproduction
```

---

## Reproducing the Paper & Accessing Large Datasets

- All **23 summary benchmark/audit/TreeSHAP tables** (`results/`), **5 audit JSONs** (`audits/`), **6 publication figures** (`figures/`), and **all 14 pipeline scripts** (`reproducibility/`) are included directly in this repository.
- Large precomputed modeling tables (`>2 MB` each; `KY_q1_modeling_table.csv`, `Avana_q1_modeling_table.csv`, `Munoz_q1_modeling_table.csv`, `DeWeirdt2022_hg38_base.csv`, caches) are permanently archived on **Zenodo** ([https://doi.org/10.5281/zenodo.24862860](https://doi.org/10.5281/zenodo.24862860); see [data/README.md](data/README.md) and [reproducibility/README.md](reproducibility/README.md)).
- The frozen `v1.0.0` software and model release is permanently archived on **Zenodo** ([https://doi.org/10.5281/zenodo.24862611](https://doi.org/10.5281/zenodo.24862611)).

---

## Citation

If you use `StructKO` in your research, please cite:

> Mahmud S. *StructKO: Predicting CRISPR/Cas9 Functional Knockout Penetrance from AlphaFold2 Protein Structure and DNA Repair Outcomes* (2026). Software repository: https://github.com/sifullah0/StructKO; Code archive: https://doi.org/10.5281/zenodo.24862611; Dataset archive: https://doi.org/10.5281/zenodo.24862860.

*(Machine-readable citation metadata is provided in [CITATION.cff](CITATION.cff).)*

## License

Released under the [MIT License](LICENSE).
