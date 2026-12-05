#!/usr/bin/env python3
"""Phase 1: Build SNP-clean, CN/arm-debiased, vulnerability-weighted KO targets.

Solves all four layers of the averaging-dropout problem:
1. Per-screen Z-standardization + unexpressed-gene chromosome-arm & local-amplicon
   debiasing (Vinceti et al., Genome Biology 2024 principle) so CN-amplification
   and TP53 arm-truncation toxicity never masquerade as functional protein KO.
2. Per-(guide, cell_line) somatic/germline target-SNP masking via
   OmicsGuideMutationsBinary[KY|Avana].csv.
3. Vulnerability-weighted least-squares KO penetrance r_ig restricted to genuinely
   dependent cell lines (AC-Chronos < -0.75, |C_g*| >= 5), placing selective
   cancer oncogenes (BRAF, KRAS, CTNNB1, PAX8, ERBB2) on the exact same [0, 1]
   knockout penetrance scale as pan-essential ribosome/proteasome genes.
4. Exact within-gene zero-mean centering (y_ko_centered, y_ko_scaled) eliminating
   between-gene MERF confounding (Yu et al., Genome Biology 2024), plus
   per-cell-line dependency-matched Munoz 2016 (DLD1, NCI-H1299, RKO) targets.

Run with:
    conda run --no-capture-output -n crispr_score python "Q1 Direction/phase1_build_clean_ko_targets.py"
"""

from __future__ import annotations

import gc
import json
import os
import re
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path("/media/sifu/New Volume/projects/KY")
DOWNLOADS = Path("/home/sifu/Downloads")
SOFTWARE = Path("/home/sifu/Desktop/software")
Q1_DIR = ROOT / "Q1 Direction"
DATA_DIR = Q1_DIR / "data"
AUDIT_DIR = Q1_DIR / "audits"

CENTROMERE_HG38 = {
    "chr1": 123400000, "chr2": 93900000, "chr3": 90900000, "chr4": 50000000,
    "chr5": 48800000, "chr6": 59800000, "chr7": 60100000, "chr8": 45200000,
    "chr9": 43000000, "chr10": 39800000, "chr11": 53400000, "chr12": 35500000,
    "chr13": 17700000, "chr14": 17200000, "chr15": 19000000, "chr16": 36800000,
    "chr17": 25100000, "chr18": 18500000, "chr19": 26200000, "chr20": 28100000,
    "chr21": 12000000, "chr22": 15000000, "chrX": 61000000, "chrY": 10400000,
}


def atomic_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    os.close(fd)
    try:
        df.to_csv(tmp, index=False)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def load_unexpressed_matrix(expr_path: Path, model_ids: list[str], genes: list[str]) -> pd.DataFrame:
    """Return boolean DataFrame (index=Gene_&_entrez_id, columns=ModelID) where True = unexpressed (TPM < 0.5)."""
    expr = pd.read_csv(expr_path, index_col=0, low_memory=False)
    if "IsDefaultEntryForModel" in expr.columns:
        mask = expr["IsDefaultEntryForModel"].astype(str).str.lower().isin({"true", "1", "yes"})
        expr = expr.loc[mask]
    expr = expr.loc[expr["ModelID"].astype(str).isin(set(model_ids))].copy()
    expr = expr.drop_duplicates("ModelID").set_index("ModelID")

    # Map exact "SYMBOL (ENTREZ)" columns or symbol fallback
    col_lookup: dict[str, str] = {}
    sym_lookup: dict[str, str] = {}
    for c in expr.columns:
        col_lookup[c] = c
        m = re.match(r"^(.+?)\s+\(\d+\)$", str(c))
        if m:
            sym_lookup.setdefault(m.group(1), c)

    threshold = float(np.log2(1.5))  # 0.5 TPM
    out = pd.DataFrame(False, index=genes, columns=model_ids)
    matched_genes, expr_cols = [], []
    for g in genes:
        sym = re.sub(r"\s*\(\d+\)\s*$", "", str(g)).strip()
        src_col = col_lookup.get(g) or sym_lookup.get(sym)
        if src_col is not None:
            matched_genes.append(g)
            expr_cols.append(src_col)

    avail_models = [m for m in model_ids if m in expr.index]
    sub = expr.loc[avail_models, expr_cols].apply(pd.to_numeric, errors="coerce")
    unexpr_bool = (sub < threshold).to_numpy().T  # shape: (len(matched_genes), len(avail_models))
    out.loc[matched_genes, avail_models] = unexpr_bool
    return out


def build_depmap_library_targets(
    lib_name: str,
    features_csv: Path,
    lfc_csv: Path,
    snp_csv: Path,
    ssm: pd.DataFrame,
    gene_effect: pd.DataFrame,
    expr_path: Path,
    chronos_eff: pd.Series,
    dep_cutoff: float = -0.75,
    min_dep_lines: int = 5,
) -> tuple[pd.DataFrame, dict]:
    print(f"\n=== Phase 1 [{lib_name}]: Loading guide feature table & LFC matrix ===", flush=True)
    guides = pd.read_csv(features_csv, low_memory=False)
    guide_list = guides["sgRNA"].astype(str).tolist()
    gene_col = guides["Gene_&_entrez_id"].astype(str)
    unique_genes = sorted(gene_col.unique())

    # 1. Passing sequences -> ModelIDs
    sub_ssm = ssm[
        (ssm["Library"].astype(str).str.lower() == lib_name.lower())
        & (ssm["PassesQC"].astype(str).str.lower().isin({"true", "1", "yes"}))
    ].copy()
    seq_to_model = sub_ssm.set_index("SequenceID")["ModelID"].astype(str).to_dict()

    hdr = pd.read_csv(lfc_csv, nrows=0, index_col=0).columns.tolist()
    keep_seqs = [c for c in hdr if c in seq_to_model]
    usecols = [0] + [hdr.index(c) + 1 for c in keep_seqs]
    lfc = pd.read_csv(lfc_csv, index_col=0, usecols=usecols, low_memory=False)
    lfc.index = lfc.index.astype(str)
    lfc = lfc.reindex(guide_list)

    # Collapse replicate sequences to ModelID means
    model_for_col = [seq_to_model[c] for c in lfc.columns]
    z_df = lfc.T.groupby(model_for_col).mean().T
    del lfc
    gc.collect()

    # Z-standardize each cell line screen across all library guides (mean=0, sd=1)
    means = z_df.mean(axis=0, skipna=True)
    sds = z_df.std(axis=0, skipna=True, ddof=1).replace(0, np.nan)
    z_df = z_df.sub(means, axis=1).div(sds, axis=1)
    model_ids = z_df.columns.astype(str).tolist()
    print(f"  {lib_name}: {z_df.shape[0]:,} guides x {z_df.shape[1]:,} passing cell-line models", flush=True)

    # 2. Chromosome-arm & focal-amplicon unexpressed-gene debiasing (Vinceti et al. 2024)
    unexpr_gene_df = load_unexpressed_matrix(expr_path, model_ids, unique_genes)
    unexpr_guide_mask = unexpr_gene_df.reindex(gene_col.tolist()).to_numpy(dtype=bool)

    chroms = guides["chrom"].astype(str).to_numpy()
    pos = pd.to_numeric(guides["cut_pos_1based"], errors="coerce").fillna(0).to_numpy()
    cent = np.array([CENTROMERE_HG38.get(ch, 50_000_000) for ch in chroms])
    arms = np.where(pos <= cent, chroms + "_p", chroms + "_q")

    z_mat = z_df.to_numpy(dtype=np.float32)
    del z_df
    gc.collect()

    # Subtract per-(arm, cell_line) median Z of unexpressed guides (removes arm proximity bias!)
    arm_adjustments = 0
    for arm in np.unique(arms):
        arm_idx = np.flatnonzero(arms == arm)
        if len(arm_idx) < 20:
            continue
        u_mask = unexpr_guide_mask[arm_idx]  # (n_arm_guides, n_models)
        arm_vals = np.where(u_mask, z_mat[arm_idx], np.nan)
        cnt = np.sum(np.isfinite(arm_vals), axis=0)
        with np.errstate(all="ignore"):
            med = np.nanmedian(arm_vals, axis=0)
        valid_m = (cnt >= 10) & np.isfinite(med)
        if np.any(valid_m):
            z_mat[np.ix_(arm_idx, np.flatnonzero(valid_m))] -= med[valid_m].astype(np.float32)
            arm_adjustments += int(valid_m.sum())

    # Detect & mask focal high-CN amplicons via sliding genomic window (2 Mb) of unexpressed neighbors
    amplicon_masked_entries = 0
    for ch in np.unique(chroms):
        ch_idx = np.flatnonzero(chroms == ch)
        if len(ch_idx) < 30:
            continue
        order = ch_idx[np.argsort(pos[ch_idx])]
        ch_pos = pos[order]
        ch_unexpr = unexpr_guide_mask[order]
        ch_z = z_mat[order]
        # Bin chromosome into 2 Mb windows; if >=8 unexpressed guides in a 2 Mb bin have mean Z < -0.60, mask bin in that line!
        bins = (ch_pos // 2_000_000).astype(np.int64)
        for b in np.unique(bins):
            b_local = np.flatnonzero(bins == b)
            if len(b_local) < 8:
                continue
            u_b = ch_unexpr[b_local]
            u_cnt = u_b.sum(axis=0)
            with np.errstate(all="ignore"):
                u_mean = np.nanmean(np.where(u_b, ch_z[b_local], np.nan), axis=0)
            amp_models = np.flatnonzero((u_cnt >= 8) & np.isfinite(u_mean) & (u_mean < -0.60))
            if len(amp_models) > 0:
                global_rows = order[b_local]
                amplicon_masked_entries += int(len(global_rows) * len(amp_models))
                z_mat[np.ix_(global_rows, amp_models)] = np.nan

    # Explicit DepMap 25Q3 WGS Gene-Level Copy-Number correction & focal-amplicon masking
    wgs_cn_masked_entries = 0
    wgs_cn_slope_models = 0
    cn_candidates = (
        ROOT / "OmicsCNGeneWGS.csv",
        ROOT / "OmicsCNGene.csv",
        DOWNLOADS / "OmicsCNGeneWGS.csv",
        DOWNLOADS / "OmicsCNGene.csv",
    )
    cn_path = next((p for p in cn_candidates if p.is_file()), None)
    if cn_path is not None:
        print(f"  Applying explicit WGS Copy-Number slope debiasing & amplicon masking from {cn_path.name}...", flush=True)
        cn_raw = pd.read_csv(cn_path, index_col=0, low_memory=False)
        if "IsDefaultEntryForModel" in cn_raw.columns:
            cn_raw = cn_raw[cn_raw["IsDefaultEntryForModel"].astype(str).str.lower().isin({"true", "1", "yes"})]
        if "ModelID" in cn_raw.columns:
            cn_raw = cn_raw.drop_duplicates("ModelID").set_index("ModelID")

        # Map gene columns ("SYMBOL (ENTREZ)" or symbol fallback)
        cn_col_lookup = {str(c): str(c) for c in cn_raw.columns}
        cn_sym_lookup: dict[str, str] = {}
        for c in cn_raw.columns:
            m_re = re.match(r"^(.+?)\s+\(\d+\)$", str(c))
            if m_re:
                cn_sym_lookup.setdefault(m_re.group(1), str(c))

        common_m = [m for m in model_ids if m in cn_raw.index]
        m_pos = np.array([model_ids.index(m) for m in common_m], dtype=np.int64)
        matched_g, cn_cols = [], []
        for g in unique_genes:
            sym = re.sub(r"\s*\(\d+\)\s*$", "", str(g)).strip()
            sc = cn_col_lookup.get(g) or cn_sym_lookup.get(sym)
            if sc is not None:
                matched_g.append(g)
                cn_cols.append(sc)

        cn_gene_mat = cn_raw.loc[common_m, cn_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32).T  # (n_matched_g, n_common_m)
        del cn_raw
        gc.collect()

        g_to_cn_row = {g: i for i, g in enumerate(matched_g)}
        guide_cn_idx = np.array([g_to_cn_row.get(g, -1) for g in gene_col.tolist()], dtype=np.int32)
        has_cn_g = guide_cn_idx >= 0
        # Build guide-level CN array for common_m (n_guides_with_cn, n_common_m)
        cn_guide_sub = cn_gene_mat[guide_cn_idx[has_cn_g]]
        z_sub_view = z_mat[np.ix_(np.flatnonzero(has_cn_g), m_pos)]
        unexpr_sub = unexpr_guide_mask[np.ix_(np.flatnonzero(has_cn_g), m_pos)]

        # 2a. Per-cell-line linear CN cutting-toxicity slope estimated strictly on unexpressed guides (TPM < 0.5)
        excess_cn = np.maximum(0.0, cn_guide_sub - 1.0)  # diploid = log2(1+1) = 1.0; excess > 0 = copy gain
        for j in range(len(common_m)):
            u_j = unexpr_sub[:, j] & np.isfinite(z_sub_view[:, j]) & np.isfinite(excess_cn[:, j])
            if int(u_j.sum()) < 50:
                continue
            xj = excess_cn[u_j, j]
            yj = z_sub_view[u_j, j]
            vx = float(np.var(xj))
            if vx < 1e-4:
                continue
            slope = float(np.cov(xj, yj, ddof=0)[0, 1] / vx)
            if slope < 0.0:  # CN gains cause negative Z depletion artifact; remove strictly negative toxicity slope!
                z_sub_view[:, j] -= (slope * excess_cn[:, j]).astype(np.float32)
                wgs_cn_slope_models += 1

        # 2b. Mask extreme focal amplifications: log2(rel_CN + 1) > 2.0 (rel_CN > 3.0x ploidy, ~6+ copies!)
        high_amp = np.isfinite(cn_guide_sub) & (cn_guide_sub > 2.0)
        wgs_cn_masked_entries = int(high_amp.sum())
        z_sub_view[high_amp] = np.nan
        z_mat[np.ix_(np.flatnonzero(has_cn_g), m_pos)] = z_sub_view
        del cn_gene_mat, cn_guide_sub, excess_cn, high_amp, z_sub_view, unexpr_sub
        gc.collect()
        print(f"  WGS CN debiasing: slope_corrected_models={wgs_cn_slope_models:,}/{len(common_m):,}, high_amp_masked={wgs_cn_masked_entries:,}", flush=True)

    # 3. Mask target-site SNP mismatches per (guide, cell_line)
    snp_masked_entries = 0
    if snp_csv.is_file():
        snp_hdr = pd.read_csv(snp_csv, nrows=0).columns.tolist()
        keep_snp_m = [c for c in snp_hdr if c in set(model_ids)]
        snp_df = pd.read_csv(snp_csv, usecols=["sgRNA", *keep_snp_m], low_memory=False)
        snp_df["sgRNA"] = snp_df["sgRNA"].astype(str)
        snp_df = snp_df.drop_duplicates("sgRNA").set_index("sgRNA").reindex(guide_list)
        m_idx = np.array([model_ids.index(c) for c in keep_snp_m], dtype=np.int64)
        snp_bool = snp_df.to_numpy(dtype=np.float32) >= 1.0
        snp_masked_entries = int(np.nansum(snp_bool))
        sub_view = z_mat[:, m_idx]
        sub_view[snp_bool] = np.nan
        z_mat[:, m_idx] = sub_view
        del snp_df, snp_bool
        gc.collect()
    print(f"  Debiasing complete: arm_adjustments={arm_adjustments:,}, amplicon_masked={amplicon_masked_entries:,}, snp_masked={snp_masked_entries:,}", flush=True)

    # 4. Vulnerability-weighted least-squares KO penetrance over dependent cell lines (AC-Chronos < dep_cutoff)
    ge_models = [m for m in model_ids if m in gene_effect.index]
    m_ge_idx = np.array([model_ids.index(m) for m in ge_models], dtype=np.int64)
    z_ge = z_mat[:, m_ge_idx]  # (n_guides, n_ge_models)

    n_guides = len(guides)
    r_ig = np.full(n_guides, np.nan, dtype=np.float64)
    dep_z_mean = np.full(n_guides, np.nan, dtype=np.float64)
    n_dep_used = np.zeros(n_guides, dtype=np.int32)
    gene_dep_lines_total = np.zeros(n_guides, dtype=np.int32)
    gene_chronos_p05 = np.full(n_guides, np.nan, dtype=np.float64)
    gene_chronos_mean = np.full(n_guides, np.nan, dtype=np.float64)

    g_to_rows = guides.groupby("Gene_&_entrez_id", sort=False).indices
    ge_col_set = set(gene_effect.columns)

    for g_name, rows in g_to_rows.items():
        if g_name not in ge_col_set:
            continue
        v_vec = pd.to_numeric(gene_effect.loc[ge_models, g_name], errors="coerce").to_numpy(dtype=np.float64)
        if not np.isfinite(v_vec).any():
            continue
        gene_chronos_mean[rows] = float(np.nanmean(v_vec))
        gene_chronos_p05[rows] = float(np.nanquantile(v_vec, 0.05))

        dep_mask = np.isfinite(v_vec) & (v_vec < dep_cutoff)
        n_dep_g = int(dep_mask.sum())
        gene_dep_lines_total[rows] = n_dep_g
        if n_dep_g < min_dep_lines:
            continue

        dep_cols = np.flatnonzero(dep_mask)
        w = -v_vec[dep_cols]  # positive weights (-V_gc > 0.75)
        z_sub = -z_ge[np.ix_(rows, dep_cols)].astype(np.float64)  # positive = stronger dropout

        valid = np.isfinite(z_sub)
        n_valid = valid.sum(axis=1)
        n_dep_used[rows] = n_valid

        num = np.where(valid, z_sub * w[None, :], 0.0).sum(axis=1)
        den = np.where(valid, (w[None, :] ** 2), 0.0).sum(axis=1)
        ok_rows = (n_valid >= min_dep_lines) & (den > 0)
        if np.any(ok_rows):
            r_vals = np.full(len(rows), np.nan)
            r_vals[ok_rows] = num[ok_rows] / den[ok_rows]
            r_ig[rows] = r_vals
            with np.errstate(all="ignore"):
                dep_z_mean[rows] = np.where(ok_rows, np.nanmean(z_sub, axis=1), np.nan)

    # 5. MERF-safe within-gene zero-mean centering & scaling (grouped by ensembl_gene_id)
    out = pd.DataFrame({
        "row_id": np.arange(n_guides, dtype=np.int64),
        "sgRNA": guides["sgRNA"].astype(str),
        "Gene_&_entrez_id": gene_col,
        "ensembl_gene_id": guides["ensembl_gene_id"].astype(str),
        "legacy_avg_dropout_z": pd.to_numeric(guides["avg_dropout_z"], errors="coerce"),
        "gene_chronos_mean": gene_chronos_mean,
        "gene_chronos_p05": gene_chronos_p05,
        "gene_dep_lines_total": gene_dep_lines_total,
        "guide_dep_lines_used": n_dep_used,
        "dep_context_dropout_z_pos": dep_z_mean,
        "ko_penetrance_raw": r_ig,
        "chronos_inferred_efficacy": guides["sgRNA"].astype(str).map(chronos_eff),
    })

    # Categorize gene essentiality regime for stratified benchmarks!
    dep_frac = gene_dep_lines_total / max(1, len(ge_models))
    out["dependency_regime"] = np.select(
        [
            dep_frac >= 0.80,
            (dep_frac >= 0.25) & (dep_frac < 0.80),
            (gene_dep_lines_total >= min_dep_lines) & (dep_frac < 0.25),
        ],
        ["pan_essential", "broad_selective", "cancer_specific_selective"],
        default="insufficient_or_nonessential",
    )

    # Compute exact zero-mean within-gene target for eligible genes (>=3 valid guides in gene)
    elig_mask = out["ko_penetrance_raw"].notna() & out["ensembl_gene_id"].notna() & (out["ensembl_gene_id"] != "nan")
    guide_counts = out.loc[elig_mask].groupby("ensembl_gene_id")["ko_penetrance_raw"].transform("count")
    elig_gene_rows = elig_mask[elig_mask].index[guide_counts >= 3]

    out["ko_eligible_train"] = False
    out.loc[elig_gene_rows, "ko_eligible_train"] = True

    g_means = out.loc[out["ko_eligible_train"]].groupby("ensembl_gene_id")["ko_penetrance_raw"].transform("mean")
    g_sds = out.loc[out["ko_eligible_train"]].groupby("ensembl_gene_id")["ko_penetrance_raw"].transform("std").fillna(0.0)

    out["y_ko_centered"] = np.nan
    out["y_ko_scaled"] = np.nan
    out.loc[out["ko_eligible_train"], "y_ko_centered"] = out.loc[out["ko_eligible_train"], "ko_penetrance_raw"] - g_means
    out.loc[out["ko_eligible_train"], "y_ko_scaled"] = (
        out.loc[out["ko_eligible_train"], "ko_penetrance_raw"] - g_means
    ) / (g_sds + 0.15)

    # Hard assertion: exact zero mean within every eligible training gene!
    max_gene_mean_drift = float(
        out.loc[out["ko_eligible_train"]].groupby("ensembl_gene_id")["y_ko_centered"].mean().abs().max()
    )
    if max_gene_mean_drift > 1e-10:
        raise RuntimeError(f"Within-gene zero-mean check failed: {max_gene_mean_drift}")

    # Check famous cancer-specific oncogenes!
    oncogene_check = {}
    for onc in ["BRAF (673)", "KRAS (3845)", "CTNNB1 (1499)", "PIK3CA (5290)", "PAX8 (7849)", "ERBB2 (2064)", "MYC (4609)"]:
        sub_o = out[out["Gene_&_entrez_id"] == onc]
        if not sub_o.empty:
            oncogene_check[onc] = {
                "dep_lines": int(sub_o["gene_dep_lines_total"].iloc[0]),
                "legacy_avg_dropout_z_mean": float(sub_o["legacy_avg_dropout_z"].mean()),
                "new_dep_dropout_z_pos_mean": float(sub_o["dep_context_dropout_z_pos"].mean()),
                "new_ko_penetrance_mean": float(sub_o["ko_penetrance_raw"].mean()),
                "new_ko_penetrance_spread": float(sub_o["ko_penetrance_raw"].max() - sub_o["ko_penetrance_raw"].min()),
            }

    ok_c = out["ko_eligible_train"] & out["chronos_inferred_efficacy"].notna()
    audit = {
        "library": lib_name,
        "total_guides": int(n_guides),
        "passing_models": int(len(model_ids)),
        "arm_adjustments": arm_adjustments,
        "amplicon_masked_entries": amplicon_masked_entries,
        "wgs_cn_slope_models": wgs_cn_slope_models,
        "wgs_cn_masked_entries": wgs_cn_masked_entries,
        "snp_masked_entries": snp_masked_entries,
        "ko_eligible_guides": int(out["ko_eligible_train"].sum()),
        "ko_eligible_genes": int(out.loc[out["ko_eligible_train"], "ensembl_gene_id"].nunique()),
        "regime_gene_counts": {
            k: int(v) for k, v in out.loc[out["ko_eligible_train"]].groupby("dependency_regime")["ensembl_gene_id"].nunique().items()
        },
        "max_within_gene_mean_abs": max_gene_mean_drift,
        "spearman_ko_penetrance_vs_chronos_eff_all_elig": float(
            spearmanr(out.loc[ok_c, "ko_penetrance_raw"], out.loc[ok_c, "chronos_inferred_efficacy"]).statistic
        ),
        "oncogene_recovery_audit": oncogene_check,
    }
    atomic_csv(out, DATA_DIR / f"{lib_name}_clean_ko_targets.csv")
    print(f"  Saved {lib_name}: {audit['ko_eligible_guides']:,} eligible guides across {audit['ko_eligible_genes']:,} genes -> { audit['regime_gene_counts'] }", flush=True)
    return out, audit


def build_munoz_per_line_targets(gene_effect: pd.DataFrame) -> dict:
    print("\n=== Phase 1 [Munoz]: Extracting per-cell-line (DLD1, NCI-H1299, RKO) targets ===", flush=True)
    mz = pd.read_csv(ROOT / "munoz_2016_hg38_mapped.csv", low_memory=False)
    xl = pd.read_excel(ROOT / "munoz2016.xlsx", sheet_name="Sheet2")
    xl = xl[xl["sgRNASeq"].notna() & (xl["sgRNASeq"].astype(str).str.strip().str.len() == 20)].copy()

    # Standardize each cell line across all 54,453 sequence-bearing Munoz records (exact contract!)
    line_cols = {"DLD1": "DLD1 Z-score", "H1299": "NCI-H1299 Z-score", "RKO": "RKO Z-score"}
    for short, raw_c in line_cols.items():
        vals = pd.to_numeric(xl[raw_c], errors="coerce")
        xl[f"z_{short.lower()}"] = (vals - vals.mean()) / vals.std(ddof=1)

    key_xl = xl[["CRISPR_NAME", "z_dld1", "z_h1299", "z_rko"]].drop_duplicates("CRISPR_NAME")
    merged = mz[["CRISPR_NAME", "sgRNA", "rs3_30mer", "Gene_&_entrez_id", "ensembl_gene_id", "avg_dropout_z"]].merge(
        key_xl, on="CRISPR_NAME", how="left", validate="many_to_one"
    )
    calc_avg = merged[["z_dld1", "z_h1299", "z_rko"]].mean(axis=1)
    max_diff = float((calc_avg - pd.to_numeric(merged["avg_dropout_z"], errors="coerce")).abs().max())
    if max_diff > 1e-8:
        raise RuntimeError(f"Munoz 3-line Z-score reconstruction mismatch: max_diff={max_diff}")
    merged["primary_unique"] = ~merged.duplicated("rs3_30mer", keep="first")

    # Map Chronos GeneEffect for DLD1 (ACH-001061), H1299 (ACH-000510), RKO (ACH-000943)
    model_map = {"dld1": "ACH-001061", "h1299": "ACH-000510", "rko": "ACH-000943"}
    for short, ach in model_map.items():
        eff = pd.to_numeric(gene_effect.loc[ach], errors="coerce")
        merged[f"chronos_{short}"] = merged["Gene_&_entrez_id"].map(eff)

    # Compute dependency-matched Munoz KO penetrance (using cell lines where Chronos < -0.75, or fallback gene median Z < -0.75 for POLR2A!)
    n = len(merged)
    r_mz = np.full(n, np.nan, dtype=float)
    dep_lines_mz = np.zeros(n, dtype=np.int32)
    dep_mask_str = [""] * n

    for g_id, idx in merged.groupby("ensembl_gene_id", sort=False).indices.items():
        sub = merged.iloc[idx]
        active_lines = []
        weights = []
        for short in ("dld1", "h1299", "rko"):
            ch_val = sub[f"chronos_{short}"].iloc[0]
            med_z = float(sub[f"z_{short}"].median())
            if (np.isfinite(ch_val) and ch_val < -0.75) or (not np.isfinite(ch_val) and med_z < -0.75):
                active_lines.append(short)
                weights.append(float(-ch_val) if np.isfinite(ch_val) else float(-med_z))
        if not active_lines:
            continue
        w = np.array(weights, dtype=float)
        z_mat = np.column_stack([-sub[f"z_{s}"].to_numpy(dtype=float) for s in active_lines])
        r_vals = (z_mat @ w) / float(np.sum(w ** 2))
        r_mz[idx] = r_vals
        dep_lines_mz[idx] = len(active_lines)
        tag = "+".join(active_lines)
        for ii in idx:
            dep_mask_str[ii] = tag

    merged["munoz_dep_lines_count"] = dep_lines_mz
    merged["munoz_dep_lines_used"] = dep_mask_str
    merged["munoz_ko_penetrance_raw"] = r_mz
    merged["munoz_ko_eligible"] = merged["munoz_ko_penetrance_raw"].notna() & merged["primary_unique"]
    uniq_stats = (
        merged.loc[merged["munoz_ko_eligible"]]
        .groupby("ensembl_gene_id")["munoz_ko_penetrance_raw"]
        .agg(_gm="mean", _gs="std")
    )
    uniq_stats["_gs"] = uniq_stats["_gs"].fillna(0.0)
    gm_all = merged["ensembl_gene_id"].map(uniq_stats["_gm"])
    gs_all = merged["ensembl_gene_id"].map(uniq_stats["_gs"])
    has_stat = merged["munoz_ko_penetrance_raw"].notna() & gm_all.notna()
    merged["y_ko_centered"] = np.where(has_stat, merged["munoz_ko_penetrance_raw"] - gm_all, np.nan)
    merged["y_ko_scaled"] = np.where(has_stat, (merged["munoz_ko_penetrance_raw"] - gm_all) / (gs_all + 0.15), np.nan)

    atomic_csv(merged, DATA_DIR / "Munoz_clean_ko_targets.csv")

    selective_examples = {}
    for sym in ["CTNNB1 (1499)", "KRAS (3845)", "BRAF (673)", "SF3B1 (23451)", "POLR2A (5430)"]:
        s = merged[merged["Gene_&_entrez_id"] == sym]
        if not s.empty:
            selective_examples[sym] = {
                "dep_lines_used": s["munoz_dep_lines_used"].iloc[0],
                "chronos_dld1_h1299_rko": [
                    None if pd.isna(s[f"chronos_{k}"].iloc[0]) else round(float(s[f"chronos_{k}"].iloc[0]), 3)
                    for k in ("dld1", "h1299", "rko")
                ],
            }
    info = {
        "rows": int(n),
        "munoz_ko_eligible_rows": int(merged["munoz_ko_eligible"].sum()),
        "munoz_ko_eligible_genes": int(merged.loc[merged["munoz_ko_eligible"], "ensembl_gene_id"].nunique()),
        "selective_gene_line_routing": selective_examples,
    }
    print(f"  Saved Munoz per-line targets: {json.dumps(info, indent=2)}", flush=True)
    return info


def summarize_existing_depmap(lib_name: str, path: Path) -> dict:
    out = pd.read_csv(path, low_memory=False)
    oncogene_check = {}
    for onc in ["BRAF (673)", "KRAS (3845)", "CTNNB1 (1499)", "PIK3CA (5290)", "PAX8 (7849)", "ERBB2 (2064)", "MYC (4609)"]:
        sub_o = out[out["Gene_&_entrez_id"] == onc]
        if not sub_o.empty:
            oncogene_check[onc] = {
                "dep_lines": int(sub_o["gene_dep_lines_total"].iloc[0]),
                "legacy_avg_dropout_z_mean": float(sub_o["legacy_avg_dropout_z"].mean()),
                "new_dep_dropout_z_pos_mean": float(sub_o["dep_context_dropout_z_pos"].mean()),
                "new_ko_penetrance_mean": float(sub_o["ko_penetrance_raw"].mean()),
                "new_ko_penetrance_spread": float(sub_o["ko_penetrance_raw"].max() - sub_o["ko_penetrance_raw"].min()),
            }
    ok_c = out["ko_eligible_train"] & out["chronos_inferred_efficacy"].notna()
    return {
        "library": lib_name,
        "total_guides": int(len(out)),
        "ko_eligible_guides": int(out["ko_eligible_train"].sum()),
        "ko_eligible_genes": int(out.loc[out["ko_eligible_train"], "ensembl_gene_id"].nunique()),
        "regime_gene_counts": {
            k: int(v) for k, v in out.loc[out["ko_eligible_train"]].groupby("dependency_regime")["ensembl_gene_id"].nunique().items()
        },
        "max_within_gene_mean_abs": float(
            out.loc[out["ko_eligible_train"]].groupby("ensembl_gene_id")["y_ko_centered"].mean().abs().max()
        ),
        "spearman_ko_penetrance_vs_chronos_eff_all_elig": float(
            spearmanr(out.loc[ok_c, "ko_penetrance_raw"], out.loc[ok_c, "chronos_inferred_efficacy"]).statistic
        ),
        "oncogene_recovery_audit": oncogene_check,
    }


def main() -> None:
    import sys
    skip_existing = "--skip-existing" in sys.argv
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    ge = pd.read_csv(ROOT / "CRISPRGeneEffect.csv", index_col=0, low_memory=False)
    ky_out_p = DATA_DIR / "KY_clean_ko_targets.csv"
    av_out_p = DATA_DIR / "Avana_clean_ko_targets.csv"

    if skip_existing and ky_out_p.is_file() and av_out_p.is_file():
        print("Reusing existing KY and Avana clean target CSVs...", flush=True)
        ky_audit = summarize_existing_depmap("KY", ky_out_p)
        av_audit = summarize_existing_depmap("Avana", av_out_p)
    else:
        ssm = pd.read_csv(ROOT / "ScreenSequenceMap.csv", low_memory=False)
        eff_df = pd.read_csv(SOFTWARE / "CRISPRInferredGuideEfficacy.csv")
        chronos_eff = eff_df.drop_duplicates("sgRNA").set_index("sgRNA")["Efficacy"]
        expr_path = ROOT / "OmicsExpressionTPMLogp1HumanProteinCodingGenesStranded.csv"
        _, ky_audit = build_depmap_library_targets(
            "KY", ROOT / "KY_with_features_final.csv", ROOT / "KYLogfoldChange.csv",
            ROOT / "OmicsGuideMutationsBinaryKY.csv", ssm, ge, expr_path, chronos_eff,
        )
        _, av_audit = build_depmap_library_targets(
            "Avana", ROOT / "Avana_with_features_final.csv", DOWNLOADS / "AvanaLogfoldChange.csv",
            DOWNLOADS / "OmicsGuideMutationsBinaryAvana.csv", ssm, ge, expr_path, chronos_eff,
        )
    mz_audit = build_munoz_per_line_targets(ge)

    full_audit = {"KY": ky_audit, "Avana": av_audit, "Munoz": mz_audit}
    audit_path = AUDIT_DIR / "phase1_clean_ko_targets_audit.json"
    audit_path.write_text(json.dumps(full_audit, indent=2) + "\n")
    print(f"\nSaved Phase 1 audit -> {audit_path}", flush=True)


if __name__ == "__main__":
    main()
