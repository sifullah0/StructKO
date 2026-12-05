#!/usr/bin/env python3
"""
Phase 10: Oxford Bioinformatics Hardening & Mechanistic Isolation Suite.

Executes four targeted experiments requested in the second peer review:
  1. Objective 1 — Four-Way Within-Layer-3 Ablation (Forward + Reverse Order):
       L1+L2 -> +Cons/Pfam main -> +Cons/Pfam×InFrame -> +AlphaFold pLDDT main
             -> +AlphaFold pLDDT×InFrame/Disordered (= full L1..L3)
       PLUS reverse order: L1+L2 -> +AlphaFold(main+interactions) -> +Cons/Pfam(main+interactions)
       Evaluated across all 3 independent cohorts (DeWeirdt 2022 [3 tracrs],
       Muñoz 2016 [All96, 26 Unseen], DepMap cross-library CV [Avana->KY, KY->Avana]).
  2. Objective 4A — Ensembl Release 111 Paralogy-Cluster Leakage Guard:
       Blocks all Ensembl paralogs of held-out genes from external training pools
       AND groups paralog connected components in 5-fold cross-library CV.
  3. Objective 4B — Across-Seed Variance Audit (5 random seeds: 42, 101, 202, 303, 404).
  4. Objective 4C — Layer-4 Monotone-Constraint Sensitivity Check (use_mono=True vs False),
       overall and stratified by Multi-Isoform Spliced vs. Constitutive Uniform genes.

Outputs:
  - results/phase10_within_layer3_ablation.csv
  - results/phase10_paralogy_leakage_guard.csv
  - results/phase10_seed_variance_audit.csv
  - results/phase10_layer4_monotone_sensitivity.csv
  - audits/phase10_hardening_summary.json

Run:
  conda run --no-capture-output -n crispr_score python "Q1 Direction/phase10_bioinformatics_hardening.py"
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from phase6_merf_and_l4_refinement import (
    CLEAN_26,
    L1_CLEAN,
    L2_CLEAN,
    L3_CLEAN,
    add_lib_standardized_target,
    atomic_csv,
    prepare_external_datasets,
)
from phase7_vbc_rs3_statistical_benchmark import attach_vbc, extract_vbc_lookup
import phase8_hardened_core_and_tiers as p8
from phase8_hardened_core_and_tiers import (
    OOFMixedEffectsXGBoost,
    bh_fdr,
    detailed_paired_stats,
    holm_bonferroni,
    predict_model,
)

Q1_DIR = Path(__file__).resolve().parent
ROOT = Q1_DIR.parent
DATA_DIR = Q1_DIR / "data"
EXT_DIR = Q1_DIR / "external_benchmarks"
RES_DIR = Q1_DIR / "results"
AUDIT_DIR = Q1_DIR / "audits"

# Within-Layer-3 feature subsets
L12 = L1_CLEAN + L2_CLEAN  # 5 feats
F_3A_CONSPFAM_MAIN = L12 + ["conservation_score", "pfam_domain_binary"]  # 7
F_3B_CONSPFAM_INT = F_3A_CONSPFAM_MAIN + ["inframe_x_conservation", "inframe_x_pfam"]  # 9
F_3C_PLUS_PLDDT_MAIN = F_3B_CONSPFAM_INT + ["plddt_at_cut"]  # 10
F_3D_FULL_L3 = F_3C_PLUS_PLDDT_MAIN + ["inframe_x_plddt", "inframe_x_disordered"]  # 12 (= L1+L2+L3)
# Reverse-order check: AlphaFold BEFORE Conservation/Pfam
F_3R_AF_MAIN_ONLY = L12 + ["plddt_at_cut"]  # 6
F_3R_AF_ONLY = L12 + ["plddt_at_cut", "inframe_x_plddt", "inframe_x_disordered"]  # 8

L3_SUBSETS = [
    ("0_L1_L2_Base", L12),
    ("1_Plus_ConsPfam_Main", F_3A_CONSPFAM_MAIN),
    ("2_Plus_ConsPfam_x_InFrame", F_3B_CONSPFAM_INT),
    ("3_Plus_AF_pLDDT_Main", F_3C_PLUS_PLDDT_MAIN),
    ("4_Full_L3_Plus_AF_x_InFrame", F_3D_FULL_L3),
    ("R1_AF_pLDDT_Main_Only", F_3R_AF_MAIN_ONLY),
    ("R2_AF_Full_NoConsPfam", F_3R_AF_ONLY),
]

L3_COMPARISONS = [
    ("Step1_ConsPfam_Main_over_L1L2", "1_Plus_ConsPfam_Main", "0_L1_L2_Base"),
    ("Step2_ConsPfam_Int_over_Main", "2_Plus_ConsPfam_x_InFrame", "1_Plus_ConsPfam_Main"),
    ("Step3_AF_pLDDT_Main_over_ConsPfam", "3_Plus_AF_pLDDT_Main", "2_Plus_ConsPfam_x_InFrame"),
    ("Step4_AF_Int_over_AF_Main", "4_Full_L3_Plus_AF_x_InFrame", "3_Plus_AF_pLDDT_Main"),
    ("Total_AF_Marginal_over_ConsPfam", "4_Full_L3_Plus_AF_x_InFrame", "2_Plus_ConsPfam_x_InFrame"),
    ("Reverse_AF_Full_over_L1L2", "R2_AF_Full_NoConsPfam", "0_L1_L2_Base"),
    ("Reverse_ConsPfam_Marginal_over_AF", "4_Full_L3_Plus_AF_x_InFrame", "R2_AF_Full_NoConsPfam"),
    ("Total_L3_over_L1L2", "4_Full_L3_Plus_AF_x_InFrame", "0_L1_L2_Base"),
]


class UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        p = self.parent.setdefault(x, x)
        while p != self.parent[p]:
            self.parent[p] = self.parent[self.parent[p]]
            p = self.parent[p]
        return p

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def load_paralog_graph(min_perc_id: float = 0.0) -> tuple[dict[str, set[str]], UnionFind]:
    p_path = ROOT / "paralog_identity_release111_long.csv"
    pdf = pd.read_csv(p_path, usecols=["gene_id_a", "gene_id_b", "perc_id_min"])
    if min_perc_id > 0:
        pdf = pdf[pd.to_numeric(pdf["perc_id_min"], errors="coerce") >= min_perc_id]
    adj: dict[str, set[str]] = {}
    uf = UnionFind()
    for ga, gb in zip(pdf["gene_id_a"].astype(str), pdf["gene_id_b"].astype(str)):
        if ga == gb:
            continue
        adj.setdefault(ga, set()).add(gb)
        adj.setdefault(gb, set()).add(ga)
        uf.union(ga, gb)
    return adj, uf


def get_deweirdt_common_df(tl_vbc: pd.DataFrame, lfc_col: str, rs3_seq_col: str, rs3_st_col: str) -> pd.DataFrame:
    cur = tl_vbc.copy()
    cur["rs3_seq_matched"] = pd.to_numeric(cur[rs3_seq_col], errors="coerce")
    common = (
        (~cur["in_rs3_train_spacer"])
        & (cur["Category"] == "Essential")
        & cur[lfc_col].notna()
        & cur[rs3_st_col].notna()
        & cur["vbc_score_official"].notna()
        & cur["Rule Set 2 score"].notna()
    )
    return cur[common].copy()


def get_munoz_common_df(mz_df: pd.DataFrame) -> pd.DataFrame:
    common = (
        mz_df["munoz_ko_penetrance_raw"].notna()
        & mz_df["rs3_seq_target_matched"].notna()
        & mz_df["vbc_score_official"].notna()
    )
    return mz_df[common].copy()


def oof_cross_lib_predict(
    tr_df: pd.DataFrame,
    te_df: pd.DataFrame,
    feat_list: list[str],
    group_col: str = "ensembl_gene_id",
    use_mono: bool = True,
    seed: int = 42,
) -> np.ndarray:
    """Strict 5-fold group-isolated cross-library prediction (blocking test genes/clusters in each fold)."""
    gkf = GroupKFold(n_splits=5)
    preds = np.full(len(te_df), np.nan, dtype=float)
    te_groups = te_df[group_col].astype(str).to_numpy()
    tr_groups = tr_df[group_col].astype(str)
    for _, val_idx in gkf.split(te_df, groups=te_groups):
        val_g = set(te_groups[val_idx])
        tr_sub = tr_df[~tr_groups.isin(val_g)].copy()
        mod = OOFMixedEffectsXGBoost(
            feat_list, use_mono=use_mono, use_gene_weights=True, n_em_iters=5, n_estimators=220, oof_folds=5
        ).fit(tr_sub)
        preds[val_idx] = predict_model(mod, te_df.iloc[val_idx], feat_list)
    return preds


def run_exp1_within_layer3_ablation(
    ky_df: pd.DataFrame,
    av_df: pd.DataFrame,
    tl_vbc: pd.DataFrame,
    mz_common: pd.DataFrame,
    ext_block_genes: set[str],
    mz_block_genes: set[str],
) -> pd.DataFrame:
    print("\n=== Experiment 1: 4-Way Within-Layer-3 Ablation (Forward + Reverse) Across All 3 Independent Cohorts ===", flush=True)
    pooled = pd.concat([ky_df, av_df], ignore_index=True)
    tr_dw = pooled[~pooled["ensembl_gene_id"].isin(ext_block_genes)].copy()
    tr_mz = pooled[~pooled["ensembl_gene_id"].isin(mz_block_genes)].copy()

    # Fit all 7 nested models on DeWeirdt-blocked and Muñoz-blocked pools
    dw_models: dict[str, tuple[Any, list[str]]] = {}
    mz_models: dict[str, tuple[Any, list[str]]] = {}
    for name, fl in L3_SUBSETS:
        print(f"  Fitting {name} ({len(fl)} feats) on DeWeirdt-blocked & Muñoz-blocked pools...", flush=True)
        dw_models[name] = (
            OOFMixedEffectsXGBoost(fl, use_mono=False, use_gene_weights=True, n_em_iters=5, n_estimators=220, oof_folds=5).fit(tr_dw),
            fl,
        )
        mz_models[name] = (
            OOFMixedEffectsXGBoost(fl, use_mono=False, use_gene_weights=True, n_em_iters=5, n_estimators=220, oof_folds=5).fit(tr_mz),
            fl,
        )

    rows = []

    # Cohort 1: DeWeirdt 2022 A375 Tiling (3 nested tracrRNAs)
    for screen_name, lfc_col, rs3_seq_col, rs3_st_col in [
        ("DeWeirdt2022_Hsu2013", "Hsu_2013_lfc", "RS3 Sequence Score (Hsu2013 tracr)", "RS3 Sequence (Hsu2013 tracr) + Target Score"),
        ("DeWeirdt2022_Chen2013", "Chen_2013_lfc", "RS3 Sequence Score (Chen2013 tracr)", "RS3 Sequence (Chen2013 tracr) + Target Score"),
        ("DeWeirdt2022_DeWeirdt2020", "DeWeirdt_2020_lfc", "RS3 Sequence Score (Chen2013 tracr)", "RS3 Sequence (Chen2013 tracr) + Target Score"),
    ]:
        ess = get_deweirdt_common_df(tl_vbc, lfc_col, rs3_seq_col, rs3_st_col)
        preds = {name: predict_model(mo, ess, fl) for name, (mo, fl) in dw_models.items()}
        y = -pd.to_numeric(ess[lfc_col], errors="coerce").to_numpy(dtype=float)
        g = ess["ensembl_gene_id"].astype(str).to_numpy()
        for cmp_name, ka, kb in L3_COMPARISONS:
            st = detailed_paired_stats(y, preds[ka], preds[kb], g, n_boot=2000)
            rows.append({"cohort": "Cohort1_DeWeirdt2022_A375", "condition": screen_name, "step": cmp_name, "model_a": ka, "model_b": kb, **st})

    # Cohort 2: Muñoz 2016 Tiling (All96 + nested 26 RS3-Unseen)
    mz_preds = {name: predict_model(mo, mz_common, fl) for name, (mo, fl) in mz_models.items()}
    for cond_name, mask in [
        ("Munoz_All96_CommonVBC", np.ones(len(mz_common), dtype=bool)),
        ("Munoz_26_RS3_Unseen_CommonVBC", ~mz_common["in_rs3_munoz_train_gene"].to_numpy(dtype=bool)),
    ]:
        y = mz_common.loc[mask, "munoz_ko_penetrance_raw"].to_numpy(dtype=float)
        g = mz_common.loc[mask, "ensembl_gene_id"].astype(str).to_numpy()
        for cmp_name, ka, kb in L3_COMPARISONS:
            st = detailed_paired_stats(y, mz_preds[ka][mask], mz_preds[kb][mask], g, n_boot=2000)
            rows.append({"cohort": "Cohort2_Munoz2016_Tiling", "condition": cond_name, "step": cmp_name, "model_a": ka, "model_b": kb, **st})

    # Cohort 3: DepMap 5-Fold Cross-Library CV (Avana -> KY and KY -> Avana on Common-VBC guides)
    for dir_name, tr_lib, te_lib in [("Avana_to_KY_ALL", av_df, ky_df), ("KY_to_Avana_ALL", ky_df, av_df)]:
        print(f"  Running 5-fold cross-library within-L3 ablation for {dir_name}...", flush=True)
        te_c = te_lib[te_lib["rs3_seq_target_matched"].notna() & te_lib["vbc_score_official"].notna()].copy().reset_index(drop=True)
        preds = {name: oof_cross_lib_predict(tr_lib, te_c, fl, use_mono=False) for name, fl in L3_SUBSETS}
        y = te_c["ko_penetrance_raw"].to_numpy(dtype=float)
        g = te_c["ensembl_gene_id"].astype(str).to_numpy()
        for cmp_name, ka, kb in L3_COMPARISONS:
            st = detailed_paired_stats(y, preds[ka], preds[kb], g, n_boot=2000)
            rows.append({"cohort": "Cohort3_DepMap_CrossLib", "condition": dir_name, "step": cmp_name, "model_a": ka, "model_b": kb, **st})

    df_out = pd.DataFrame(rows)
    df_out["wilcoxon_fdr_q"] = bh_fdr(df_out["wilcoxon_p"].to_numpy(dtype=float))
    df_out["wilcoxon_holm_p"] = holm_bonferroni(df_out["wilcoxon_p"].to_numpy(dtype=float))
    # Also compute cohort-level Holm within each step across the 3 primary cohort conditions
    show_steps = [
        "Step1_ConsPfam_Main_over_L1L2",
        "Step2_ConsPfam_Int_over_Main",
        "Step3_AF_pLDDT_Main_over_ConsPfam",
        "Step4_AF_Int_over_AF_Main",
        "Total_AF_Marginal_over_ConsPfam",
        "Reverse_AF_Full_over_L1L2",
        "Reverse_ConsPfam_Marginal_over_AF",
    ]
    print("\n--- Within-Layer-3 Ablation Summary ---", flush=True)
    sub = df_out[df_out["step"].isin(show_steps)]
    print(
        sub[["condition", "step", "mean_rho_a", "mean_rho_b", "delta_mean_rho", "boot_ci95_lo", "boot_ci95_hi", "win_pct", "wilcoxon_fdr_q"]].to_string(index=False),
        flush=True,
    )
    return df_out


def run_exp2_paralogy_leakage_guard(
    ky_df: pd.DataFrame,
    av_df: pd.DataFrame,
    tl_vbc: pd.DataFrame,
    mz_common: pd.DataFrame,
    ext_block_genes: set[str],
    mz_block_genes: set[str],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    print("\n=== Experiment 2: Ensembl Release 111 Paralogy-Cluster Leakage Guard ===", flush=True)
    adj, uf = load_paralog_graph(min_perc_id=0.0)
    pooled = pd.concat([ky_df, av_df], ignore_index=True)

    # Expand external blocked sets to include ANY Ensembl paralog of ANY held-out gene
    ext_paralog_neighbors = set()
    for g in ext_block_genes:
        ext_paralog_neighbors.update(adj.get(g, set()))
    ext_paralog_block = ext_block_genes | ext_paralog_neighbors

    mz_paralog_neighbors = set()
    for g in mz_block_genes:
        mz_paralog_neighbors.update(adj.get(g, set()))
    mz_paralog_block = mz_block_genes | mz_paralog_neighbors

    tr_dw_std = pooled[~pooled["ensembl_gene_id"].isin(ext_block_genes)].copy()
    tr_dw_par = pooled[~pooled["ensembl_gene_id"].isin(ext_paralog_block)].copy()
    tr_mz_std = pooled[~pooled["ensembl_gene_id"].isin(mz_block_genes)].copy()
    tr_mz_par = pooled[~pooled["ensembl_gene_id"].isin(mz_paralog_block)].copy()

    n_dw_extra_genes = tr_dw_std["ensembl_gene_id"].nunique() - tr_dw_par["ensembl_gene_id"].nunique()
    n_mz_extra_genes = tr_mz_std["ensembl_gene_id"].nunique() - tr_mz_par["ensembl_gene_id"].nunique()
    print(f"  DeWeirdt pool: std={tr_dw_std['ensembl_gene_id'].nunique()} genes -> paralog-blocked={tr_dw_par['ensembl_gene_id'].nunique()} (-{n_dw_extra_genes} paralog genes)", flush=True)
    print(f"  Muñoz pool:    std={tr_mz_std['ensembl_gene_id'].nunique()} genes -> paralog-blocked={tr_mz_par['ensembl_gene_id'].nunique()} (-{n_mz_extra_genes} paralog genes)", flush=True)

    m_dw_std = OOFMixedEffectsXGBoost(CLEAN_26, use_mono=True, use_gene_weights=True, n_em_iters=5, n_estimators=220, oof_folds=5).fit(tr_dw_std)
    m_dw_par = OOFMixedEffectsXGBoost(CLEAN_26, use_mono=True, use_gene_weights=True, n_em_iters=5, n_estimators=220, oof_folds=5).fit(tr_dw_par)
    m_mz_std = OOFMixedEffectsXGBoost(CLEAN_26, use_mono=True, use_gene_weights=True, n_em_iters=5, n_estimators=220, oof_folds=5).fit(tr_mz_std)
    m_mz_par = OOFMixedEffectsXGBoost(CLEAN_26, use_mono=True, use_gene_weights=True, n_em_iters=5, n_estimators=220, oof_folds=5).fit(tr_mz_par)

    rows = []
    # Cohort 1: DeWeirdt
    for screen_name, lfc_col, rs3_seq_col, rs3_st_col in [
        ("DeWeirdt2022_Hsu2013", "Hsu_2013_lfc", "RS3 Sequence Score (Hsu2013 tracr)", "RS3 Sequence (Hsu2013 tracr) + Target Score"),
        ("DeWeirdt2022_Chen2013", "Chen_2013_lfc", "RS3 Sequence Score (Chen2013 tracr)", "RS3 Sequence (Chen2013 tracr) + Target Score"),
        ("DeWeirdt2022_DeWeirdt2020", "DeWeirdt_2020_lfc", "RS3 Sequence Score (Chen2013 tracr)", "RS3 Sequence (Chen2013 tracr) + Target Score"),
    ]:
        ess = get_deweirdt_common_df(tl_vbc, lfc_col, rs3_seq_col, rs3_st_col)
        p_par = predict_model(m_dw_par, ess, CLEAN_26)
        p_std = predict_model(m_dw_std, ess, CLEAN_26)
        p_rs3 = pd.to_numeric(ess[rs3_st_col], errors="coerce").to_numpy(dtype=float)
        y = -pd.to_numeric(ess[lfc_col], errors="coerce").to_numpy(dtype=float)
        g = ess["ensembl_gene_id"].astype(str).to_numpy()
        for cmp_lbl, pa, pb in [("ParalogBlocked_vs_GeneBlocked", p_par, p_std), ("ParalogBlocked_vs_RS3_SeqTarget", p_par, p_rs3)]:
            st = detailed_paired_stats(y, pa, pb, g, n_boot=2000)
            rows.append({"cohort": "Cohort1_DeWeirdt2022_A375", "condition": screen_name, "comparison": cmp_lbl, "extra_paralog_genes_excluded": n_dw_extra_genes, **st})

    # Cohort 2: Muñoz
    p_mz_par = predict_model(m_mz_par, mz_common, CLEAN_26)
    p_mz_std = predict_model(m_mz_std, mz_common, CLEAN_26)
    for cond_name, mask in [
        ("Munoz_All96_CommonVBC", np.ones(len(mz_common), dtype=bool)),
        ("Munoz_26_RS3_Unseen_CommonVBC", ~mz_common["in_rs3_munoz_train_gene"].to_numpy(dtype=bool)),
    ]:
        y = mz_common.loc[mask, "munoz_ko_penetrance_raw"].to_numpy(dtype=float)
        g = mz_common.loc[mask, "ensembl_gene_id"].astype(str).to_numpy()
        st = detailed_paired_stats(y, p_mz_par[mask], p_mz_std[mask], g, n_boot=2000)
        rows.append({"cohort": "Cohort2_Munoz2016_Tiling", "condition": cond_name, "comparison": "ParalogBlocked_vs_GeneBlocked", "extra_paralog_genes_excluded": n_mz_extra_genes, **st})

    # Cohort 3: Internal Cross-Library CV with paralog connected components as GroupKFold groups!
    ky_c = ky_df.copy()
    av_c = av_df.copy()
    ky_c["paralog_cluster"] = [uf.find(str(x)) for x in ky_c["ensembl_gene_id"]]
    av_c["paralog_cluster"] = [uf.find(str(x)) for x in av_c["ensembl_gene_id"]]
    for dir_name, tr_lib, te_lib in [("Avana_to_KY_ALL", av_c, ky_c), ("KY_to_Avana_ALL", ky_c, av_c)]:
        te_sub = te_lib[te_lib["rs3_seq_target_matched"].notna() & te_lib["vbc_score_official"].notna()].copy().reset_index(drop=True)
        p_par = oof_cross_lib_predict(tr_lib, te_sub, CLEAN_26, group_col="paralog_cluster", use_mono=True)
        p_std = oof_cross_lib_predict(tr_lib, te_sub, CLEAN_26, group_col="ensembl_gene_id", use_mono=True)
        p_rs3 = te_sub["rs3_seq_target_matched"].to_numpy(dtype=float)
        y = te_sub["ko_penetrance_raw"].to_numpy(dtype=float)
        g = te_sub["ensembl_gene_id"].astype(str).to_numpy()
        for cmp_lbl, pa, pb in [("ParalogClusterCV_vs_GeneCV", p_par, p_std), ("ParalogClusterCV_vs_RS3_SeqTarget", p_par, p_rs3)]:
            st = detailed_paired_stats(y, pa, pb, g, n_boot=2000)
            rows.append({"cohort": "Cohort3_DepMap_CrossLib", "condition": dir_name, "comparison": cmp_lbl, "extra_paralog_genes_excluded": -1, **st})

    df_out = pd.DataFrame(rows)
    df_out["wilcoxon_fdr_q"] = bh_fdr(df_out["wilcoxon_p"].to_numpy(dtype=float))
    print(df_out[["condition", "comparison", "mean_rho_a", "mean_rho_b", "delta_mean_rho", "boot_ci95_lo", "boot_ci95_hi", "wilcoxon_p", "wilcoxon_fdr_q"]].to_string(index=False), flush=True)
    meta = {
        "deweirdt_paralog_genes_excluded": int(n_dw_extra_genes),
        "munoz_paralog_genes_excluded": int(n_mz_extra_genes),
        "ky_unique_genes": int(ky_c["ensembl_gene_id"].nunique()),
        "ky_unique_paralog_clusters": int(ky_c["paralog_cluster"].nunique()),
        "avana_unique_genes": int(av_c["ensembl_gene_id"].nunique()),
        "avana_unique_paralog_clusters": int(av_c["paralog_cluster"].nunique()),
    }
    return df_out, meta


def run_exp3_seed_variance(
    ky_df: pd.DataFrame,
    av_df: pd.DataFrame,
    tl_vbc: pd.DataFrame,
    mz_common: pd.DataFrame,
    ext_block_genes: set[str],
    mz_block_genes: set[str],
) -> pd.DataFrame:
    print("\n=== Experiment 3: 5-Seed Variance Audit (Seeds: 42, 101, 202, 303, 404) ===", flush=True)
    seeds = [42, 101, 202, 303, 404]
    pooled = pd.concat([ky_df, av_df], ignore_index=True)
    tr_dw = pooled[~pooled["ensembl_gene_id"].isin(ext_block_genes)].copy()
    tr_mz = pooled[~pooled["ensembl_gene_id"].isin(mz_block_genes)].copy()

    rows = []
    orig_rs = p8.XGB_BASE_PARAMS["random_state"]
    try:
        for sd in seeds:
            print(f"  Seed {sd}...", flush=True)
            p8.XGB_BASE_PARAMS["random_state"] = sd
            tr_dw_s = tr_dw.sample(frac=1.0, random_state=sd).reset_index(drop=True)
            tr_mz_s = tr_mz.sample(frac=1.0, random_state=sd).reset_index(drop=True)
            m_dw = OOFMixedEffectsXGBoost(CLEAN_26, use_mono=True, use_gene_weights=True, n_em_iters=5, n_estimators=220, oof_folds=5).fit(tr_dw_s)
            m_mz = OOFMixedEffectsXGBoost(CLEAN_26, use_mono=True, use_gene_weights=True, n_em_iters=5, n_estimators=220, oof_folds=5).fit(tr_mz_s)

            for screen_name, lfc_col, rs3_seq_col, rs3_st_col in [
                ("DeWeirdt2022_Hsu2013", "Hsu_2013_lfc", "RS3 Sequence Score (Hsu2013 tracr)", "RS3 Sequence (Hsu2013 tracr) + Target Score"),
                ("DeWeirdt2022_Chen2013", "Chen_2013_lfc", "RS3 Sequence Score (Chen2013 tracr)", "RS3 Sequence (Chen2013 tracr) + Target Score"),
                ("DeWeirdt2022_DeWeirdt2020", "DeWeirdt_2020_lfc", "RS3 Sequence Score (Chen2013 tracr)", "RS3 Sequence (Chen2013 tracr) + Target Score"),
            ]:
                ess = get_deweirdt_common_df(tl_vbc, lfc_col, rs3_seq_col, rs3_st_col)
                pred = predict_model(m_dw, ess, CLEAN_26)
                y = -pd.to_numeric(ess[lfc_col], errors="coerce").to_numpy(dtype=float)
                g = ess["ensembl_gene_id"].astype(str).to_numpy()
                st = detailed_paired_stats(y, pred, pred, g, n_boot=50)
                rows.append({"condition": screen_name, "seed": sd, "n_genes": st["n_paired_genes"], "mean_rho": st["mean_rho_a"]})

            p_mz = predict_model(m_mz, mz_common, CLEAN_26)
            for cond_name, mask in [
                ("Munoz_All96_CommonVBC", np.ones(len(mz_common), dtype=bool)),
                ("Munoz_26_RS3_Unseen_CommonVBC", ~mz_common["in_rs3_munoz_train_gene"].to_numpy(dtype=bool)),
            ]:
                y = mz_common.loc[mask, "munoz_ko_penetrance_raw"].to_numpy(dtype=float)
                g = mz_common.loc[mask, "ensembl_gene_id"].astype(str).to_numpy()
                st = detailed_paired_stats(y, p_mz[mask], p_mz[mask], g, n_boot=50)
                rows.append({"condition": cond_name, "seed": sd, "n_genes": st["n_paired_genes"], "mean_rho": st["mean_rho_a"]})
    finally:
        p8.XGB_BASE_PARAMS["random_state"] = orig_rs

    df_out = pd.DataFrame(rows)
    agg = df_out.groupby("condition")["mean_rho"].agg(["mean", "std", "min", "max"]).reset_index()
    print(agg.to_string(index=False), flush=True)
    return df_out


def run_exp4_layer4_monotone_sensitivity(
    ky_df: pd.DataFrame,
    av_df: pd.DataFrame,
    tl_vbc: pd.DataFrame,
    mz_common: pd.DataFrame,
    ext_block_genes: set[str],
    mz_block_genes: set[str],
) -> pd.DataFrame:
    print("\n=== Experiment 4: Layer-4 Monotone-Constraint Sensitivity Check (Monotonic vs. Unconstrained) ===", flush=True)
    pooled = pd.concat([ky_df, av_df], ignore_index=True)
    tr_dw = pooled[~pooled["ensembl_gene_id"].isin(ext_block_genes)].copy()
    tr_mz = pooled[~pooled["ensembl_gene_id"].isin(mz_block_genes)].copy()

    m_dw_mono = OOFMixedEffectsXGBoost(CLEAN_26, use_mono=True, use_gene_weights=True, n_em_iters=5, n_estimators=220, oof_folds=5).fit(tr_dw)
    m_dw_free = OOFMixedEffectsXGBoost(CLEAN_26, use_mono=False, use_gene_weights=True, n_em_iters=5, n_estimators=220, oof_folds=5).fit(tr_dw)
    m_mz_mono = OOFMixedEffectsXGBoost(CLEAN_26, use_mono=True, use_gene_weights=True, n_em_iters=5, n_estimators=220, oof_folds=5).fit(tr_mz)
    m_mz_free = OOFMixedEffectsXGBoost(CLEAN_26, use_mono=False, use_gene_weights=True, n_em_iters=5, n_estimators=220, oof_folds=5).fit(tr_mz)

    rows = []
    for screen_name, lfc_col, rs3_seq_col, rs3_st_col in [
        ("DeWeirdt2022_Hsu2013", "Hsu_2013_lfc", "RS3 Sequence Score (Hsu2013 tracr)", "RS3 Sequence (Hsu2013 tracr) + Target Score"),
        ("DeWeirdt2022_Chen2013", "Chen_2013_lfc", "RS3 Sequence Score (Chen2013 tracr)", "RS3 Sequence (Chen2013 tracr) + Target Score"),
        ("DeWeirdt2022_DeWeirdt2020", "DeWeirdt_2020_lfc", "RS3 Sequence Score (Chen2013 tracr)", "RS3 Sequence (Chen2013 tracr) + Target Score"),
    ]:
        ess = get_deweirdt_common_df(tl_vbc, lfc_col, rs3_seq_col, rs3_st_col)
        p_mono = predict_model(m_dw_mono, ess, CLEAN_26)
        p_free = predict_model(m_dw_free, ess, CLEAN_26)
        g_stats = ess.groupby("ensembl_gene_id")["weighted_isoform_disruption_frac"].agg(["min", "max"])
        het = set(g_stats[(g_stats["min"] < 0.85) & (g_stats["max"] >= 0.95)].index)
        all_g = set(ess["ensembl_gene_id"].unique())
        hom = all_g - het
        for strat, g_set in [("Overall", all_g), ("MultiIsoform_Spliced", het), ("Constitutive_Uniform", hom)]:
            m = ess["ensembl_gene_id"].isin(g_set).to_numpy()
            y = -pd.to_numeric(ess.loc[m, lfc_col], errors="coerce").to_numpy(dtype=float)
            g = ess.loc[m, "ensembl_gene_id"].astype(str).to_numpy()
            st = detailed_paired_stats(y, p_mono[m], p_free[m], g, n_boot=2000)
            rows.append({"condition": screen_name, "stratum": strat, "comparison": "MonotonicL4_vs_UnconstrainedL4", **st})

    p_mz_mono = predict_model(m_mz_mono, mz_common, CLEAN_26)
    p_mz_free = predict_model(m_mz_free, mz_common, CLEAN_26)
    mg_stats = mz_common.groupby("ensembl_gene_id")["weighted_isoform_disruption_frac"].agg(["min", "max"])
    m_het = set(mg_stats[(mg_stats["min"] < 0.85) & (mg_stats["max"] >= 0.95)].index)
    m_all = set(mz_common["ensembl_gene_id"].unique())
    m_hom = m_all - m_het
    for strat, g_set in [("Overall", m_all), ("MultiIsoform_Spliced", m_het), ("Constitutive_Uniform", m_hom)]:
        m = mz_common["ensembl_gene_id"].isin(g_set).to_numpy()
        y = mz_common.loc[m, "munoz_ko_penetrance_raw"].to_numpy(dtype=float)
        g = mz_common.loc[m, "ensembl_gene_id"].astype(str).to_numpy()
        st = detailed_paired_stats(y, p_mz_mono[m], p_mz_free[m], g, n_boot=2000)
        rows.append({"condition": "Munoz_All96_CommonVBC", "stratum": strat, "comparison": "MonotonicL4_vs_UnconstrainedL4", **st})

    df_out = pd.DataFrame(rows)
    df_out["wilcoxon_fdr_q"] = bh_fdr(df_out["wilcoxon_p"].to_numpy(dtype=float))
    print(df_out[["condition", "stratum", "n_paired_genes", "mean_rho_a", "mean_rho_b", "delta_mean_rho", "boot_ci95_lo", "boot_ci95_hi", "wilcoxon_p", "wilcoxon_fdr_q"]].to_string(index=False), flush=True)
    return df_out


def main() -> None:
    ky_df = add_lib_standardized_target(pd.read_csv(DATA_DIR / "KY_q1_modeling_table.csv", low_memory=False), "KY")
    av_df = add_lib_standardized_target(pd.read_csv(DATA_DIR / "Avana_q1_modeling_table.csv", low_memory=False), "Avana")
    ky_df = ky_df[ky_df["ko_eligible_train"] == True].copy().reset_index(drop=True)
    av_df = av_df[av_df["ko_eligible_train"] == True].copy().reset_index(drop=True)
    mz_pred = pd.read_csv(RES_DIR / "phase8_munoz_hardened_predictions.csv", low_memory=False)
    tl_feat, _ = prepare_external_datasets()

    for d in (ky_df, av_df, mz_pred, tl_feat):
        for f in CLEAN_26:
            if f in d.columns:
                d[f] = pd.to_numeric(d[f], errors="coerce")

    map_23, map_e20, map_20 = extract_vbc_lookup(set(), set())
    ky_df = attach_vbc(ky_df, map_23, map_e20, map_20)
    av_df = attach_vbc(av_df, map_23, map_e20, map_20)
    tl_vbc = attach_vbc(tl_feat, map_23, map_e20, map_20)
    mz_common = get_munoz_common_df(mz_pred)

    # Exact same external blocked gene sets as Phase 8A
    dw_raw = pd.read_csv(EXT_DIR / "Tiling_Library_lfc_v1.csv", usecols=["Target Gene ID", "Target Gene Symbol"])
    fa_raw = pd.read_csv(EXT_DIR / "Doench2014_human_activity.csv", usecols=["Target Gene Symbol"])
    ext_ens = set(dw_raw["Target Gene ID"].dropna().astype(str).str.split(".").str[0])
    ext_syms = set(dw_raw["Target Gene Symbol"].dropna().astype(str).str.strip()) | set(fa_raw["Target Gene Symbol"].dropna().astype(str).str.strip())
    pool_tmp = pd.concat([ky_df, av_df], ignore_index=True)
    ext_block_genes = set(ext_ens) | set(tl_vbc["ensembl_gene_id"].dropna().astype(str))
    if "Gene_&_entrez_id" in pool_tmp.columns:
        pool_syms = pool_tmp["Gene_&_entrez_id"].astype(str).str.replace(r"\s*\(\d+\)\s*$", "", regex=True).str.strip()
        matched_ens = pool_tmp.loc[pool_syms.isin(ext_syms), "ensembl_gene_id"].dropna().astype(str)
        ext_block_genes.update(matched_ens)
    mz_block_genes = set(mz_pred["ensembl_gene_id"].dropna().astype(str))

    df_l3 = run_exp1_within_layer3_ablation(ky_df, av_df, tl_vbc, mz_common, ext_block_genes, mz_block_genes)
    atomic_csv(df_l3, RES_DIR / "phase10_within_layer3_ablation.csv")

    df_par, par_meta = run_exp2_paralogy_leakage_guard(ky_df, av_df, tl_vbc, mz_common, ext_block_genes, mz_block_genes)
    atomic_csv(df_par, RES_DIR / "phase10_paralogy_leakage_guard.csv")

    df_seed = run_exp3_seed_variance(ky_df, av_df, tl_vbc, mz_common, ext_block_genes, mz_block_genes)
    atomic_csv(df_seed, RES_DIR / "phase10_seed_variance_audit.csv")

    df_mono = run_exp4_layer4_monotone_sensitivity(ky_df, av_df, tl_vbc, mz_common, ext_block_genes, mz_block_genes)
    atomic_csv(df_mono, RES_DIR / "phase10_layer4_monotone_sensitivity.csv")

    summary = {
        "paralogy_guard_meta": par_meta,
        "seed_variance_summary": df_seed.groupby("condition")["mean_rho"].agg(["mean", "std", "min", "max"]).to_dict(orient="index"),
    }
    (AUDIT_DIR / "phase10_hardening_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== Phase 10 Bioinformatics Hardening Suite COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
