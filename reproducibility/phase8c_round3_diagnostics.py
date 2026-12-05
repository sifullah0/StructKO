#!/usr/bin/env python3
"""Phase 8C: Round-3 Peer Review Surgical Diagnostics.

Directly investigates and quantifies all 6 Round-3 Reviewer #2 points:
  1. Variance Decomposition (#1):
     - Explains why KY->Avana observed ko_penetrance_raw between-gene variance (17.5%)
       is below the 27.0% permutation null (comparing legacy Z, unnormalized dep Z,
       Chronos-ratio penetrance r_ig, and Chronos guide efficacy), and computes
       gene-mean Spearman correlation rho(mean_pred_g, mean_true_g) across ALL tiers
       to test whether excess prediction variance is calibrated biology or artifact.
  2. Avana Cell-Line Downsampling Learning Curve (#3):
     - Subsamples Avana passing cell lines from N=1,046 down to N=316 (exact match to KY)
       across 3 random seeds (+ N=600 intermediate), recomputes vulnerability-weighted targets,
       and runs 5-fold unseen-gene CV (Avana_316 -> KY) to directly test sample size vs.
       tracrRNA domain as the cause of KY->Avana selective-gene asymmetry.
  3. Broad-Selective Tier-3 Rows & Parsimony Audit (#5, #6b):
     - Reports exact broad_selective Tier-3 results (KY->Avana & Avana->KY) with Win/Tie/Loss,
       non-tie stats, Wilcoxon p, bootstrap 95% CIs, FDR q, and Holm p.
     - Quantifies 3_OOF_ME_XGBoost_26feat vs. 1_Plain_XGB_Unweighted_26feat across Tier 1
       (DeWeirdt) & Tier 2 (Muñoz) to contrast with the Tier-3 parsimony tie.
  4. Full Phase-8 Statistical Rigor for Isoform Stratification (#2, #6a):
     - Paired Wilcoxon, 2,000x bootstrap CIs, Win/Tie/Loss, FDR/Holm for Multi-Isoform Spliced
       vs. Constitutive Uniform strata on DeWeirdt (3 tracrs) & Muñoz, including a direct
       L1..L4 vs. L1..L3 ablation stratified by multi-isoform vs. uniform genes!
  5. Muñoz Regime D Strictly Restricted to RS3-Unseen Genes (#4):
     - Tests whether RS3's win over Q1 in discordant 2-good/2-suboptimal libraries (Regime D)
       is driven by RS3's 79/97 Muñoz training overlap or persists on genes unseen by BOTH models.

Run with:
    conda run --no-capture-output -n crispr_score python "Q1 Direction/phase8c_round3_diagnostics.py"
"""

from __future__ import annotations

import gc
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBRegressor

ROOT = Path("/media/sifu/New Volume/projects/KY")
Q1_DIR = ROOT / "Q1 Direction"
DATA_DIR = Q1_DIR / "data"
EXT_DIR = Q1_DIR / "external_benchmarks"
MODEL_DIR = Q1_DIR / "models"
RES_DIR = Q1_DIR / "results"

sys.path.insert(0, str(Q1_DIR))
from phase3_train_and_ablate_ko_model import evaluate_within_gene
from phase6_merf_and_l4_refinement import (
    CLEAN_26,
    L1_CLEAN,
    L2_CLEAN,
    L3_CLEAN,
    L4_CLEAN,
    add_lib_standardized_target,
    prepare_external_datasets,
)
from phase7_vbc_rs3_statistical_benchmark import attach_vbc, extract_vbc_lookup
from phase8_hardened_core_and_tiers import (
    OOFMixedEffectsXGBoost,
    atomic_csv,
    bh_fdr,
    detailed_paired_stats,
    fit_xgb_gene_cv,
    holm_bonferroni,
    permutation_between_var_null,
    predict_model,
)
from phase8_redesigned_phase5_rescue import compute_estimators_df, paired_boot_and_wilcoxon, recall_at_fdr


def run_diagnostic_1_variance_decomposition(
    ky_df: pd.DataFrame,
    av_df: pd.DataFrame,
    oof_k2a: pd.DataFrame,
    oof_a2k: pd.DataFrame,
    tl_vbc: pd.DataFrame,
    mz_pred: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Decompose between-gene variance on raw Z vs Chronos-ratio target, plus gene-mean correlations."""
    print("\n=== Diagnostic 1: Between-Gene Variance Decomposition & Gene-Mean Correlation ===", flush=True)
    rows_var = []
    rows_corr = []

    keep_extra = [
        "sgRNA", "legacy_avg_dropout_z", "dep_context_dropout_z_pos", "y_ko_centered",
        "chronos_inferred_efficacy", "gene_dep_lines_total", "gene_chronos_mean",
        "rs3_seq_matched", "plddt_at_cut", "inframe_x_disordered", "pfam_domain_binary", "loeuf", "ppi_core_number",
    ]
    k2a = oof_k2a.merge(av_df[keep_extra].drop_duplicates("sgRNA"), on="sgRNA", how="left")
    a2k = oof_a2k.merge(ky_df[keep_extra].drop_duplicates("sgRNA"), on="sgRNA", how="left")

    for label, sub_df in [("Tier3_KY_to_Avana", k2a), ("Tier3_Avana_to_KY", a2k)]:
        g_arr = sub_df["ensembl_gene_id"].astype(str).to_numpy()
        for col_name in [
            "legacy_avg_dropout_z",
            "dep_context_dropout_z_pos",
            "ko_penetrance_raw",
            "chronos_inferred_efficacy",
            "y_ko_centered",
            "rs3_seq_matched",
            "rs3_seq_target_matched",
            "vbc_score_official",
            "1_Plain_XGB_Unweighted_26feat",
            "3_OOF_ME_XGBoost_26feat",
            "4_OOF_ME_XGBoost_NoL5_21feat",
        ]:
            vals = pd.to_numeric(sub_df[col_name], errors="coerce").to_numpy(dtype=float)
            ok = np.isfinite(vals)
            pm = permutation_between_var_null(vals[ok], g_arr[ok], n_perm=200, seed=101)
            rows_var.append({"cohort": label, "variable": col_name, "n_rows": int(ok.sum()), **pm})

        g_means = sub_df.groupby("ensembl_gene_id").mean(numeric_only=True)
        for m_col in [
            "rs3_seq_matched", "rs3_seq_target_matched", "vbc_score_official",
            "1_Plain_XGB_Unweighted_26feat", "3_OOF_ME_XGBoost_26feat", "4_OOF_ME_XGBoost_NoL5_21feat",
        ]:
            rec = {"cohort": label, "model": m_col, "n_genes": int(len(g_means))}
            for t_col in [
                "ko_penetrance_raw", "dep_context_dropout_z_pos", "chronos_inferred_efficacy",
                "gene_chronos_mean", "plddt_at_cut", "inframe_x_disordered", "rs3_seq_matched", "loeuf", "ppi_core_number",
            ]:
                ok = g_means[m_col].notna() & g_means[t_col].notna()
                r_val, p_val = spearmanr(g_means.loc[ok, m_col], g_means.loc[ok, t_col])
                rec[f"gene_mean_rho_vs_{t_col}"] = float(r_val)
                if t_col in ("ko_penetrance_raw", "dep_context_dropout_z_pos", "chronos_inferred_efficacy"):
                    rec[f"p_vs_{t_col}"] = float(p_val)
            rows_corr.append(rec)

    me_ext = XGBRegressor()
    me_ext.load_model(MODEL_DIR / "phase8_oof_me_xgboost_26feat.json")
    for sc_name, lfc_col, rs3_seq_col, rs3_st_col in [
        ("Tier1_DeWeirdt_Hsu2013", "Hsu_2013_lfc", "RS3 Sequence Score (Hsu2013 tracr)", "RS3 Sequence (Hsu2013 tracr) + Target Score"),
        ("Tier1_DeWeirdt_Chen2013", "Chen_2013_lfc", "RS3 Sequence Score (Chen2013 tracr)", "RS3 Sequence (Chen2013 tracr) + Target Score"),
    ]:
        tl_c = tl_vbc[(tl_vbc["Category"] == "Essential") & (~tl_vbc["in_rs3_train_spacer"]) & tl_vbc[rs3_st_col].notna() & tl_vbc["vbc_score_official"].notna() & tl_vbc[lfc_col].notna()].copy()
        tl_c["rs3_seq_matched"] = pd.to_numeric(tl_c[rs3_seq_col], errors="coerce")
        tl_c["obs_ko"] = -pd.to_numeric(tl_c[lfc_col], errors="coerce")
        tl_c["3_OOF_ME_XGBoost_26feat"] = me_ext.predict(tl_c[CLEAN_26])
        tl_c["rs3_seq_target_matched"] = pd.to_numeric(tl_c[rs3_st_col], errors="coerce")
        gm = tl_c.groupby("ensembl_gene_id").mean(numeric_only=True)
        for m_col in ["rs3_seq_matched", "rs3_seq_target_matched", "vbc_score_official", "3_OOF_ME_XGBoost_26feat"]:
            ok = gm[m_col].notna() & gm["obs_ko"].notna()
            r_val, p_val = spearmanr(gm.loc[ok, m_col], gm.loc[ok, "obs_ko"])
            r_plddt, _ = spearmanr(gm.loc[ok, m_col], gm.loc[ok, "plddt_at_cut"])
            r_dis, _ = spearmanr(gm.loc[ok, m_col], gm.loc[ok, "inframe_x_disordered"])
            r_loeuf, _ = spearmanr(gm.loc[ok, m_col], gm.loc[ok, "loeuf"])
            rows_corr.append({
                "cohort": sc_name, "model": m_col, "n_genes": int(ok.sum()),
                "gene_mean_rho_vs_ko_penetrance_raw": float(r_val),
                "p_vs_ko_penetrance_raw": float(p_val),
                "gene_mean_rho_vs_plddt_at_cut": float(r_plddt),
                "gene_mean_rho_vs_inframe_x_disordered": float(r_dis),
                "gene_mean_rho_vs_loeuf": float(r_loeuf),
            })

    mz_c = mz_pred[(mz_pred["munoz_ko_eligible"] == True) & mz_pred["vbc_score_official"].notna() & mz_pred["3_OOF_ME_XGBoost_26feat"].notna()].copy()
    gm_m = mz_c.groupby("ensembl_gene_id").mean(numeric_only=True)
    for m_col in ["rs3_seq_matched", "rs3_seq_target_matched", "vbc_score_official", "1_Plain_XGB_Unweighted_26feat", "3_OOF_ME_XGBoost_26feat", "4_OOF_ME_XGBoost_NoL5_21feat"]:
        ok = gm_m[m_col].notna() & gm_m["munoz_ko_penetrance_raw"].notna()
        r_val, p_val = spearmanr(gm_m.loc[ok, m_col], gm_m.loc[ok, "munoz_ko_penetrance_raw"])
        r_plddt, _ = spearmanr(gm_m.loc[ok, m_col], gm_m.loc[ok, "plddt_at_cut"])
        r_dis, _ = spearmanr(gm_m.loc[ok, m_col], gm_m.loc[ok, "inframe_x_disordered"])
        r_loeuf, _ = spearmanr(gm_m.loc[ok, m_col], gm_m.loc[ok, "loeuf"])
        rows_corr.append({
            "cohort": "Tier2_Munoz_All96", "model": m_col, "n_genes": int(ok.sum()),
            "gene_mean_rho_vs_ko_penetrance_raw": float(r_val),
            "p_vs_ko_penetrance_raw": float(p_val),
            "gene_mean_rho_vs_plddt_at_cut": float(r_plddt),
            "gene_mean_rho_vs_inframe_x_disordered": float(r_dis),
            "gene_mean_rho_vs_loeuf": float(r_loeuf),
        })

    df_var = pd.DataFrame(rows_var)
    df_corr = pd.DataFrame(rows_corr)
    print(df_var[["cohort", "variable", "obs_pct", "perm_mean_pct", "excess_pct"]].to_string(index=False), flush=True)
    print("\nGene-mean Spearman correlations (pred gene mean vs observed gene mean):", flush=True)
    print(df_corr[["cohort", "model", "gene_mean_rho_vs_ko_penetrance_raw", "gene_mean_rho_vs_dep_context_dropout_z_pos", "gene_mean_rho_vs_chronos_inferred_efficacy", "gene_mean_rho_vs_inframe_x_disordered"]].to_string(index=False), flush=True)
    return df_var, df_corr


def run_diagnostic_2_avana_downsampling(ky_df: pd.DataFrame, av_df: pd.DataFrame) -> pd.DataFrame:
    """Subsample Avana cell lines N=1,046 -> N=316 (matching KY, 3 seeds) and test Avana_316 -> KY."""
    print("\n=== Diagnostic 2: Avana Cell-Line Downsampling Learning Curve (N=1,046 -> 316, 3 seeds) ===", flush=True)
    ssm_path = Path("/home/sifu/Downloads/ScreenSequenceMap.csv")
    if not ssm_path.is_file():
        ssm_path = ROOT / "ScreenSequenceMap.csv"
    ssm = pd.read_csv(ssm_path, low_memory=False)

    av_lfc_path = Path("/home/sifu/Downloads/AvanaLogfoldChange.csv")
    if not av_lfc_path.is_file():
        av_lfc_path = ROOT / "AvanaLogfoldChange.csv"
    av_mut_path = Path("/home/sifu/Downloads/OmicsGuideMutationsBinaryAvana.csv")
    if not av_mut_path.is_file():
        av_mut_path = ROOT / "OmicsGuideMutationsBinaryAvana.csv"

    ge = pd.read_csv(ROOT / "CRISPRGeneEffect.csv", index_col=0, low_memory=False)
    ge.index = ge.index.astype(str)

    guides = av_df[["sgRNA", "Gene_&_entrez_id", "ensembl_gene_id"]].copy()
    guide_list = guides["sgRNA"].astype(str).tolist()
    sub_ssm = ssm[
        (ssm["Library"].astype(str).str.lower() == "avana")
        & (ssm["PassesQC"].astype(str).str.lower().isin({"true", "1", "yes"}))
    ].copy()
    seq_to_model = sub_ssm.set_index("SequenceID")["ModelID"].astype(str).to_dict()
    hdr = pd.read_csv(av_lfc_path, nrows=0, index_col=0).columns.tolist()
    keep_seqs = [c for c in hdr if c in seq_to_model]
    usecols = [0] + [hdr.index(c) + 1 for c in keep_seqs]
    lfc = pd.read_csv(av_lfc_path, index_col=0, usecols=usecols, low_memory=False)
    lfc.index = lfc.index.astype(str)
    lfc = lfc.reindex(guide_list)
    model_for_col = [seq_to_model[c] for c in lfc.columns]
    z_df = lfc.T.groupby(model_for_col).mean().T
    del lfc
    gc.collect()
    means = z_df.mean(axis=0, skipna=True)
    sds = z_df.std(axis=0, skipna=True, ddof=1).replace(0, np.nan)
    z_df = z_df.sub(means, axis=1).div(sds, axis=1)
    model_ids = z_df.columns.astype(str).tolist()
    ge_models = [m for m in model_ids if m in ge.index]
    z_mat = z_df[ge_models].to_numpy(dtype=np.float32)
    del z_df
    gc.collect()

    if av_mut_path.is_file():
        snp_hdr = pd.read_csv(av_mut_path, nrows=0).columns.tolist()
        keep_snp_m = [c for c in snp_hdr if c in set(ge_models)]
        snp_df = pd.read_csv(av_mut_path, usecols=["sgRNA", *keep_snp_m], low_memory=False)
        snp_df["sgRNA"] = snp_df["sgRNA"].astype(str)
        snp_df = snp_df.drop_duplicates("sgRNA").set_index("sgRNA").reindex(guide_list)
        m_idx = np.array([ge_models.index(c) for c in keep_snp_m], dtype=np.int64)
        snp_bool = snp_df.to_numpy(dtype=np.float32) >= 1.0
        sub_view = z_mat[:, m_idx]
        sub_view[snp_bool] = np.nan
        z_mat[:, m_idx] = sub_view
        del snp_df, snp_bool
        gc.collect()

    cn_path = ROOT / "OmicsCNGeneWGS.csv"
    if cn_path.is_file():
        cn_raw = pd.read_csv(cn_path, index_col=0, low_memory=False)
        if "IsDefaultEntryForModel" in cn_raw.columns:
            cn_raw = cn_raw[cn_raw["IsDefaultEntryForModel"].astype(str).str.lower().isin({"true", "1", "yes"})]
        if "ModelID" in cn_raw.columns:
            cn_raw = cn_raw.drop_duplicates("ModelID").set_index("ModelID")
        cn_col_lookup = {str(c): str(c) for c in cn_raw.columns}
        cn_sym_lookup = {}
        for c in cn_raw.columns:
            m_re = re.match(r"^(.+?)\s+\(\d+\)$", str(c))
            if m_re:
                cn_sym_lookup.setdefault(m_re.group(1), str(c))
        common_m = [m for m in ge_models if m in cn_raw.index]
        m_pos = np.array([ge_models.index(m) for m in common_m], dtype=np.int64)
        uniq_g = guides["Gene_&_entrez_id"].astype(str).unique()
        matched_g, cn_cols = [], []
        for g in uniq_g:
            sym = re.sub(r"\s*\(\d+\)\s*$", "", str(g)).strip()
            sc = cn_col_lookup.get(g) or cn_sym_lookup.get(sym)
            if sc is not None:
                matched_g.append(g)
                cn_cols.append(sc)
        cn_mat = cn_raw.loc[common_m, cn_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32).T
        del cn_raw
        gc.collect()
        g_to_cn = {g: i for i, g in enumerate(matched_g)}
        g_cn_idx = np.array([g_to_cn.get(g, -1) for g in guides["Gene_&_entrez_id"].astype(str).tolist()], dtype=np.int32)
        has_cn = g_cn_idx >= 0
        cn_g_sub = cn_mat[g_cn_idx[has_cn]]
        amp_mask = np.isfinite(cn_g_sub) & (cn_g_sub > 2.0)
        z_view = z_mat[np.ix_(np.flatnonzero(has_cn), m_pos)]
        z_view[amp_mask] = np.nan
        z_mat[np.ix_(np.flatnonzero(has_cn), m_pos)] = z_view
        del cn_mat, cn_g_sub, amp_mask
        gc.collect()

    ge_sub = ge.loc[ge_models]
    g_to_rows = guides.groupby("Gene_&_entrez_id", sort=False).indices
    ge_col_set = set(ge_sub.columns)
    g_v_vecs = {g: pd.to_numeric(ge_sub[g], errors="coerce").to_numpy(dtype=np.float64) for g in g_to_rows if g in ge_col_set}

    ky_e = ky_df[(ky_df["ko_eligible_train"] == True) & ky_df["rs3_seq_target_matched"].notna() & ky_df["vbc_score_official"].notna()].copy()
    av_e_full = av_df[(av_df["ko_eligible_train"] == True) & av_df["rs3_seq_target_matched"].notna() & av_df["vbc_score_official"].notna()].copy()

    all_genes = np.array(sorted(set(ky_e["ensembl_gene_id"].astype(str)) | set(av_e_full["ensembl_gene_id"].astype(str))))
    fold_bins = np.array_split(np.random.default_rng(42).permutation(all_genes), 5)

    lc_rows = []
    for n_sub, seeds in [(316, [42, 43, 44]), (600, [42])]:
        for sd in seeds:
            sub_cols = np.sort(np.random.default_rng(sd).choice(len(ge_models), size=n_sub, replace=False))
            n_g = len(guides)
            r_ig = np.full(n_g, np.nan, dtype=np.float64)
            g_dep_tot = np.zeros(n_g, dtype=np.int32)
            for g_name, rows in g_to_rows.items():
                v_full = g_v_vecs.get(g_name)
                if v_full is None:
                    continue
                v_vec = v_full[sub_cols]
                dep_mask = np.isfinite(v_vec) & (v_vec < -0.75)
                n_dep = int(dep_mask.sum())
                g_dep_tot[rows] = n_dep
                if n_dep < 5:
                    continue
                d_cols = sub_cols[dep_mask]
                w = -v_vec[dep_mask]
                z_sub = -z_mat[np.ix_(rows, d_cols)].astype(np.float64)
                valid = np.isfinite(z_sub)
                n_val = valid.sum(axis=1)
                num = np.where(valid, z_sub * w[None, :], 0.0).sum(axis=1)
                den = np.where(valid, (w[None, :] ** 2), 0.0).sum(axis=1)
                ok = (n_val >= 5) & (den > 0)
                if np.any(ok):
                    rv = np.full(len(rows), np.nan)
                    rv[ok] = num[ok] / den[ok]
                    r_ig[rows] = rv

            av_sub = av_df.copy()
            av_sub["ko_penetrance_raw"] = r_ig
            av_sub["gene_dep_lines_total"] = g_dep_tot
            elig_m = av_sub["ko_penetrance_raw"].notna() & av_sub["ensembl_gene_id"].notna() & (av_sub["ensembl_gene_id"] != "nan")
            gc_cnt = av_sub.loc[elig_m].groupby("ensembl_gene_id")["ko_penetrance_raw"].transform("count")
            elig_idx = elig_m[elig_m].index[gc_cnt >= 3]
            av_sub["ko_eligible_train"] = False
            av_sub.loc[elig_idx, "ko_eligible_train"] = True
            av_tr = av_sub[av_sub["ko_eligible_train"]].copy()
            gm = av_tr.groupby("ensembl_gene_id")["ko_penetrance_raw"].transform("mean")
            gsd = av_tr.groupby("ensembl_gene_id")["ko_penetrance_raw"].transform("std").fillna(0.0)
            av_tr["y_ko_centered"] = av_tr["ko_penetrance_raw"] - gm
            av_tr["y_ko_scaled"] = (av_tr["ko_penetrance_raw"] - gm) / (gsd + 0.15)
            av_tr["library"] = "Avana"
            av_tr["gene_lib_id"] = "Avana_" + av_tr["ensembl_gene_id"].astype(str)
            av_tr = add_lib_standardized_target(av_tr, "Avana")

            n_elig_genes = int(av_tr["ensembl_gene_id"].nunique())
            n_sel_genes = int(av_tr.loc[av_tr["gene_dep_lines_total"] < int(0.25 * n_sub), "ensembl_gene_id"].nunique())

            oof_me = np.full(len(ky_e), np.nan, dtype=float)
            oof_pl = np.full(len(ky_e), np.nan, dtype=float)
            for fb in fold_bins:
                te_set = set(fb)
                tr_fold = av_tr[~av_tr["ensembl_gene_id"].astype(str).isin(te_set)].copy()
                te_mask = ky_e["ensembl_gene_id"].astype(str).isin(te_set).to_numpy()
                if not np.any(te_mask):
                    continue
                m_pl, _ = fit_xgb_gene_cv(tr_fold, CLEAN_26, "y_ko_scaled", use_mono=True, use_gene_weights=False)
                m_me = OOFMixedEffectsXGBoost(
                    CLEAN_26, use_mono=True, use_gene_weights=True, n_em_iters=5, n_estimators=230, oof_folds=5,
                ).fit(tr_fold, "r_std", "gene_lib_id")
                oof_pl[te_mask] = predict_model(m_pl, ky_e.loc[te_mask], CLEAN_26)
                oof_me[te_mask] = predict_model(m_me, ky_e.loc[te_mask], CLEAN_26)

            for reg in ["ALL_DEPENDENT", "pan_essential", "broad_selective", "cancer_specific_selective"]:
                rm = np.ones(len(ky_e), dtype=bool) if reg == "ALL_DEPENDENT" else (ky_e["dependency_regime"].to_numpy() == reg)
                y_r = ky_e.loc[rm, "ko_penetrance_raw"].to_numpy(dtype=float)
                g_r = ky_e.loc[rm, "ensembl_gene_id"].astype(str).to_numpy()
                st_me = evaluate_within_gene(y_r, oof_me[rm], g_r)
                st_pl = evaluate_within_gene(y_r, oof_pl[rm], g_r)
                lc_rows.append({
                    "train_cohort": f"Avana_Sub_{n_sub}lines", "seed": sd, "n_train_lines": n_sub,
                    "n_train_elig_genes": n_elig_genes, "n_train_sel_genes": n_sel_genes,
                    "test_regime": reg,
                    "oof_me_xgb_rho": st_me["within_gene_spearman_mean"],
                    "plain_xgb_rho": st_pl["within_gene_spearman_mean"],
                })
            print(
                f"  Avana N={n_sub} (seed={sd}): elig_genes={n_elig_genes} (sel={n_sel_genes}) | "
                f"ALL={lc_rows[-4]['oof_me_xgb_rho']:.4f}, Pan={lc_rows[-3]['oof_me_xgb_rho']:.4f}, "
                f"Broad={lc_rows[-2]['oof_me_xgb_rho']:.4f}, Sel={lc_rows[-1]['oof_me_xgb_rho']:.4f}",
                flush=True,
            )

    del z_mat
    gc.collect()
    return pd.DataFrame(lc_rows)


def run_diagnostic_3_broad_selective_and_parsimony(
    ky_df: pd.DataFrame,
    av_df: pd.DataFrame,
    oof_k2a: pd.DataFrame,
    oof_a2k: pd.DataFrame,
    tl_vbc: pd.DataFrame,
    mz_pred: pd.DataFrame,
) -> pd.DataFrame:
    """Broad-selective Tier-3 stats + OOF_ME vs Plain_XGB_Unweighted paired tests on Tiers 1 & 2."""
    print("\n=== Diagnostic 3: Broad-Selective Tier 3 & OOF-ME vs. Plain-XGB Parsimony Tests ===", flush=True)
    rows = []

    for direction, df_oof in [("KY_to_Avana", oof_k2a), ("Avana_to_KY", oof_a2k)]:
        sub = df_oof[
            (df_oof["dependency_regime"] == "broad_selective")
            & df_oof["rs3_seq_target_matched"].notna()
            & df_oof["vbc_score_official"].notna()
            & df_oof["3_OOF_ME_XGBoost_26feat"].notna()
        ].copy()
        y = sub["ko_penetrance_raw"].to_numpy(dtype=float)
        g = sub["ensembl_gene_id"].astype(str).to_numpy()
        p_me = sub["3_OOF_ME_XGBoost_26feat"].to_numpy(dtype=float)
        for comp_name, comp_col in [
            ("Official_RS3_SeqTarget", "rs3_seq_target_matched"),
            ("Official_VBC_Score", "vbc_score_official"),
            ("1_Plain_XGB_Unweighted_26feat", "1_Plain_XGB_Unweighted_26feat"),
        ]:
            st = detailed_paired_stats(y, p_me, sub[comp_col].to_numpy(dtype=float), g, n_boot=2000)
            rows.append({
                "suite": "Tier3_broad_selective",
                "screen": f"{direction}_broad_selective",
                "comparison": f"3_OOF_ME_XGBoost_26feat_vs_{comp_name}",
                **st,
            })

    # Tier 1 DeWeirdt parsimony: 3_OOF_ME_XGBoost_26feat vs 1_Plain_XGB_Unweighted_26feat
    ky_e = add_lib_standardized_target(ky_df[ky_df["ko_eligible_train"] == True].copy(), "KY")
    av_e = add_lib_standardized_target(av_df[av_df["ko_eligible_train"] == True].copy(), "Avana")
    ky_e["library"] = "KY"
    av_e["library"] = "Avana"
    pool = pd.concat([ky_e, av_e], ignore_index=True)
    pool["gene_lib_id"] = pool["library"] + "_" + pool["ensembl_gene_id"].astype(str)
    pool_syms = pool["Gene_&_entrez_id"].astype(str).str.replace(r"\s*\(\d+\)\s*$", "", regex=True).str.strip()

    dw_raw = pd.read_csv(EXT_DIR / "Tiling_Library_lfc_v1.csv", usecols=["Target Gene ID", "Target Gene Symbol"])
    fa_raw = pd.read_csv(EXT_DIR / "Doench2014_human_activity.csv", usecols=["Target Gene Symbol"])
    ext_ens = set(dw_raw["Target Gene ID"].dropna().astype(str).str.split(".").str[0])
    ext_syms = set(dw_raw["Target Gene Symbol"].dropna().astype(str).str.strip()) | set(fa_raw["Target Gene Symbol"].dropna().astype(str).str.strip())
    tr_ext = pool[~(pool["ensembl_gene_id"].astype(str).isin(ext_ens) | pool_syms.isin(ext_syms))].copy()

    plain_ext, _ = fit_xgb_gene_cv(tr_ext, CLEAN_26, "y_ko_scaled", use_mono=True, use_gene_weights=False)
    me_ext = XGBRegressor()
    me_ext.load_model(MODEL_DIR / "phase8_oof_me_xgboost_26feat.json")

    for sc_name, lfc_col, rs3_seq_col, rs3_st_col in [
        ("DeWeirdt2022_Hsu2013", "Hsu_2013_lfc", "RS3 Sequence Score (Hsu2013 tracr)", "RS3 Sequence (Hsu2013 tracr) + Target Score"),
        ("DeWeirdt2022_Chen2013", "Chen_2013_lfc", "RS3 Sequence Score (Chen2013 tracr)", "RS3 Sequence (Chen2013 tracr) + Target Score"),
        ("DeWeirdt2022_DeWeirdt2020", "DeWeirdt_2020_lfc", "RS3 Sequence Score (Chen2013 tracr)", "RS3 Sequence (Chen2013 tracr) + Target Score"),
    ]:
        tl_c = tl_vbc[(tl_vbc["Category"] == "Essential") & (~tl_vbc["in_rs3_train_spacer"]) & tl_vbc[rs3_st_col].notna() & tl_vbc["vbc_score_official"].notna() & tl_vbc[lfc_col].notna()].copy()
        tl_c["rs3_seq_matched"] = pd.to_numeric(tl_c[rs3_seq_col], errors="coerce")
        y = -pd.to_numeric(tl_c[lfc_col], errors="coerce").to_numpy(dtype=float)
        g = tl_c["ensembl_gene_id"].astype(str).to_numpy()
        p_me = me_ext.predict(tl_c[CLEAN_26]).astype(np.float64)
        p_pl = predict_model(plain_ext, tl_c, CLEAN_26)
        st = detailed_paired_stats(y, p_me, p_pl, g, n_boot=2000)
        rows.append({"suite": "Tier1_Parsimony_ME_vs_Plain", "screen": sc_name, "comparison": "3_OOF_ME_XGBoost_26feat_vs_1_Plain_XGB_Unweighted_26feat", **st})

    for sc_name, mask in [
        ("Munoz_All96_CommonVBC", (mz_pred["munoz_ko_eligible"] == True) & mz_pred["rs3_seq_target_matched"].notna() & mz_pred["vbc_score_official"].notna() & mz_pred["3_OOF_ME_XGBoost_26feat"].notna()),
        ("Munoz_26_RS3_Unseen_CommonVBC", (mz_pred["munoz_ko_eligible"] == True) & (~mz_pred["in_rs3_munoz_train_gene"]) & mz_pred["rs3_seq_target_matched"].notna() & mz_pred["vbc_score_official"].notna() & mz_pred["3_OOF_ME_XGBoost_26feat"].notna()),
    ]:
        sub = mz_pred[mask]
        y = sub["munoz_ko_penetrance_raw"].to_numpy(dtype=float)
        g = sub["ensembl_gene_id"].astype(str).to_numpy()
        st = detailed_paired_stats(y, sub["3_OOF_ME_XGBoost_26feat"].to_numpy(dtype=float), sub["1_Plain_XGB_Unweighted_26feat"].to_numpy(dtype=float), g, n_boot=2000)
        rows.append({"suite": "Tier2_Parsimony_ME_vs_Plain", "screen": sc_name, "comparison": "3_OOF_ME_XGBoost_26feat_vs_1_Plain_XGB_Unweighted_26feat", **st})

    df_out = pd.DataFrame(rows)
    df_out["wilcoxon_fdr_q"] = bh_fdr(df_out["wilcoxon_p"].to_numpy(dtype=float))
    df_out["wilcoxon_holm_p"] = holm_bonferroni(df_out["wilcoxon_p"].to_numpy(dtype=float))
    print(df_out[["suite", "screen", "comparison", "n_paired_genes", "mean_rho_a", "mean_rho_b", "delta_mean_rho", "win_pct", "tie_pct", "loss_pct", "nontie_win_pct", "wilcoxon_p", "wilcoxon_fdr_q", "wilcoxon_holm_p"]].to_string(index=False), flush=True)
    return df_out


def run_diagnostic_4_isoform_rigor(
    ky_df: pd.DataFrame,
    av_df: pd.DataFrame,
    tl_vbc: pd.DataFrame,
    mz_pred: pd.DataFrame,
) -> pd.DataFrame:
    """Full Phase-8 statistical rigor on Multi-Isoform Spliced vs. Constitutive Uniform strata + L1..L4 vs L1..L3."""
    print("\n=== Diagnostic 4: Multi-Isoform Stratification with CIs, Win/Tie/Loss, FDR/Holm & Stratified L4 Ablation ===", flush=True)
    ky_e = add_lib_standardized_target(ky_df[ky_df["ko_eligible_train"] == True].copy(), "KY")
    av_e = add_lib_standardized_target(av_df[av_df["ko_eligible_train"] == True].copy(), "Avana")
    ky_e["library"] = "KY"
    av_e["library"] = "Avana"
    pool = pd.concat([ky_e, av_e], ignore_index=True)
    pool["gene_lib_id"] = pool["library"] + "_" + pool["ensembl_gene_id"].astype(str)
    pool_syms = pool["Gene_&_entrez_id"].astype(str).str.replace(r"\s*\(\d+\)\s*$", "", regex=True).str.strip()

    dw_raw = pd.read_csv(EXT_DIR / "Tiling_Library_lfc_v1.csv", usecols=["Target Gene ID", "Target Gene Symbol"])
    fa_raw = pd.read_csv(EXT_DIR / "Doench2014_human_activity.csv", usecols=["Target Gene Symbol"])
    ext_ens = set(dw_raw["Target Gene ID"].dropna().astype(str).str.split(".").str[0])
    ext_syms = set(dw_raw["Target Gene Symbol"].dropna().astype(str).str.strip()) | set(fa_raw["Target Gene Symbol"].dropna().astype(str).str.strip())
    tr_ext = pool[~(pool["ensembl_gene_id"].astype(str).isin(ext_ens) | pool_syms.isin(ext_syms))].copy()

    f_l13 = L1_CLEAN + L2_CLEAN + L3_CLEAN
    f_l14 = f_l13 + L4_CLEAN
    me_l13_ext = OOFMixedEffectsXGBoost(f_l13, use_mono=True, use_gene_weights=True, n_em_iters=5, n_estimators=230, oof_folds=5).fit(tr_ext, "r_std", "gene_lib_id")
    me_l14_ext = OOFMixedEffectsXGBoost(f_l14, use_mono=True, use_gene_weights=True, n_em_iters=5, n_estimators=230, oof_folds=5).fit(tr_ext, "r_std", "gene_lib_id")
    me_ext = XGBRegressor()
    me_ext.load_model(MODEL_DIR / "phase8_oof_me_xgboost_26feat.json")

    rows = []
    for sc_name, lfc_col, rs3_seq_col, rs3_st_col in [
        ("DeWeirdt2022_Hsu2013", "Hsu_2013_lfc", "RS3 Sequence Score (Hsu2013 tracr)", "RS3 Sequence (Hsu2013 tracr) + Target Score"),
        ("DeWeirdt2022_Chen2013", "Chen_2013_lfc", "RS3 Sequence Score (Chen2013 tracr)", "RS3 Sequence (Chen2013 tracr) + Target Score"),
        ("DeWeirdt2022_DeWeirdt2020", "DeWeirdt_2020_lfc", "RS3 Sequence Score (Chen2013 tracr)", "RS3 Sequence (Chen2013 tracr) + Target Score"),
    ]:
        ess = tl_vbc[(tl_vbc["Category"] == "Essential") & (~tl_vbc["in_rs3_train_spacer"]) & tl_vbc[rs3_st_col].notna() & tl_vbc["vbc_score_official"].notna() & tl_vbc[lfc_col].notna()].copy()
        ess["rs3_seq_matched"] = pd.to_numeric(ess[rs3_seq_col], errors="coerce")
        ess["obs_ko"] = -pd.to_numeric(ess[lfc_col], errors="coerce")
        ess["pred_me26"] = me_ext.predict(ess[CLEAN_26]).astype(np.float64)
        ess["pred_l13"] = predict_model(me_l13_ext, ess, f_l13)
        ess["pred_l14"] = predict_model(me_l14_ext, ess, f_l14)

        g_stats = ess.groupby("ensembl_gene_id")["weighted_isoform_disruption_frac"].agg(["min", "max"])
        het_genes = set(g_stats[(g_stats["min"] < 0.85) & (g_stats["max"] >= 0.95)].index)
        hom_genes = set(ess["ensembl_gene_id"].unique()) - het_genes

        for stratum, g_set in [("MultiIsoform_Spliced", het_genes), ("Constitutive_Uniform", hom_genes)]:
            sub = ess[ess["ensembl_gene_id"].isin(g_set)]
            y = sub["obs_ko"].to_numpy(dtype=float)
            g = sub["ensembl_gene_id"].astype(str).to_numpy()
            for cmp_lbl, pa, pb in [
                ("OOF_ME26_vs_RS3_SeqTarget", sub["pred_me26"].to_numpy(dtype=float), pd.to_numeric(sub[rs3_st_col], errors="coerce").to_numpy(dtype=float)),
                ("OOF_ME26_vs_VBC_Score", sub["pred_me26"].to_numpy(dtype=float), sub["vbc_score_official"].to_numpy(dtype=float)),
                ("Abl_L1_L4_vs_L1_L3", sub["pred_l14"].to_numpy(dtype=float), sub["pred_l13"].to_numpy(dtype=float)),
            ]:
                st = detailed_paired_stats(y, pa, pb, g, n_boot=2000)
                rows.append({"screen": sc_name, "stratum": stratum, "comparison": cmp_lbl, **st})

    mz_ens = set(mz_pred["ensembl_gene_id"].dropna().astype(str))
    mz_syms = set(mz_pred["Gene_&_entrez_id"].dropna().astype(str).str.replace(r"\s*\(\d+\)\s*$", "", regex=True).str.strip())
    tr_mz = pool[~(pool["ensembl_gene_id"].astype(str).isin(mz_ens) | pool_syms.isin(mz_syms))].copy()
    me_l13_mz = OOFMixedEffectsXGBoost(f_l13, use_mono=True, use_gene_weights=True, n_em_iters=5, n_estimators=230, oof_folds=5).fit(tr_mz, "r_std", "gene_lib_id")
    me_l14_mz = OOFMixedEffectsXGBoost(f_l14, use_mono=True, use_gene_weights=True, n_em_iters=5, n_estimators=230, oof_folds=5).fit(tr_mz, "r_std", "gene_lib_id")

    mz_ess = mz_pred[
        (mz_pred["munoz_ko_eligible"] == True)
        & mz_pred["rs3_seq_target_matched"].notna()
        & mz_pred["vbc_score_official"].notna()
        & mz_pred["3_OOF_ME_XGBoost_26feat"].notna()
    ].copy()
    mz_ess["pred_l13"] = predict_model(me_l13_mz, mz_ess, f_l13)
    mz_ess["pred_l14"] = predict_model(me_l14_mz, mz_ess, f_l14)
    mg_stats = mz_ess.groupby("ensembl_gene_id")["weighted_isoform_disruption_frac"].agg(["min", "max"])
    m_het = set(mg_stats[(mg_stats["min"] < 0.85) & (mg_stats["max"] >= 0.95)].index)
    m_hom = set(mz_ess["ensembl_gene_id"].unique()) - m_het

    for stratum, g_set in [("MultiIsoform_Spliced", m_het), ("Constitutive_Uniform", m_hom)]:
        sub = mz_ess[mz_ess["ensembl_gene_id"].isin(g_set)]
        y = sub["munoz_ko_penetrance_raw"].to_numpy(dtype=float)
        g = sub["ensembl_gene_id"].astype(str).to_numpy()
        for cmp_lbl, pa, pb in [
            ("OOF_ME26_vs_RS3_SeqTarget", sub["3_OOF_ME_XGBoost_26feat"].to_numpy(dtype=float), sub["rs3_seq_target_matched"].to_numpy(dtype=float)),
            ("OOF_ME26_vs_VBC_Score", sub["3_OOF_ME_XGBoost_26feat"].to_numpy(dtype=float), sub["vbc_score_official"].to_numpy(dtype=float)),
            ("Abl_L1_L4_vs_L1_L3", sub["pred_l14"].to_numpy(dtype=float), sub["pred_l13"].to_numpy(dtype=float)),
        ]:
            st = detailed_paired_stats(y, pa, pb, g, n_boot=2000)
            rows.append({"screen": "Munoz_All96_CommonVBC", "stratum": stratum, "comparison": cmp_lbl, **st})

    df_out = pd.DataFrame(rows)
    df_out["wilcoxon_fdr_q"] = bh_fdr(df_out["wilcoxon_p"].to_numpy(dtype=float))
    df_out["wilcoxon_holm_p"] = holm_bonferroni(df_out["wilcoxon_p"].to_numpy(dtype=float))
    print(df_out[["screen", "stratum", "comparison", "n_paired_genes", "mean_rho_a", "mean_rho_b", "delta_mean_rho", "boot_ci95_lo", "boot_ci95_hi", "win_pct", "wilcoxon_p", "wilcoxon_fdr_q", "wilcoxon_holm_p"]].to_string(index=False), flush=True)
    return df_out


def run_diagnostic_5_munoz_regimeD_rs3_unseen(mz_pred: pd.DataFrame) -> pd.DataFrame:
    """Test Muñoz Regime D (2 standard + 2 suboptimal) restricted strictly to RS3-Unseen genes!"""
    print("\n=== Diagnostic 5: Muñoz Regime D Restricted Strictly to RS3-Unseen Genes ===", flush=True)
    with open(MODEL_DIR / "phase8_oof_munoz_blocked_calibrators.pkl", "rb") as fh:
        cals = pickle.load(fh)
    iso_me = cals["iso_me_clean"]
    iso_rs3 = cals["iso_rs3_clean"]

    common = (
        mz_pred["3_OOF_ME_XGBoost_26feat"].notna()
        & mz_pred["rs3_seq_target_matched"].notna()
        & mz_pred["z_dld1"].notna()
    )
    df_all = mz_pred[common].copy()
    df_all["w_q1_me_clean"] = iso_me.predict(df_all["3_OOF_ME_XGBoost_26feat"].to_numpy(dtype=float))
    df_all["w_rs3"] = iso_rs3.predict(df_all["rs3_seq_target_matched"].to_numpy(dtype=float))
    df_all["is_suboptimal_guide"] = (
        (pd.to_numeric(df_all["weighted_isoform_disruption_frac"], errors="coerce") < 0.85)
        | (pd.to_numeric(df_all["nmd_escape_55nt_flag"], errors="coerce") >= 0.5)
        | (pd.to_numeric(df_all["inframe_x_disordered"], errors="coerce") > 0.15)
    )
    weight_cols = {"Q1_OOF_ME_CleanCal": "w_q1_me_clean", "RS3_SeqTarget_Weighted": "w_rs3"}

    rng = np.random.default_rng(42)
    rows = []
    for scope_name, df in [
        ("RegimeD_AllGenes", df_all),
        ("RegimeD_RS3_Unseen_Genes_Only", df_all[~df_all["in_rs3_munoz_train_gene"]].copy()),
    ]:
        for line_tag, z_col, ch_col in [("DLD1", "z_dld1", "chronos_dld1"), ("NCI-H1299", "z_h1299", "chronos_h1299"), ("RKO", "z_rko", "chronos_rko")]:
            gmeta = df.drop_duplicates("ensembl_gene_id").set_index("ensembl_gene_id")
            ch = pd.to_numeric(gmeta[ch_col], errors="coerce").dropna()
            pos_d = ch < -0.50
            ev_d = ch.index
            sdf = df[df["ensembl_gene_id"].isin(ev_d)].reset_index(drop=True)
            good_idx, bad_idx = {}, {}
            for g, idx in sdf.groupby("ensembl_gene_id").indices.items():
                sf = sdf["is_suboptimal_guide"].to_numpy()[idx]
                gi, bi = idx[~sf], idx[sf]
                if len(gi) >= 2 and len(bi) >= 2:
                    good_idx[g], bad_idx[g] = gi, bi
            v_disc = [g for g in ev_d if g in good_idx]
            yb = pos_d.loc[v_disc].astype(int).to_numpy()
            if yb.sum() < 5 or (1 - yb).sum() < 5:
                continue
            est_cols = ["Unweighted_Mean", "Unweighted_Median", "Second_Best_Guide_RRA", "Q1_OOF_ME_CleanCal", "RS3_SeqTarget_Weighted"]
            draw_res = {c: {"roc": [], "pr": [], "rec5": []} for c in est_cols}
            for _ in range(250):
                picks = np.concatenate([
                    np.concatenate([rng.choice(good_idx[g], size=2, replace=False), rng.choice(bad_idx[g], size=2, replace=False)])
                    for g in v_disc
                ])
                es = compute_estimators_df(sdf.iloc[picks], z_col, weight_cols, lam=0.35).loc[v_disc]
                for ecol in est_cols:
                    sc = es[ecol].to_numpy(dtype=float)
                    draw_res[ecol]["roc"].append(float(roc_auc_score(yb, sc)))
                    draw_res[ecol]["pr"].append(float(average_precision_score(yb, sc)))
                    draw_res[ecol]["rec5"].append(recall_at_fdr(yb, sc, 0.05))

            for comp in ["RS3_SeqTarget_Weighted", "Unweighted_Mean", "Unweighted_Median", "Second_Best_Guide_RRA"]:
                for mk in ["roc", "pr", "rec5"]:
                    ps = paired_boot_and_wilcoxon(draw_res["Q1_OOF_ME_CleanCal"][mk], draw_res[comp][mk])
                    rows.append({
                        "scope": scope_name, "cell_line": line_tag, "n_genes": len(v_disc), "n_pos": int(yb.sum()),
                        "metric": mk, "comparison": f"Q1_OOF_ME_CleanCal_vs_{comp}", **ps,
                    })

    df_out = pd.DataFrame(rows)
    df_out["wilcoxon_fdr_q"] = bh_fdr(df_out["wilcoxon_p"].to_numpy(dtype=float))
    df_out["wilcoxon_holm_p"] = holm_bonferroni(df_out["wilcoxon_p"].to_numpy(dtype=float))
    sub_show = df_out[df_out["comparison"].isin(["Q1_OOF_ME_CleanCal_vs_RS3_SeqTarget_Weighted", "Q1_OOF_ME_CleanCal_vs_Unweighted_Mean"])]
    print(sub_show[["scope", "cell_line", "n_genes", "n_pos", "metric", "comparison", "mean_a", "mean_b", "delta_mean", "win_pct", "wilcoxon_p", "wilcoxon_fdr_q"]].to_string(index=False), flush=True)
    return df_out


def main() -> None:
    ky_df = pd.read_csv(DATA_DIR / "KY_q1_modeling_table.csv", low_memory=False)
    av_df = pd.read_csv(DATA_DIR / "Avana_q1_modeling_table.csv", low_memory=False)
    oof_k2a = pd.read_csv(DATA_DIR / "phase8_oof_KY_to_Avana.csv", low_memory=False)
    oof_a2k = pd.read_csv(DATA_DIR / "phase8_oof_Avana_to_KY.csv", low_memory=False)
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

    if not (RES_DIR / "phase8c_variance_decomposition.csv").is_file():
        df_var, df_corr = run_diagnostic_1_variance_decomposition(ky_df, av_df, oof_k2a, oof_a2k, tl_vbc, mz_pred)
        atomic_csv(df_var, RES_DIR / "phase8c_variance_decomposition.csv")
        atomic_csv(df_corr, RES_DIR / "phase8c_gene_mean_correlations.csv")
    else:
        print("Skipping Diagnostic 1 (already cached on disk).", flush=True)

    if not (RES_DIR / "phase8c_avana_downsampling_learning_curve.csv").is_file():
        df_lc = run_diagnostic_2_avana_downsampling(ky_df, av_df)
        atomic_csv(df_lc, RES_DIR / "phase8c_avana_downsampling_learning_curve.csv")
    else:
        print("Skipping Diagnostic 2 (already cached on disk).", flush=True)

    df_bp = run_diagnostic_3_broad_selective_and_parsimony(ky_df, av_df, oof_k2a, oof_a2k, tl_vbc, mz_pred)
    atomic_csv(df_bp, RES_DIR / "phase8c_broad_selective_and_parsimony.csv")

    df_iso = run_diagnostic_4_isoform_rigor(ky_df, av_df, tl_vbc, mz_pred)
    atomic_csv(df_iso, RES_DIR / "phase8c_isoform_stratification_rigorous.csv")

    df_regd = run_diagnostic_5_munoz_regimeD_rs3_unseen(mz_pred)
    atomic_csv(df_regd, RES_DIR / "phase8c_munoz_regimeD_rs3_unseen.csv")

    print("\n=== Phase 8C Round-3 Surgical Diagnostics COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
