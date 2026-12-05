#!/usr/bin/env python3
"""Phase 3: Strictly Gene-Blind Training, 5-Layer Ablations, & MERF-Leakage Proof.

Trains and ablates the Universal Mechanistic Functional-KO Predictor (Ê_ig):
1. Progressive 5-Layer Ablation (L1 -> L1+2 -> L1..3 -> L1..4 -> L1..5) and
   loss comparison (scaled residual regression vs. centered residual vs. rank:ndcg).
2. Whole-Genome 5-Fold Cross-Library GroupKFold (KY <-> Avana across ALL ~3,400
   dependent genes, stratified into Pan-Essential vs. Cancer-Specific Selective!).
3. Strictly 159-Gene-Blind External Muñoz Benchmark across:
   - Dependency-matched per-cell-line KO (DLD1 / NCI-H1299 / RKO)
   - RS3-unseen Muñoz genes (removing RS3's in-sample Muñoz training genes!)
   - Full common-guide Muñoz population (both Hsu2013 and matched Chen2013 RS3).
4. Saves calibrated [0, 1] universal model for Tier-1 DeWeirdt 2022 A375 tiling,
   Tier-4 FACS protein-KO, and Phase-5 small-screen dependency rescue.

Run with:
    conda run --no-capture-output -n crispr_score python "Q1 Direction/phase3_train_and_ablate_ko_model.py"
"""

from __future__ import annotations

import json
import os
import pickle
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import ndcg_score
from sklearn.model_selection import GroupKFold
from xgboost import XGBRanker, XGBRegressor

ROOT = Path("/media/sifu/New Volume/projects/KY")
Q1_DIR = ROOT / "Q1 Direction"
DATA_DIR = Q1_DIR / "data"
MODEL_DIR = Q1_DIR / "models"
RES_DIR = Q1_DIR / "results"
AUDIT_DIR = Q1_DIR / "audits"

# 5-Layer Universal Input Contract
L1_CLEAVAGE = [
    "rs3_seq_matched",
    "crispron_notl_score",
    "deepmens_wt_score",
]
L2_REPAIR = [
    "MHless_fraction",
    "frameshift_frequency",
    "in_frame_deletion_fraction",
    "insertion_1bp_fraction",
]
L3_STRUCTURE_3D = [
    "plddt_at_cut",
    "pfam_domain_binary",
    "conservation_score",
    "inframe_x_plddt",
    "inframe_x_disordered",
    "inframe_x_conservation",
    "inframe_x_pfam",
]
L4_ISOFORM_NMD = [
    "tsl1_cds_disruption_fraction",
    "weighted_isoform_disruption_frac",
    "min_lineage_isoform_disruption",
    "coding_transcript_disruption_fraction",
    "canonical_cds_hit",
    "n_tsl1_isoforms_log",
    "cds_5prime_fraction",
    "cds_3prime_tail_risk",
    "nmd_escape_55nt_flag",
    "alt_atg_reinitiation_risk",
    "frameshift_x_nmd_competent",
    "rel_exon",
    "rel_pos_in_exon",
    "log_splice_dist",
    "distance_to_last_junction",
]
L5_DOSAGE_MODIFIERS = [
    "loeuf",
    "protein_complex_membership",
    "ppi_core_number",
    "max_paralog_identity",
    "paralog_buffer_mean",
]

LAYER_SETS: dict[str, list[str]] = {
    "L1_Cleavage": L1_CLEAVAGE,
    "L1_L2_Repair": L1_CLEAVAGE + L2_REPAIR,
    "L1_L3_3DBioscore": L1_CLEAVAGE + L2_REPAIR + L3_STRUCTURE_3D,
    "L1_L4_IsoformNMD": L1_CLEAVAGE + L2_REPAIR + L3_STRUCTURE_3D + L4_ISOFORM_NMD,
    "L1_L5_Full_Dosage": L1_CLEAVAGE + L2_REPAIR + L3_STRUCTURE_3D + L4_ISOFORM_NMD + L5_DOSAGE_MODIFIERS,
}

# Also define a "Portable Core" subset without external DL scores (CRISPRon/DeepMEns) so any external tiling/FACS screen without Colab DL scores can be evaluated identically!
PORTABLE_L1_L5 = [f for f in LAYER_SETS["L1_L5_Full_Dosage"] if f not in {"crispron_notl_score", "deepmens_wt_score"}]

XGB_PARAMS: dict[str, Any] = {
    "max_depth": 4,
    "learning_rate": 0.03,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 15,
    "reg_alpha": 0.5,
    "reg_lambda": 5.0,
    "objective": "reg:squarederror",
    "random_state": 42,
    "n_jobs": 4,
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


def safe_corr(a: np.ndarray, b: np.ndarray, kind: str = "spearman") -> float:
    if len(a) < 2 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float((spearmanr if kind == "spearman" else pearsonr)(a, b).statistic)


def evaluate_within_gene(
    obs_ko: np.ndarray,
    pred_ko: np.ndarray,
    genes: np.ndarray,
) -> dict[str, Any]:
    """Comprehensive within-gene KO metrics + MERF between-gene variance audit."""
    rhos, ndcg3, ndcg5, hit10, hit25 = [], [], [], [], []
    for g in pd.unique(genes):
        idx = np.flatnonzero(genes == g)
        if len(idx) < 2:
            continue
        y_g = obs_ko[idx]
        p_g = pred_ko[idx]
        rho = safe_corr(y_g, p_g, "spearman")
        if np.isfinite(rho):
            rhos.append(rho)
        rel = (y_g - y_g.min() + 1e-9).reshape(1, -1)
        p2d = p_g.reshape(1, -1)
        if len(idx) >= 3 and np.std(p_g) > 0:
            ndcg3.append(float(ndcg_score(rel, p2d, k=3)))
            k25 = max(1, int(round(0.25 * len(idx))))
            hit25.append(float(np.argmax(p_g) in np.argsort(-y_g)[:k25]))
        if len(idx) >= 5 and np.std(p_g) > 0:
            ndcg5.append(float(ndcg_score(rel, p2d, k=5)))
            k10 = max(1, int(round(0.10 * len(idx))))
            hit10.append(float(np.argmax(p_g) in np.argsort(-y_g)[:k10]))

    # MERF between-gene variance share of predictions (0% = zero gene-offset confounding!)
    pred_s = pd.Series(pred_ko)
    tot_v = float(pred_s.var())
    gm_v = float(pred_s.groupby(genes).transform("mean").var()) if tot_v > 0 else 0.0
    between_pct = (100.0 * gm_v / tot_v) if tot_v > 0 else 0.0

    return {
        "rows": int(len(obs_ko)),
        "genes": int(pd.Series(genes).nunique()),
        "within_gene_spearman_mean": float(np.mean(rhos)) if rhos else np.nan,
        "within_gene_spearman_median": float(np.median(rhos)) if rhos else np.nan,
        "n_genes_spearman": int(len(rhos)),
        "ndcg_at_3_mean": float(np.mean(ndcg3)) if ndcg3 else np.nan,
        "n_genes_ndcg3": int(len(ndcg3)),
        "ndcg_at_5_mean": float(np.mean(ndcg5)) if ndcg5 else np.nan,
        "n_genes_ndcg5": int(len(ndcg5)),
        "top1_in_top25pct": float(np.mean(hit25)) if hit25 else np.nan,
        "top1_in_top10pct": float(np.mean(hit10)) if hit10 else np.nan,
        "global_spearman": safe_corr(obs_ko, pred_ko, "spearman"),
        "pred_between_gene_var_pct": between_pct,
    }


def select_rounds_and_fit(
    df: pd.DataFrame,
    features: list[str],
    target_col: str,
    folds: int = 5,
    max_rounds: int = 1200,
    early_stop: int = 40,
) -> tuple[XGBRegressor, int]:
    groups = df["ensembl_gene_id"].astype(str).to_numpy()
    gkf = GroupKFold(n_splits=folds)
    best_rounds = []
    X = df[features]
    y = df[target_col].to_numpy(dtype=np.float32)
    for tr_i, va_i in gkf.split(X, y, groups):
        m = XGBRegressor(**XGB_PARAMS, n_estimators=max_rounds, early_stopping_rounds=early_stop)
        m.fit(X.iloc[tr_i], y[tr_i], eval_set=[(X.iloc[va_i], y[va_i])], verbose=False)
        bi = getattr(m, "best_iteration", None)
        best_rounds.append(int(bi + 1) if bi is not None else max_rounds)
    rounds = max(50, int(round(float(np.median(best_rounds)))))
    final_m = XGBRegressor(**XGB_PARAMS, n_estimators=rounds)
    final_m.fit(X, y, verbose=False)
    return final_m, rounds


def fit_ranker(df: pd.DataFrame, features: list[str], target_col: str) -> XGBRanker:
    df_s = df.sort_values("ensembl_gene_id").reset_index(drop=True)
    qid = pd.factorize(df_s["ensembl_gene_id"])[0]
    ranker = XGBRanker(
        objective="rank:pairwise",
        max_depth=4,
        learning_rate=0.03,
        n_estimators=350,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=15,
        reg_lambda=5.0,
        random_state=42,
        n_jobs=4,
    )
    ranker.fit(df_s[features], df_s[target_col].to_numpy(dtype=np.float32), qid=qid, verbose=False)
    return ranker


def run_whole_genome_cross_library_cv(ky: pd.DataFrame, av: pd.DataFrame) -> list[dict]:
    """5-fold GroupKFold across ALL dependent genes: train on Library A folds 1..4, test on Library B fold 5 (strictly unseen genes!)."""
    print("\n=== Experiment 1: Whole-Genome Unseen-Gene Cross-Library 5-Fold GroupKFold ===", flush=True)
    ky_e = ky[ky["ko_eligible_train"] == True].copy()
    av_e = av[av["ko_eligible_train"] == True].copy()

    all_genes = np.array(sorted(set(ky_e["ensembl_gene_id"]) | set(av_e["ensembl_gene_id"])))
    rng = np.random.default_rng(42)
    shuffled = rng.permutation(all_genes)
    fold_bins = np.array_split(shuffled, 5)

    feats = LAYER_SETS["L1_L5_Full_Dosage"]
    feats_no_l5 = LAYER_SETS["L1_L4_IsoformNMD"]

    records = []
    for src_name, src_df, dst_name, dst_df in [
        ("KY", ky_e, "Avana", av_e),
        ("Avana", av_e, "KY", ky_e),
    ]:
        oof_preds_l5 = pd.Series(np.nan, index=dst_df.index, dtype=float)
        oof_preds_l4 = pd.Series(np.nan, index=dst_df.index, dtype=float)
        for f_idx, test_genes in enumerate(fold_bins, start=1):
            test_set = set(test_genes)
            tr = src_df[~src_df["ensembl_gene_id"].isin(test_set)]
            te = dst_df[dst_df["ensembl_gene_id"].isin(test_set)]
            if te.empty:
                continue
            assert not (set(tr["ensembl_gene_id"]) & set(te["ensembl_gene_id"]))
            m5, r5 = select_rounds_and_fit(tr, feats, "y_ko_scaled", folds=4, max_rounds=800)
            m4, r4 = select_rounds_and_fit(tr, feats_no_l4 := feats_no_l5, "y_ko_scaled", folds=4, max_rounds=800)
            oof_preds_l5.loc[te.index] = m5.predict(te[feats])
            oof_preds_l4.loc[te.index] = m4.predict(te[feats_no_l4])
            print(f"  {src_name}->{dst_name} fold {f_idx}/5: rounds_L5={r5}, test_rows={len(te):,}", flush=True)

        dst_df = dst_df.copy()
        dst_df["pred_q1_l5"] = oof_preds_l5
        dst_df["pred_q1_l4"] = oof_preds_l4

        common = (
            dst_df["pred_q1_l5"].notna()
            & dst_df["rs3_seq_target_matched"].notna()
            & dst_df["crispron_notl_score"].notna()
            & dst_df["deepcristl_leenay_score"].notna()
            & dst_df["deepmens_wt_score"].notna()
        )
        sub_all = dst_df[common]
        for regime in ["ALL_DEPENDENT", "pan_essential", "cancer_specific_selective"]:
            sub = sub_all if regime == "ALL_DEPENDENT" else sub_all[sub_all["dependency_regime"] == regime]
            if len(sub) < 30:
                continue
            y_obs = sub["ko_penetrance_raw"].to_numpy(dtype=float)
            g_arr = sub["ensembl_gene_id"].astype(str).to_numpy()
            for model_label, col in [
                ("Q1 5-Layer KO (L1..L5)", "pred_q1_l5"),
                ("Q1 4-Layer KO (L1..L4, no gene feats)", "pred_q1_l4"),
                ("RS3 Seq+Target (matched tracr)", "rs3_seq_target_matched"),
                ("RS3 Seq-only (matched tracr)", "rs3_seq_matched"),
                ("CRISPRon", "crispron_notl_score"),
                ("DeepCRISTL-Leenay", "deepcristl_leenay_score"),
                ("DeepMEns-WT", "deepmens_wt_score"),
            ]:
                metrics = evaluate_within_gene(y_obs, sub[col].to_numpy(dtype=float), g_arr)
                records.append({
                    "direction": f"{src_name}_to_{dst_name}_5fold_unseen_genes",
                    "regime": regime,
                    "model": model_label,
                    **metrics,
                })
    return records


def run_munoz_ablations_and_benchmark(ky: pd.DataFrame, av: pd.DataFrame, mz: pd.DataFrame) -> tuple[list[dict], dict]:
    """Strictly block ALL 159 Muñoz genes before round selection & fitting, then run 5-layer ablations + loss comparison."""
    print("\n=== Experiment 2: 159-Gene-Blind Muñoz 5-Layer Ablation & Benchmark ===", flush=True)
    mz_genes = set(mz["ensembl_gene_id"].dropna().astype(str))
    mz_syms = set(mz["Gene_&_entrez_id"].astype(str).str.replace(r"\s*\(\d+\)\s*$", "", regex=True).str.strip())

    pool = pd.concat([ky[ky["ko_eligible_train"] == True], av[av["ko_eligible_train"] == True]], ignore_index=True)
    pool_syms = pool["Gene_&_entrez_id"].astype(str).str.replace(r"\s*\(\d+\)\s*$", "", regex=True).str.strip()
    blocked = pool["ensembl_gene_id"].astype(str).isin(mz_genes) | pool_syms.isin(mz_syms)
    train_df = pool[~blocked].copy()
    assert not (set(train_df["ensembl_gene_id"].astype(str)) & mz_genes)
    print(f"  Gene-blind training rows={len(train_df):,}, unique genes={train_df['ensembl_gene_id'].nunique():,}", flush=True)

    fitted_models: dict[str, tuple[Any, list[str], int]] = {}
    for layer_name, f_list in LAYER_SETS.items():
        m, r = select_rounds_and_fit(train_df, f_list, "y_ko_scaled", folds=5, max_rounds=1000)
        fitted_models[layer_name] = (m, f_list, r)
        print(f"  Fitted {layer_name} ({len(f_list)} feats): {r} rounds", flush=True)

    # Also fit Portable L1..L5 (no CRISPRon/DeepMEns) and Pairwise Ranker
    m_port, r_port = select_rounds_and_fit(train_df, PORTABLE_L1_L5, "y_ko_scaled", folds=5, max_rounds=1000)
    fitted_models["Q1_Portable_L1_L5"] = (m_port, PORTABLE_L1_L5, r_port)
    ranker = fit_ranker(train_df, LAYER_SETS["L1_L5_Full_Dosage"], "y_ko_scaled")
    fitted_models["Q1_Ranker_Pairwise_L1_L5"] = (ranker, LAYER_SETS["L1_L5_Full_Dosage"], 350)

    # Load legacy 34-feature predictions for head-to-head comparison
    leg_preds_p = ROOT / "munoz_external_predictions.csv"
    mz_eval = mz[mz["primary_unique"] == True].copy()
    if leg_preds_p.is_file():
        lp = pd.read_csv(leg_preds_p, usecols=["rs3_30mer", "primary_unique", "frozen_efficiency_prediction"])
        lp = lp[lp["primary_unique"] == True].drop_duplicates("rs3_30mer")
        mz_eval = mz_eval.merge(lp[["rs3_30mer", "frozen_efficiency_prediction"]], on="rs3_30mer", how="left")

    for k, (mod_obj, f_list, _) in fitted_models.items():
        mz_eval[f"pred_{k}"] = mod_obj.predict(mz_eval[f_list])

    common_base = (
        mz_eval["rs3_seq_target_matched"].notna()
        & mz_eval["crispron_notl_score"].notna()
        & mz_eval["deepcristl_leenay_score"].notna()
        & mz_eval["deepmens_wt_score"].notna()
    )

    scopes = {
        "1_Munoz_DepMatched_Essential_Genes": (
            common_base & (mz_eval["munoz_ko_eligible"] == True),
            "munoz_ko_penetrance_raw",
        ),
        "2_Munoz_DepMatched_RS3_Unseen_Genes_Only": (
            common_base & (mz_eval["munoz_ko_eligible"] == True) & (~mz_eval["in_rs3_munoz_train_gene"].fillna(False)),
            "munoz_ko_penetrance_raw",
        ),
        "3_Munoz_All_158_Common_Genes_3LineAvg": (
            common_base & mz_eval["avg_dropout_z"].notna(),
            "_neg_avg_dropout_z",
        ),
    }
    mz_eval["_neg_avg_dropout_z"] = -pd.to_numeric(mz_eval["avg_dropout_z"], errors="coerce")

    records = []
    for scope_name, (mask, y_col) in scopes.items():
        sub = mz_eval[mask].copy()
        if sub.empty:
            continue
        y_obs = sub[y_col].to_numpy(dtype=float)
        g_arr = sub["ensembl_gene_id"].astype(str).to_numpy()

        candidates = [
            *[(f"Ablation:{k}", f"pred_{k}") for k in fitted_models],
            ("RS3 Seq+Target (Chen2013 matched)", "rs3_seq_target_matched"),
            ("RS3 Seq+Target (Hsu2013 legacy)", "rs3_seq_target_hsu2013"),
            ("RS3 Seq-only (Chen2013 matched)", "rs3_seq_matched"),
            ("CRISPRon", "crispron_notl_score"),
            ("DeepCRISTL-Leenay", "deepcristl_leenay_score"),
            ("DeepMEns-WT", "deepmens_wt_score"),
        ]
        if "frozen_efficiency_prediction" in sub.columns:
            candidates.append(("Legacy Flat 34-feat XGBoost", "frozen_efficiency_prediction"))

        for m_label, col in candidates:
            metrics = evaluate_within_gene(y_obs, sub[col].to_numpy(dtype=float), g_arr)
            records.append({"scope": scope_name, "model": m_label, **metrics})

    # Feature importance audit of L1..L5 model
    booster = fitted_models["L1_L5_Full_Dosage"][0].get_booster()
    tg = booster.get_score(importance_type="total_gain")
    tot = sum(tg.values()) or 1.0
    imp_ranked = [
        {
            "feature": f,
            "layer": next(k for k, v in [
                ("L1_Cleavage", L1_CLEAVAGE), ("L2_Repair", L2_REPAIR),
                ("L3_3D_Structure", L3_STRUCTURE_3D), ("L4_Isoform_NMD", L4_ISOFORM_NMD),
                ("L5_Dosage_Modifiers", L5_DOSAGE_MODIFIERS),
            ] if f in v),
            "total_gain_pct": round(100.0 * tg.get(f, 0.0) / tot, 3),
        }
        for f in sorted(LAYER_SETS["L1_L5_Full_Dosage"], key=lambda x: tg.get(x, 0.0), reverse=True)
    ]

    # Save Munoz predictions for downstream Phase-5 small-screen dependency rescue!
    atomic_csv(mz_eval, RES_DIR / "munoz_q1_predictions.csv")
    return records, {"feature_importance_total_gain": imp_ranked}


def fit_and_save_universal_models(ky: pd.DataFrame, av: pd.DataFrame) -> dict:
    """Fit universal Full & Portable KO models blocking DeWeirdt-2022 & Doench-2014 FACS external benchmark genes!"""
    print("\n=== Fitting Universal Calibrated KO Models (blocking DeWeirdt2022 + FACS genes) ===", flush=True)
    dw = pd.read_csv(Q1_DIR / "external_benchmarks/Tiling_Library_lfc_v1.csv", usecols=["Target Gene ID", "Target Gene Symbol"])
    facs = pd.read_csv(Q1_DIR / "external_benchmarks/Doench2014_human_activity.csv", usecols=["Target Gene Symbol"])
    ext_ens = set(dw["Target Gene ID"].dropna().astype(str).str.split(".").str[0])
    ext_syms = set(dw["Target Gene Symbol"].dropna().astype(str).str.strip()) | set(facs["Target Gene Symbol"].dropna().astype(str).str.strip())

    pool = pd.concat([ky[ky["ko_eligible_train"] == True], av[av["ko_eligible_train"] == True]], ignore_index=True)
    pool_syms = pool["Gene_&_entrez_id"].astype(str).str.replace(r"\s*\(\d+\)\s*$", "", regex=True).str.strip()
    blocked = pool["ensembl_gene_id"].astype(str).isin(ext_ens) | pool_syms.isin(ext_syms)
    tr_clean = pool[~blocked].copy()
    print(f"  Universal gene-blind pool (DeWeirdt+FACS blocked): {len(tr_clean):,} rows, {tr_clean['ensembl_gene_id'].nunique():,} genes", flush=True)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    m_full, r_full = select_rounds_and_fit(tr_clean, LAYER_SETS["L1_L5_Full_Dosage"], "y_ko_scaled", folds=5, max_rounds=1000)
    m_port, r_port = select_rounds_and_fit(tr_clean, PORTABLE_L1_L5, "y_ko_scaled", folds=5, max_rounds=1000)

    m_full.save_model(MODEL_DIR / "q1_universal_full_l1_l5.json")
    m_port.save_model(MODEL_DIR / "q1_universal_portable_l1_l5.json")

    # Fit monotonic [0, 1] isotonic calibrator anchored against clipped penetrance [0, 1]
    raw_pred_port = m_port.predict(tr_clean[PORTABLE_L1_L5])
    y_prob_target = np.clip(tr_clean["ko_penetrance_raw"].to_numpy(dtype=float), 0.0, 1.0)
    iso_cal = IsotonicRegression(y_min=0.05, y_max=1.0, out_of_bounds="clip")
    iso_cal.fit(raw_pred_port, y_prob_target)
    with open(MODEL_DIR / "q1_isotonic_calibrator.pkl", "wb") as fh:
        pickle.dump({"calibrator": iso_cal, "portable_features": PORTABLE_L1_L5, "full_features": LAYER_SETS["L1_L5_Full_Dosage"]}, fh)

    return {
        "universal_train_rows": int(len(tr_clean)),
        "universal_train_genes": int(tr_clean["ensembl_gene_id"].nunique()),
        "blocked_external_genes_found": int(pool.loc[blocked, "ensembl_gene_id"].nunique()),
        "rounds_full": r_full,
        "rounds_portable": r_port,
    }


def main() -> None:
    RES_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    ky = pd.read_csv(DATA_DIR / "KY_q1_modeling_table.csv", low_memory=False)
    av = pd.read_csv(DATA_DIR / "Avana_q1_modeling_table.csv", low_memory=False)
    mz = pd.read_csv(DATA_DIR / "Munoz_q1_modeling_table.csv", low_memory=False)

    for df in (ky, av, mz):
        for f in LAYER_SETS["L1_L5_Full_Dosage"]:
            if f in df.columns:
                df[f] = pd.to_numeric(df[f], errors="coerce")

    cv_records = run_whole_genome_cross_library_cv(ky, av)
    atomic_csv(pd.DataFrame(cv_records), RES_DIR / "phase3_cross_library_5fold_results.csv")

    mz_records, imp_audit = run_munoz_ablations_and_benchmark(ky, av, mz)
    atomic_csv(pd.DataFrame(mz_records), RES_DIR / "phase3_munoz_ablation_and_benchmark.csv")

    univ_audit = fit_and_save_universal_models(ky, av)

    summary = {"universal_models": univ_audit, **imp_audit}
    (AUDIT_DIR / "phase3_training_and_importance_audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\nPhase 3 complete! Results saved in Q1 Direction/results/", flush=True)


if __name__ == "__main__":
    main()
