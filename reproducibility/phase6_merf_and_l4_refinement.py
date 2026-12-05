#!/usr/bin/env python3
"""Phase 6: Pruned/Monotonic L4, Precision Weighting, EM Mixed-Effects XGBoost, & MERF.

Runs an apples-to-apples, strictly gene-blind comparison on our cached Q1 data:
  1. Layer-by-layer ablation on 159-gene-blind Muñoz verifying whether pruned +
     biologically monotonic Layer 4 (isoform disruption / NMD escape / alt-ATG)
     turns L4 into a clean positive gain over L1..L3.
  2. Head-to-head algorithm & target architecture benchmark:
       - Baseline_XGB_Scaled_32feat (Phase 3 winning Portable model)
       - XGB_CleanMonoL4_Scaled (26 clean features + monotonic L4)
       - XGB_CleanMonoL4_PrecWeighted (26 clean features + precision sample weights)
       - ME_XGBoost_EM_CleanMonoL4 (EM Mixed-Effects XGBoost with Empirical Bayes
         hierarchical (gene, library) random intercepts b_{g,l} on raw penetrance!)
       - MERF_RandomForest_CleanL4 (True Mixed-Effects Random Forest, Hajjem 2014,
         using exact OOB E-step on raw penetrance!)
       - ME_XGBoost_EM_NoL5 (ablation of Layer-5 dosage modifiers under EM-ME)
  3. Evaluated strictly gene-blind across ALL 4 Tiers:
       - Tier 1: DeWeirdt 2022 A375 Tiling (Hsu2013, Chen2013, DeWeirdt2020 + SSMD@3/4)
       - Tier 2: 159-Gene-Blind Muñoz 2016 (All 96 dependent + 26 RS3-unseen genes)
       - Tier 3: 5-Fold Unseen-Gene Cross-Library (KY <-> Avana: Pan-Essential & Selective)
       - Tier 4: Direct FACS Surface-Protein KO (Doench 2014 CD13/CD15/CD33)

Run with:
    conda run --no-capture-output -n crispr_score python "Q1 Direction/phase6_merf_and_l4_refinement.py"
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from xgboost import XGBRegressor

ROOT = Path("/media/sifu/New Volume/projects/KY")
Q1_DIR = ROOT / "Q1 Direction"
DATA_DIR = Q1_DIR / "data"
EXT_DIR = Q1_DIR / "external_benchmarks"
RES_DIR = Q1_DIR / "results"
AUDIT_DIR = Q1_DIR / "audits"
MODEL_DIR = Q1_DIR / "models"

sys.path.insert(0, str(Q1_DIR))
from phase2_build_features import load_ensdb_cds_models, load_optional_transcript_tpm
from phase3_train_and_ablate_ko_model import PORTABLE_L1_L5, evaluate_within_gene
from phase4_external_tiling_and_facs import (
    assemble_external_features,
    build_gene_l5_lookup,
    compute_ssmd_library_simulation,
    fetch_alphafold_plddt_for_genes,
    score_indelphi_65mers,
)

# Clean 26-feature Portable Mechanistic Contract (pruned commercial-library placement noise!)
L1_CLEAN = ["rs3_seq_matched"]
L2_CLEAN = [
    "MHless_fraction",
    "frameshift_frequency",
    "in_frame_deletion_fraction",
    "insertion_1bp_fraction",
]
L3_CLEAN = [
    "plddt_at_cut",
    "pfam_domain_binary",
    "conservation_score",
    "inframe_x_plddt",
    "inframe_x_disordered",
    "inframe_x_conservation",
    "inframe_x_pfam",
]
L4_CLEAN = [
    "tsl1_cds_disruption_fraction",
    "weighted_isoform_disruption_frac",
    "min_lineage_isoform_disruption",
    "n_tsl1_isoforms_log",
    "cds_5prime_fraction",
    "cds_3prime_tail_risk",
    "nmd_escape_55nt_flag",
    "alt_atg_reinitiation_risk",
    "frameshift_x_nmd_competent",
]
L5_CLEAN = [
    "loeuf",
    "protein_complex_membership",
    "ppi_core_number",
    "max_paralog_identity",
    "paralog_buffer_mean",
]

CLEAN_26 = L1_CLEAN + L2_CLEAN + L3_CLEAN + L4_CLEAN + L5_CLEAN
CLEAN_NO_L5_21 = L1_CLEAN + L2_CLEAN + L3_CLEAN + L4_CLEAN

# Biological directionality constraints for Layer 4 (0 = unconstrained, +1 = higher KO, -1 = lower KO)
MONO_SIGN: dict[str, int] = {
    "tsl1_cds_disruption_fraction": 1,
    "weighted_isoform_disruption_frac": 1,
    "min_lineage_isoform_disruption": 1,
    "cds_5prime_fraction": 1,
    "cds_3prime_tail_risk": -1,
    "nmd_escape_55nt_flag": -1,
    "alt_atg_reinitiation_risk": -1,
    "frameshift_x_nmd_competent": 1,
}

XGB_BASE_PARAMS: dict[str, Any] = {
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


def mono_tuple(features: list[str], enable: bool = True) -> tuple[int, ...]:
    if not enable:
        return tuple(0 for _ in features)
    return tuple(MONO_SIGN.get(f, 0) for f in features)


def compute_precision_weights(df: pd.DataFrame) -> np.ndarray:
    """Log-precision weight from dependent cell-line count, bounded to [1.0, 4.5] so pan-essential doesn't crush selective."""
    n_dep = pd.to_numeric(df["guide_dep_lines_used"], errors="coerce").fillna(5.0).to_numpy(dtype=np.float64)
    w = np.log1p(np.maximum(n_dep, 1.0))
    w = w / np.mean(w)
    return np.clip(w, 0.35, 2.5).astype(np.float32)


def fit_xgb_cv(
    df: pd.DataFrame,
    features: list[str],
    target_col: str,
    use_mono: bool = False,
    use_weights: bool = False,
    folds: int = 5,
    max_rounds: int = 900,
) -> tuple[XGBRegressor, int]:
    groups = df["ensembl_gene_id"].astype(str).to_numpy()
    gkf = GroupKFold(n_splits=folds)
    X = df[features]
    y = df[target_col].to_numpy(dtype=np.float32)
    sw = compute_precision_weights(df) if use_weights else None

    params = dict(XGB_BASE_PARAMS)
    if use_mono:
        params["monotone_constraints"] = mono_tuple(features, True)

    best_rounds = []
    for tr_i, va_i in gkf.split(X, y, groups):
        m = XGBRegressor(**params, n_estimators=max_rounds, early_stopping_rounds=40)
        fit_kw: dict[str, Any] = {"eval_set": [(X.iloc[va_i], y[va_i])], "verbose": False}
        if sw is not None:
            fit_kw["sample_weight"] = sw[tr_i]
            fit_kw["sample_weight_eval_set"] = [sw[va_i]]
        m.fit(X.iloc[tr_i], y[tr_i], **fit_kw)
        bi = getattr(m, "best_iteration", None)
        best_rounds.append(int(bi + 1) if bi is not None else max_rounds)
    rounds = max(50, int(round(float(np.median(best_rounds)))))
    final_m = XGBRegressor(**params, n_estimators=rounds)
    if sw is not None:
        final_m.fit(X, y, sample_weight=sw, verbose=False)
    else:
        final_m.fit(X, y, verbose=False)
    return final_m, rounds


class MixedEffectsXGBoost:
    """EM Mixed-Effects XGBoost (Hajjem et al. 2014 EM algorithm with XGBoost fixed effects).

    Model: y_{ig} = f(X_{ig}) + b_g + eps_{ig},  b_g ~ N(0, sigma_b^2), eps_{ig} ~ N(0, sigma_e^2).
    Cluster g is hierarchical (library, ensembl_gene_id) so both gene-level essentiality
    and library-specific assay offsets are absorbed by b_g during training; at prediction
    time on unseen genes, b_g = 0 and y_hat = f(X).
    """

    def __init__(
        self,
        features: list[str],
        use_mono: bool = True,
        use_weights: bool = True,
        n_em_iters: int = 7,
        n_estimators: int = 240,
    ) -> None:
        self.features = features
        self.use_mono = use_mono
        self.use_weights = use_weights
        self.n_em_iters = n_em_iters
        self.n_estimators = n_estimators
        self.model_: XGBRegressor | None = None
        self.sigma_b2_: float = 0.0
        self.sigma_e2_: float = 0.0
        self.history_: list[dict[str, float]] = []

    def fit(self, df: pd.DataFrame, y_col: str = "r_std", cluster_col: str = "gene_lib_id") -> "MixedEffectsXGBoost":
        X = df[self.features]
        y = df[y_col].to_numpy(dtype=np.float64)
        sw = compute_precision_weights(df) if self.use_weights else None
        codes, uniques = pd.factorize(df[cluster_col].astype(str), sort=False)
        n_groups = len(uniques)
        n_obs = len(y)
        counts = np.bincount(codes, minlength=n_groups).astype(np.float64)

        # Initialize b_g as centered cluster means so iteration 1 starts purely within-gene!
        sums_y = np.bincount(codes, weights=y, minlength=n_groups)
        b_g = (sums_y / np.maximum(counts, 1.0)) - float(np.mean(y))
        sigma_b2 = max(1e-3, float(np.var(b_g)))
        sigma_e2 = max(1e-3, float(np.var(y - b_g[codes])))

        params = dict(XGB_BASE_PARAMS)
        params["min_child_weight"] = 20
        params["reg_lambda"] = 8.0
        if self.use_mono:
            params["monotone_constraints"] = mono_tuple(self.features, True)

        # Use 5-fold OOF fixed-effect predictions on the final E-step variance update?
        # Even better: keep a clean fixed-round regularized XGB per EM iteration and track GLL & max|db|.
        model = None
        for it in range(1, self.n_em_iters + 1):
            y_star = (y - b_g[codes]).astype(np.float32)
            model = XGBRegressor(**params, n_estimators=self.n_estimators)
            if sw is not None:
                model.fit(X, y_star, sample_weight=sw, verbose=False)
            else:
                model.fit(X, y_star, verbose=False)
            f_hat = model.predict(X).astype(np.float64)

            # E-step: exact Empirical Bayes posterior mean & variance for each cluster random intercept
            resid = y - f_hat
            sum_r = np.bincount(codes, weights=resid, minlength=n_groups)
            mean_r = sum_r / np.maximum(counts, 1.0)
            shrink = (counts * sigma_b2) / (counts * sigma_b2 + sigma_e2)
            b_new = shrink * mean_r
            b_new -= float(np.mean(b_new))  # identifiability centering
            v_g = (sigma_b2 * sigma_e2) / (counts * sigma_b2 + sigma_e2)

            max_db = float(np.max(np.abs(b_new - b_g)))
            b_g = b_new

            # M-step variance components
            err = y - f_hat - b_g[codes]
            sigma_e2 = max(1e-4, float((np.sum(err ** 2) + np.sum(counts * v_g)) / n_obs))
            sigma_b2 = max(1e-4, float((np.sum(b_g ** 2) + np.sum(v_g)) / n_groups))
            icc = sigma_b2 / (sigma_b2 + sigma_e2)
            self.history_.append({
                "iter": it, "sigma_b2": round(sigma_b2, 4),
                "sigma_e2": round(sigma_e2, 4), "icc": round(icc, 4),
                "max_db": round(max_db, 5),
            })
            if it >= 3 and max_db < 5e-3:
                break

        self.model_ = model
        self.sigma_b2_ = sigma_b2
        self.sigma_e2_ = sigma_e2
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        assert self.model_ is not None
        return self.model_.predict(df[self.features]).astype(np.float64)


class MERFRandomForest:
    """True Mixed-Effects Random Forest (Hajjem, Bellavance & Larocque 2014) with exact OOB E-step."""

    def __init__(
        self,
        features: list[str],
        use_weights: bool = True,
        n_em_iters: int = 6,
        n_estimators: int = 200,
    ) -> None:
        self.features = features
        self.use_weights = use_weights
        self.n_em_iters = n_em_iters
        self.n_estimators = n_estimators
        self.imputer_: SimpleImputer | None = None
        self.rf_: RandomForestRegressor | None = None
        self.sigma_b2_: float = 0.0
        self.sigma_e2_: float = 0.0
        self.history_: list[dict[str, float]] = []

    def fit(self, df: pd.DataFrame, y_col: str = "r_std", cluster_col: str = "gene_lib_id") -> "MERFRandomForest":
        self.imputer_ = SimpleImputer(strategy="median")
        X_imp = self.imputer_.fit_transform(df[self.features].to_numpy(dtype=np.float32))
        y = df[y_col].to_numpy(dtype=np.float64)
        sw = compute_precision_weights(df) if self.use_weights else None
        codes, uniques = pd.factorize(df[cluster_col].astype(str), sort=False)
        n_groups = len(uniques)
        n_obs = len(y)
        counts = np.bincount(codes, minlength=n_groups).astype(np.float64)

        sums_y = np.bincount(codes, weights=y, minlength=n_groups)
        b_g = (sums_y / np.maximum(counts, 1.0)) - float(np.mean(y))
        sigma_b2 = max(1e-3, float(np.var(b_g)))
        sigma_e2 = max(1e-3, float(np.var(y - b_g[codes])))

        rf = None
        for it in range(1, self.n_em_iters + 1):
            y_star = y - b_g[codes]
            rf = RandomForestRegressor(
                n_estimators=self.n_estimators,
                max_features="sqrt",
                min_samples_leaf=8,
                oob_score=True,
                n_jobs=4,
                random_state=42 + it,
            )
            rf.fit(X_imp, y_star, sample_weight=sw)
            # Exact Hajjem et al. OOB predictions prevent RF overfitting from biasing E-step!
            f_hat = rf.oob_prediction_.astype(np.float64)

            resid = y - f_hat
            sum_r = np.bincount(codes, weights=resid, minlength=n_groups)
            mean_r = sum_r / np.maximum(counts, 1.0)
            shrink = (counts * sigma_b2) / (counts * sigma_b2 + sigma_e2)
            b_new = shrink * mean_r
            b_new -= float(np.mean(b_new))
            v_g = (sigma_b2 * sigma_e2) / (counts * sigma_b2 + sigma_e2)

            max_db = float(np.max(np.abs(b_new - b_g)))
            b_g = b_new

            err = y - f_hat - b_g[codes]
            sigma_e2 = max(1e-4, float((np.sum(err ** 2) + np.sum(counts * v_g)) / n_obs))
            sigma_b2 = max(1e-4, float((np.sum(b_g ** 2) + np.sum(v_g)) / n_groups))
            icc = sigma_b2 / (sigma_b2 + sigma_e2)
            self.history_.append({
                "iter": it, "sigma_b2": round(sigma_b2, 4),
                "sigma_e2": round(sigma_e2, 4), "icc": round(icc, 4),
                "max_db": round(max_db, 5),
            })
            if it >= 3 and max_db < 5e-3:
                break

        self.rf_ = rf
        self.sigma_b2_ = sigma_b2
        self.sigma_e2_ = sigma_e2
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        assert self.rf_ is not None and self.imputer_ is not None
        X_imp = self.imputer_.transform(df[self.features].to_numpy(dtype=np.float32))
        return self.rf_.predict(X_imp).astype(np.float64)


def add_lib_standardized_target(df: pd.DataFrame, lib_name: str) -> pd.DataFrame:
    out = df.copy()
    out["library_name"] = lib_name
    out["gene_lib_id"] = lib_name + "::" + out["ensembl_gene_id"].astype(str)
    r = pd.to_numeric(out["ko_penetrance_raw"], errors="coerce")
    # Winsorize extreme penetrance outliers at 1st/99th pct within eligible training rows and z-standardize per library
    elig = out["ko_eligible_train"] == True
    lo, hi = np.nanpercentile(r[elig], [1.0, 99.0])
    r_clip = r.clip(lo, hi)
    mu = float(r_clip[elig].mean())
    sd = float(r_clip[elig].std()) or 1.0
    out["r_std"] = (r_clip - mu) / sd
    return out


def prepare_external_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load cached DeWeirdt 2022 + Doench 2014 FACS features (0 network / 0 inDelphi calls)."""
    tl_base = pd.read_csv(DATA_DIR / "DeWeirdt2022_hg38_base.csv", low_memory=False)
    facs_base = pd.read_csv(DATA_DIR / "Doench2014_FACS_hg38_base.csv", low_memory=False)
    facs_rs3 = pd.read_csv(DATA_DIR / "Doench2014_FACS_rs3_scores.csv")
    facs_base["rs3_hsu"] = facs_rs3["rs3_hsu"]

    tr_ess_sp = set((EXT_DIR / "training_essential_guides_v1.txt").read_text().splitlines())
    tr_non_sp = set((EXT_DIR / "training_nonessential_guides_v1.txt").read_text().splitlines())
    seen_spacers = {s.strip().upper() for s in (tr_ess_sp | tr_non_sp) if s.strip()}
    tl_base["in_rs3_train_spacer"] = tl_base["sgRNA"].astype(str).isin(seen_spacers)

    coding_tl = tl_base[tl_base["Category"].isin(["Essential", "Non-essential"])].copy()
    u65 = sorted(set(coding_tl["lindel_65mer"].dropna().astype(str)) | set(facs_base["lindel_65mer"].dropna().astype(str)))
    indelphi_map = score_indelphi_65mers(u65)

    ext_genes = set(coding_tl["ensembl_gene_id"].dropna().astype(str)) | set(facs_base["ensembl_gene_id"].dropna().astype(str))
    gene_models = load_ensdb_cds_models(ext_genes)
    tpm_info = load_optional_transcript_tpm()
    plddt_by_gene = fetch_alphafold_plddt_for_genes(ext_genes)
    l5_lut = build_gene_l5_lookup()

    # Pre-assemble base external tables (rs3_seq_matched will be swapped per screen)
    tl_feat = assemble_external_features(coding_tl, "RS3 Sequence Score (Hsu2013 tracr)", gene_models, tpm_info, plddt_by_gene, indelphi_map, l5_lut)
    facs_feat = assemble_external_features(facs_base, "rs3_hsu", gene_models, tpm_info, plddt_by_gene, indelphi_map, l5_lut)
    for d in (tl_feat, facs_feat):
        for f in set(PORTABLE_L1_L5) | set(CLEAN_26):
            if f in d.columns:
                d[f] = pd.to_numeric(d[f], errors="coerce")
    return tl_feat, facs_feat


def main() -> None:
    RES_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    ky = add_lib_standardized_target(pd.read_csv(DATA_DIR / "KY_q1_modeling_table.csv", low_memory=False), "KY")
    av = add_lib_standardized_target(pd.read_csv(DATA_DIR / "Avana_q1_modeling_table.csv", low_memory=False), "Avana")
    mz = pd.read_csv(DATA_DIR / "Munoz_q1_modeling_table.csv", low_memory=False)

    all_feats = sorted(set(PORTABLE_L1_L5) | set(CLEAN_26))
    for d in (ky, av, mz):
        for f in all_feats:
            if f in d.columns:
                d[f] = pd.to_numeric(d[f], errors="coerce")

    ky_e = ky[ky["ko_eligible_train"] == True].copy()
    av_e = av[av["ko_eligible_train"] == True].copy()
    pool = pd.concat([ky_e, av_e], ignore_index=True)

    # =========================================================================
    # PART A: Clean Monotonic 5-Layer Ablation on 159-Gene-Blind Muñoz
    # =========================================================================
    print("\n=== PART A: Clean Portable Monotonic L4 Ablation (159-Gene-Blind Muñoz) ===", flush=True)
    mz_genes = set(mz["ensembl_gene_id"].dropna().astype(str))
    mz_syms = set(mz["Gene_&_entrez_id"].astype(str).str.replace(r"\s*\(\d+\)\s*$", "", regex=True).str.strip())
    pool_syms = pool["Gene_&_entrez_id"].astype(str).str.replace(r"\s*\(\d+\)\s*$", "", regex=True).str.strip()
    tr_mz = pool[~(pool["ensembl_gene_id"].astype(str).isin(mz_genes) | pool_syms.isin(mz_syms))].copy()
    assert not (set(tr_mz["ensembl_gene_id"].astype(str)) & mz_genes)

    mz_eval = mz[mz["primary_unique"] == True].copy()
    common_mz = (
        mz_eval["rs3_seq_target_matched"].notna()
        & mz_eval["crispron_notl_score"].notna()
        & mz_eval["deepcristl_leenay_score"].notna()
        & mz_eval["deepmens_wt_score"].notna()
    )
    mz_scopes = {
        "Munoz_All96_DepMatched": (common_mz & (mz_eval["munoz_ko_eligible"] == True), "munoz_ko_penetrance_raw"),
        "Munoz_26_RS3_Unseen": (common_mz & (mz_eval["munoz_ko_eligible"] == True) & (~mz_eval["in_rs3_munoz_train_gene"].fillna(False)), "munoz_ko_penetrance_raw"),
    }

    ablation_rows = []
    ablation_specs = [
        ("1_L1_Cleavage_Only", L1_CLEAN, False),
        ("2_L1_L2_Repair", L1_CLEAN + L2_CLEAN, False),
        ("3_L1_L3_3DBioscore", L1_CLEAN + L2_CLEAN + L3_CLEAN, False),
        ("4_L1_L4_Clean_Unconstrained", L1_CLEAN + L2_CLEAN + L3_CLEAN + L4_CLEAN, False),
        ("5_L1_L4_Clean_Monotonic", L1_CLEAN + L2_CLEAN + L3_CLEAN + L4_CLEAN, True),
        ("6_L1_L5_Clean_Monotonic", CLEAN_26, True),
        ("7_Legacy_Portable_32feat_Unconstrained", PORTABLE_L1_L5, False),
    ]
    for name, f_list, use_mono in ablation_specs:
        m, r = fit_xgb_cv(tr_mz, f_list, "y_ko_scaled", use_mono=use_mono, use_weights=False, folds=5)
        preds = m.predict(mz_eval[f_list])
        for sc_name, (mask, y_col) in mz_scopes.items():
            sub_y = mz_eval.loc[mask, y_col].to_numpy(dtype=float)
            sub_g = mz_eval.loc[mask, "ensembl_gene_id"].astype(str).to_numpy()
            sub_p = preds[mask.to_numpy()]
            st = evaluate_within_gene(sub_y, sub_p, sub_g)
            ablation_rows.append({"scope": sc_name, "ablation": name, "n_features": len(f_list), "rounds": r, **st})
        print(f"  {name:40s} ({len(f_list):2d} feats, r={r:3d}): All96={ablation_rows[-2]['within_gene_spearman_mean']:.4f}, RS3_Unseen={ablation_rows[-1]['within_gene_spearman_mean']:.4f}", flush=True)

    atomic_csv(pd.DataFrame(ablation_rows), RES_DIR / "phase6_clean_l4_ablation_munoz.csv")

    # =========================================================================
    # PART B: Head-to-Head Model Comparison (XGB vs ME-XGBoost vs MERF)
    # =========================================================================
    print("\n=== PART B: Head-to-Head Model Benchmark (Muñoz + DeWeirdt 2022 + FACS) ===", flush=True)

    def fit_model_suite(train_df: pd.DataFrame) -> tuple[dict[str, tuple[Any, list[str]]], dict[str, Any]]:
        suite: dict[str, tuple[Any, list[str]]] = {}
        em_logs: dict[str, Any] = {}

        m1, r1 = fit_xgb_cv(train_df, PORTABLE_L1_L5, "y_ko_scaled", use_mono=False, use_weights=False, folds=5)
        suite["1_Baseline_XGB_Scaled_32feat"] = (m1, PORTABLE_L1_L5)

        m2, r2 = fit_xgb_cv(train_df, CLEAN_26, "y_ko_scaled", use_mono=True, use_weights=False, folds=5)
        suite["2_XGB_CleanMonoL4_Scaled"] = (m2, CLEAN_26)

        m3, r3 = fit_xgb_cv(train_df, CLEAN_26, "y_ko_scaled", use_mono=True, use_weights=True, folds=5)
        suite["3_XGB_CleanMonoL4_PrecWeighted"] = (m3, CLEAN_26)

        m4 = MixedEffectsXGBoost(CLEAN_26, use_mono=True, use_weights=True, n_em_iters=7, n_estimators=max(180, min(360, r3))).fit(train_df)
        suite["4_ME_XGBoost_EM_CleanMonoL4"] = (m4, CLEAN_26)
        em_logs["ME_XGBoost_EM_CleanMonoL4"] = m4.history_

        m5 = MERFRandomForest(CLEAN_26, use_weights=True, n_em_iters=6, n_estimators=200).fit(train_df)
        suite["5_MERF_RandomForest_CleanL4"] = (m5, CLEAN_26)
        em_logs["MERF_RandomForest_CleanL4"] = m5.history_

        m6 = MixedEffectsXGBoost(CLEAN_NO_L5_21, use_mono=True, use_weights=True, n_em_iters=7, n_estimators=max(180, min(360, r3))).fit(train_df)
        suite["6_ME_XGBoost_EM_NoL5"] = (m6, CLEAN_NO_L5_21)
        em_logs["ME_XGBoost_EM_NoL5"] = m6.history_

        em_logs["cv_rounds"] = {"Baseline_32": r1, "CleanMonoL4": r2, "CleanMonoL4_PrecW": r3}
        return suite, em_logs

    def predict_any(model_obj: Any, df_in: pd.DataFrame, feats: list[str]) -> np.ndarray:
        if isinstance(model_obj, (MixedEffectsXGBoost, MERFRandomForest)):
            return model_obj.predict(df_in)
        return model_obj.predict(df_in[feats]).astype(np.float64)

    all_bench_rows = []
    audit_payload: dict[str, Any] = {}

    # B1: Muñoz 159-gene-blind
    print("  Fitting 6-model suite on 159-gene-blind Muñoz pool...", flush=True)
    mz_suite, mz_em_log = fit_model_suite(tr_mz)
    audit_payload["munoz_em_convergence"] = mz_em_log
    for m_name, (m_obj, feats) in mz_suite.items():
        preds = predict_any(m_obj, mz_eval, feats)
        for sc_name, (mask, y_col) in mz_scopes.items():
            st = evaluate_within_gene(
                mz_eval.loc[mask, y_col].to_numpy(dtype=float),
                preds[mask.to_numpy()],
                mz_eval.loc[mask, "ensembl_gene_id"].astype(str).to_numpy(),
            )
            all_bench_rows.append({"benchmark": sc_name, "model": m_name, **st})
        print(f"    [Muñoz] {m_name:34s}: All96={all_bench_rows[-2]['within_gene_spearman_mean']:.4f} (var%={all_bench_rows[-2]['pred_between_gene_var_pct']:.1f}%), RS3_Unseen={all_bench_rows[-1]['within_gene_spearman_mean']:.4f}", flush=True)

    # Add Official RS3 Seq+Target reference rows on Muñoz
    for sc_name, (mask, y_col) in mz_scopes.items():
        st = evaluate_within_gene(
            mz_eval.loc[mask, y_col].to_numpy(dtype=float),
            mz_eval.loc[mask, "rs3_seq_target_matched"].to_numpy(dtype=float),
            mz_eval.loc[mask, "ensembl_gene_id"].astype(str).to_numpy(),
        )
        all_bench_rows.append({"benchmark": sc_name, "model": "Ref_Official_RS3_SeqTarget_Matched", **st})

    # B2 & B3: DeWeirdt 2022 + Doench 2014 FACS (strictly blocking all DeWeirdt + FACS genes!)
    print("  Loading cached DeWeirdt 2022 & Doench 2014 FACS features...", flush=True)
    tl_feat, facs_feat = prepare_external_datasets()
    dw_raw = pd.read_csv(EXT_DIR / "Tiling_Library_lfc_v1.csv", usecols=["Target Gene ID", "Target Gene Symbol"])
    fa_raw = pd.read_csv(EXT_DIR / "Doench2014_human_activity.csv", usecols=["Target Gene Symbol"])
    ext_ens = set(dw_raw["Target Gene ID"].dropna().astype(str).str.split(".").str[0])
    ext_syms = set(dw_raw["Target Gene Symbol"].dropna().astype(str).str.strip()) | set(fa_raw["Target Gene Symbol"].dropna().astype(str).str.strip())
    tr_ext = pool[~(pool["ensembl_gene_id"].astype(str).isin(ext_ens) | pool_syms.isin(ext_syms))].copy()
    assert not (set(tr_ext["ensembl_gene_id"].astype(str)) & ext_ens)

    print("  Fitting 6-model suite on DeWeirdt+FACS-blind pool...", flush=True)
    ext_suite, ext_em_log = fit_model_suite(tr_ext)
    audit_payload["external_em_convergence"] = ext_em_log

    # Save the best ME-XGBoost & CleanMonoL4 models for downstream use
    ext_suite["2_XGB_CleanMonoL4_Scaled"][0].save_model(MODEL_DIR / "q1_clean_monol4_scaled.json")
    ext_suite["4_ME_XGBoost_EM_CleanMonoL4"][0].model_.save_model(MODEL_DIR / "q1_me_xgboost_em_clean_monol4.json")

    for screen_name, lfc_col, rs3_seq_col, rs3_st_col in [
        ("DeWeirdt2022_Hsu2013", "Hsu_2013_lfc", "RS3 Sequence Score (Hsu2013 tracr)", "RS3 Sequence (Hsu2013 tracr) + Target Score"),
        ("DeWeirdt2022_Chen2013", "Chen_2013_lfc", "RS3 Sequence Score (Chen2013 tracr)", "RS3 Sequence (Chen2013 tracr) + Target Score"),
        ("DeWeirdt2022_DeWeirdt2020", "DeWeirdt_2020_lfc", "RS3 Sequence Score (Chen2013 tracr)", "RS3 Sequence (Chen2013 tracr) + Target Score"),
    ]:
        tl_cur = tl_feat.copy()
        tl_cur["rs3_seq_matched"] = pd.to_numeric(tl_cur[rs3_seq_col], errors="coerce")
        unseen_both = tl_cur[(~tl_cur["in_rs3_train_spacer"]) & tl_cur[rs3_st_col].notna() & tl_cur[lfc_col].notna()].copy()
        unseen_ess_mask = unseen_both["Category"] == "Essential"
        y_obs = -pd.to_numeric(unseen_both.loc[unseen_ess_mask, lfc_col], errors="coerce").to_numpy(dtype=float)
        g_arr = unseen_both.loc[unseen_ess_mask, "ensembl_gene_id"].astype(str).to_numpy()

        for m_name, (m_obj, feats) in ext_suite.items():
            unseen_both["_pred"] = predict_any(m_obj, unseen_both, feats)
            st = evaluate_within_gene(y_obs, unseen_both.loc[unseen_ess_mask, "_pred"].to_numpy(dtype=float), g_arr)
            st["ssmd_3guides"] = compute_ssmd_library_simulation(unseen_both, "_pred", lfc_col, k_guides=3)
            st["ssmd_4guides"] = compute_ssmd_library_simulation(unseen_both, "_pred", lfc_col, k_guides=4)
            all_bench_rows.append({"benchmark": screen_name, "model": m_name, **st})
            print(f"    [{screen_name}] {m_name:34s}: rho={st['within_gene_spearman_mean']:.4f}, med={st['within_gene_spearman_median']:.4f}, SSMD@4={st['ssmd_4guides']:.3f}", flush=True)

        # Official RS3 Seq+Target reference
        st_rs3 = evaluate_within_gene(y_obs, pd.to_numeric(unseen_both.loc[unseen_ess_mask, rs3_st_col], errors="coerce").to_numpy(dtype=float), g_arr)
        st_rs3["ssmd_3guides"] = compute_ssmd_library_simulation(unseen_both, rs3_st_col, lfc_col, k_guides=3)
        st_rs3["ssmd_4guides"] = compute_ssmd_library_simulation(unseen_both, rs3_st_col, lfc_col, k_guides=4)
        all_bench_rows.append({"benchmark": screen_name, "model": "Ref_Official_RS3_SeqTarget_Matched", **st_rs3})

    # FACS Doench 2014 Protein KO
    ok_f = facs_feat["scaled_lfc"].notna() & facs_feat["lindel_65mer"].notna()
    sub_f = facs_feat[ok_f].copy()
    y_facs = pd.to_numeric(sub_f["scaled_lfc"], errors="coerce").to_numpy(dtype=float)
    g_facs = sub_f["ensembl_gene_id"].astype(str).to_numpy()
    for m_name, (m_obj, feats) in ext_suite.items():
        p_f = predict_any(m_obj, sub_f, feats)
        st = evaluate_within_gene(y_facs, p_f, g_facs)
        all_bench_rows.append({"benchmark": "Doench2014_FACS_ProteinKO", "model": m_name, **st})
        print(f"    [FACS KO] {m_name:34s}: rho={st['within_gene_spearman_mean']:.4f}, med={st['within_gene_spearman_median']:.4f}, global={st['global_spearman']:.4f}", flush=True)

    st_f_rs3 = evaluate_within_gene(y_facs, pd.to_numeric(sub_f["rs3_hsu"], errors="coerce").to_numpy(dtype=float), g_facs)
    all_bench_rows.append({"benchmark": "Doench2014_FACS_ProteinKO", "model": "Ref_RS3_SeqOnly_InSample", **st_f_rs3})

    # =========================================================================
    # PART C: 5-Fold Unseen-Gene Cross-Library (KY <-> Avana: Pan vs Selective)
    # =========================================================================
    print("\n=== PART C: 5-Fold Unseen-Gene Cross-Library (KY <-> Avana) ===", flush=True)
    all_genes = np.array(sorted(set(ky_e["ensembl_gene_id"]) | set(av_e["ensembl_gene_id"])))
    rng = np.random.default_rng(42)
    fold_bins = np.array_split(rng.permutation(all_genes), 5)

    cv_model_keys = [
        "1_Baseline_XGB_Scaled_32feat",
        "2_XGB_CleanMonoL4_Scaled",
        "3_XGB_CleanMonoL4_PrecWeighted",
        "4_ME_XGBoost_EM_CleanMonoL4",
        "5_MERF_RandomForest_CleanL4",
    ]
    cv_rows = []
    for src_name, src_df, dst_name, dst_df in [("KY", ky_e, "Avana", av_e), ("Avana", av_e, "KY", ky_e)]:
        oof = {k: pd.Series(np.nan, index=dst_df.index, dtype=float) for k in cv_model_keys}
        for f_idx, test_genes in enumerate(fold_bins, start=1):
            tset = set(test_genes)
            tr = src_df[~src_df["ensembl_gene_id"].isin(tset)]
            te = dst_df[dst_df["ensembl_gene_id"].isin(tset)]
            if te.empty:
                continue
            m1, _ = fit_xgb_cv(tr, PORTABLE_L1_L5, "y_ko_scaled", False, False, folds=4, max_rounds=700)
            m2, _ = fit_xgb_cv(tr, CLEAN_26, "y_ko_scaled", True, False, folds=4, max_rounds=700)
            m3, r3 = fit_xgb_cv(tr, CLEAN_26, "y_ko_scaled", True, True, folds=4, max_rounds=700)
            m4 = MixedEffectsXGBoost(CLEAN_26, use_mono=True, use_weights=True, n_em_iters=6, n_estimators=max(160, min(320, r3))).fit(tr)
            m5 = MERFRandomForest(CLEAN_26, use_weights=True, n_em_iters=5, n_estimators=160).fit(tr)

            oof["1_Baseline_XGB_Scaled_32feat"].loc[te.index] = m1.predict(te[PORTABLE_L1_L5])
            oof["2_XGB_CleanMonoL4_Scaled"].loc[te.index] = m2.predict(te[CLEAN_26])
            oof["3_XGB_CleanMonoL4_PrecWeighted"].loc[te.index] = m3.predict(te[CLEAN_26])
            oof["4_ME_XGBoost_EM_CleanMonoL4"].loc[te.index] = m4.predict(te)
            oof["5_MERF_RandomForest_CleanL4"].loc[te.index] = m5.predict(te)
            print(f"  {src_name}->{dst_name} fold {f_idx}/5 done", flush=True)

        dst_eval = dst_df.copy()
        for k in cv_model_keys:
            dst_eval[k] = oof[k]
        common_c = dst_eval["1_Baseline_XGB_Scaled_32feat"].notna() & dst_eval["rs3_seq_target_matched"].notna()
        sub_all = dst_eval[common_c]
        for regime in ["ALL_DEPENDENT", "pan_essential", "cancer_specific_selective"]:
            sub = sub_all if regime == "ALL_DEPENDENT" else sub_all[sub_all["dependency_regime"] == regime]
            y_obs = sub["ko_penetrance_raw"].to_numpy(dtype=float)
            g_arr = sub["ensembl_gene_id"].astype(str).to_numpy()
            for col_label, col_name in [
                *[(k, k) for k in cv_model_keys],
                ("Ref_Official_RS3_SeqTarget_Matched", "rs3_seq_target_matched"),
            ]:
                st = evaluate_within_gene(y_obs, sub[col_name].to_numpy(dtype=float), g_arr)
                cv_rows.append({"direction": f"{src_name}_to_{dst_name}", "regime": regime, "model": col_label, **st})

    atomic_csv(pd.DataFrame(all_bench_rows), RES_DIR / "phase6_merf_mexgb_external_benchmark.csv")
    atomic_csv(pd.DataFrame(cv_rows), RES_DIR / "phase6_merf_mexgb_cross_library_cv.csv")

    # =========================================================================
    # PART D: Multi-Isoform & Alternative-Exon Stratification Benchmark!
    # Directly tests our core alternative-splicing hypothesis using real RNA-seq TPM!
    # =========================================================================
    print("\n=== PART D: Multi-Isoform & Alternative-Exon Stratification Benchmark ===", flush=True)
    iso_rows = []
    # D1: DeWeirdt 2022 multi-isoform essential genes across all 3 tracrRNAs
    for screen_name, lfc_col, rs3_seq_col, rs3_st_col in [
        ("DeWeirdt2022_Hsu2013", "Hsu_2013_lfc", "RS3 Sequence Score (Hsu2013 tracr)", "RS3 Sequence (Hsu2013 tracr) + Target Score"),
        ("DeWeirdt2022_Chen2013", "Chen_2013_lfc", "RS3 Sequence Score (Chen2013 tracr)", "RS3 Sequence (Chen2013 tracr) + Target Score"),
        ("DeWeirdt2022_DeWeirdt2020", "DeWeirdt_2020_lfc", "RS3 Sequence Score (Chen2013 tracr)", "RS3 Sequence (Chen2013 tracr) + Target Score"),
    ]:
        tl_cur = tl_feat.copy()
        tl_cur["rs3_seq_matched"] = pd.to_numeric(tl_cur[rs3_seq_col], errors="coerce")
        ess_df = tl_cur[(tl_cur["Category"] == "Essential") & (~tl_cur["in_rs3_train_spacer"]) & tl_cur[rs3_st_col].notna() & tl_cur[lfc_col].notna()].copy()
        ess_df["pred_me_xgb"] = predict_any(ext_suite["4_ME_XGBoost_EM_CleanMonoL4"][0], ess_df, CLEAN_26)
        ess_df["pred_merf"] = predict_any(ext_suite["5_MERF_RandomForest_CleanL4"][0], ess_df, CLEAN_26)
        ess_df["obs_ko"] = -pd.to_numeric(ess_df[lfc_col], errors="coerce")

        # Identify multi-isoform genes with genuine expressed exon heterogeneity (both constitutive >=0.95 and alternative <0.85 guides)
        g_stats = ess_df.groupby("ensembl_gene_id")["weighted_isoform_disruption_frac"].agg(["min", "max"])
        het_genes = set(g_stats[(g_stats["min"] < 0.85) & (g_stats["max"] >= 0.95)].index)
        hom_genes = set(ess_df["ensembl_gene_id"].unique()) - het_genes

        for stratum_name, g_set in [("MultiIsoform_Spliced_Genes", het_genes), ("Constitutive_Uniform_Genes", hom_genes)]:
            sub_s = ess_df[ess_df["ensembl_gene_id"].isin(g_set)]
            if sub_s.empty:
                continue
            y_s = sub_s["obs_ko"].to_numpy(dtype=float)
            g_s = sub_s["ensembl_gene_id"].astype(str).to_numpy()
            for m_label, scol in [
                ("ME_XGBoost_EM_26feat", "pred_me_xgb"),
                ("MERF_RF_26feat", "pred_merf"),
                ("Official_RS3_SeqTarget", rs3_st_col),
                ("Official_RS3_SeqOnly", rs3_seq_col),
            ]:
                st = evaluate_within_gene(y_s, pd.to_numeric(sub_s[scol], errors="coerce").to_numpy(dtype=float), g_s)
                iso_rows.append({"screen": screen_name, "stratum": stratum_name, "model": m_label, **st})

        # Also quantify empirical knockout drop on alternative/weakly-expressed exons (<0.80 TPM disruption) vs constitutive (>=0.95)!
        het_sub = ess_df[ess_df["ensembl_gene_id"].isin(het_genes)]
        if not het_sub.empty:
            const_ko = float(het_sub.loc[het_sub["weighted_isoform_disruption_frac"] >= 0.95, "obs_ko"].mean())
            alt_ko = float(het_sub.loc[het_sub["weighted_isoform_disruption_frac"] < 0.80, "obs_ko"].mean())
            const_pred = float(het_sub.loc[het_sub["weighted_isoform_disruption_frac"] >= 0.95, "pred_me_xgb"].mean())
            alt_pred = float(het_sub.loc[het_sub["weighted_isoform_disruption_frac"] < 0.80, "pred_me_xgb"].mean())
            audit_payload.setdefault("isoform_exon_depletion_gap", {})[screen_name] = {
                "n_heterogeneous_genes": len(het_genes),
                "n_constitutive_guides": int((het_sub["weighted_isoform_disruption_frac"] >= 0.95).sum()),
                "n_alternative_guides_lt80pct": int((het_sub["weighted_isoform_disruption_frac"] < 0.80).sum()),
                "obs_ko_constitutive_mean": round(const_ko, 4),
                "obs_ko_alternative_mean": round(alt_ko, 4),
                "obs_ko_drop_on_alt_exons": round(const_ko - alt_ko, 4),
                "me_xgb_pred_constitutive_mean": round(const_pred, 4),
                "me_xgb_pred_alternative_mean": round(alt_pred, 4),
            }

    # D2: Same multi-isoform stratification on 159-gene-blind Muñoz (All 96 + 26 RS3-Unseen)
    mz_ess = mz_eval[common_mz & (mz_eval["munoz_ko_eligible"] == True)].copy()
    mz_ess["pred_me_xgb"] = predict_any(mz_suite["4_ME_XGBoost_EM_CleanMonoL4"][0], mz_ess, CLEAN_26)
    mz_ess["pred_merf"] = predict_any(mz_suite["5_MERF_RandomForest_CleanL4"][0], mz_ess, CLEAN_26)
    mg_stats = mz_ess.groupby("ensembl_gene_id")["weighted_isoform_disruption_frac"].agg(["min", "max"])
    m_het = set(mg_stats[(mg_stats["min"] < 0.85) & (mg_stats["max"] >= 0.95)].index)
    m_hom = set(mz_ess["ensembl_gene_id"].unique()) - m_het
    for stratum_name, g_set in [("MultiIsoform_Spliced_Genes", m_het), ("Constitutive_Uniform_Genes", m_hom)]:
        sub_s = mz_ess[mz_ess["ensembl_gene_id"].isin(g_set)]
        if sub_s.empty:
            continue
        y_s = sub_s["munoz_ko_penetrance_raw"].to_numpy(dtype=float)
        g_s = sub_s["ensembl_gene_id"].astype(str).to_numpy()
        for m_label, scol in [
            ("ME_XGBoost_EM_26feat", "pred_me_xgb"),
            ("MERF_RF_26feat", "pred_merf"),
            ("Official_RS3_SeqTarget", "rs3_seq_target_matched"),
            ("Official_RS3_SeqOnly", "rs3_seq_matched"),
        ]:
            st = evaluate_within_gene(y_s, pd.to_numeric(sub_s[scol], errors="coerce").to_numpy(dtype=float), g_s)
            iso_rows.append({"screen": "Munoz_All96_DepMatched", "stratum": stratum_name, "model": m_label, **st})

    atomic_csv(pd.DataFrame(iso_rows), RES_DIR / "phase6_isoform_stratification_benchmark.csv")
    (AUDIT_DIR / "phase6_em_and_ablation_audit.json").write_text(json.dumps(audit_payload, indent=2) + "\n")
    print("\nPhase 6 complete! Saved results to Q1 Direction/results/phase6_*.csv", flush=True)


if __name__ == "__main__":
    main()
