#!/usr/bin/env python3
"""Phase 8A: Strict Reviewer #2 Hardening Pass (Stages 1-3 + Global FDR/Holm).

Addresses all Round-2 Reviewer #2 requirements in strict dependency order:
  Stage 1 (#6, #2, #9):
    - Drops CRISPRon/DeepMEns permanently from proposed features (26 clean features only).
    - Uses strictly GENE-CONSTANT precision weights (gene_dep_lines_total; hard assertion
      confirming zero within-gene weight variance & exact weighted-residual-sum == 0).
    - Upgrades MixedEffectsXGBoost to 5-fold GENE-GROUPED OOF predictions inside every
      EM E-step (eliminating in-sample E-step bias, matching MERF's OOB E-step).
    - Runs pre-specified champion model selection strictly on internal 5-fold unseen-gene
      KY <-> Avana cross-library OOF CV BEFORE touching external benchmarks!
  Stage 2 (#2 Permutation Null & Gate-3 Ablation CIs):
    - Empirical 200x gene-label permutation null for pred_between_gene_var_pct across
      EVERY tier (preserving exact real per-gene guide counts k_g), alongside true
      observed-target between-gene variance, RS3, VBC, Plain XGB, OOF-ME-XGB, and MERF.
    - Gate-3 progressive layer ablation (L1 -> L1+L2 -> L1..L3 -> L1..L4 -> L1..L5) with
      paired Wilcoxon p-values and 2,000x gene-cluster bootstrap 95% CIs on internal CV,
      DeWeirdt 2022, and Muñoz!
  Stage 3 (#1, #5, #7, #8):
    - Exact Win% / Tie% / Loss% + Non-Tie Win% + Non-Tie mean/median diff & quantiles
      for EVERY paired comparison across Tiers 1, 2, and 3!
    - Individual per-gene Spearman rho + 2,000x guide-level bootstrap 95% CIs for
      ANPEP (CD13), FUT4 (CD15), and CD33 (Tier 4 framed strictly as 3-gene orthogonal check).
    - Complete CONSORT sample-flow audit reconciling every gene/guide N across datasets.
    - Benjamini-Hochberg FDR (q-values) & Holm-Bonferroni adjusted p-values across all tests!
    - Saves strictly Muñoz-blocked 5-fold OOF predictions & KY/Avana OOF predictions for Phase 8B
      (zero-leakage Phase 5 isotonic calibrator & real single-cell-line rescue!).

Run with:
    conda run --no-capture-output -n crispr_score python "Q1 Direction/phase8_hardened_core_and_tiers.py"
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
from scipy.stats import spearmanr, wilcoxon
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from xgboost import XGBRegressor

ROOT = Path("/media/sifu/New Volume/projects/KY")
Q1_DIR = ROOT / "Q1 Direction"
DATA_DIR = Q1_DIR / "data"
EXT_DIR = Q1_DIR / "external_benchmarks"
MODEL_DIR = Q1_DIR / "models"
RES_DIR = Q1_DIR / "results"
AUDIT_DIR = Q1_DIR / "audits"

sys.path.insert(0, str(Q1_DIR))
from phase3_train_and_ablate_ko_model import evaluate_within_gene
from phase4_external_tiling_and_facs import compute_ssmd_library_simulation
from phase6_merf_and_l4_refinement import (
    CLEAN_26,
    CLEAN_NO_L5_21,
    L1_CLEAN,
    L2_CLEAN,
    L3_CLEAN,
    L4_CLEAN,
    L5_CLEAN,
    XGB_BASE_PARAMS,
    add_lib_standardized_target,
    mono_tuple,
    prepare_external_datasets,
)
from phase7_vbc_rs3_statistical_benchmark import (
    attach_vbc,
    extract_vbc_lookup,
    paired_bootstrap_ssmd,
    per_gene_spearman_series,
)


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


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR q-values handling NaNs cleanly."""
    p = np.asarray(pvals, dtype=float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if m == 0:
        return out
    pv = p[ok]
    order = np.argsort(pv)
    ranks = np.arange(1, m + 1, dtype=float)
    q = pv[order] * m / ranks
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    res = np.empty(m, dtype=float)
    res[order] = q
    out[ok] = res
    return out


def holm_bonferroni(pvals: np.ndarray) -> np.ndarray:
    """Holm-Bonferroni step-down adjusted p-values handling NaNs cleanly."""
    p = np.asarray(pvals, dtype=float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if m == 0:
        return out
    pv = p[ok]
    order = np.argsort(pv)
    mult = m - np.arange(m, dtype=float)
    adj = pv[order] * mult
    adj = np.maximum.accumulate(adj)
    adj = np.clip(adj, 0.0, 1.0)
    res = np.empty(m, dtype=float)
    res[order] = adj
    out[ok] = res
    return out


def compute_gene_constant_weights(df: pd.DataFrame) -> np.ndarray:
    """Strictly GENE-CONSTANT precision weights using gene_dep_lines_total per (library, gene).

    Guarantees w_ig == w_g for all guides i in gene g, preserving exact zero weighted residual sum:
      sum_{i in g} w_g * y_ko_centered == w_g * sum_{i in g} y_ko_centered == 0.
    """
    n_dep = pd.to_numeric(df["gene_dep_lines_total"], errors="coerce").fillna(5.0).to_numpy(dtype=np.float64)
    w = np.log1p(np.maximum(n_dep, 1.0))
    w = w / float(np.mean(w))
    w = np.clip(w, 0.35, 2.5)
    # Enforce exact constancy per gene_lib_id (defensive guard against any missing/float rounding)
    if "gene_lib_id" in df.columns:
        grp_key = df["gene_lib_id"].astype(str)
    else:
        grp_key = df["ensembl_gene_id"].astype(str)
    w_const = pd.Series(w, index=df.index).groupby(grp_key).transform("mean").to_numpy(dtype=np.float32)

    # Hard assertion: zero within-gene weight variance!
    max_w_sd = float(pd.Series(w_const, index=df.index).groupby(grp_key).std().fillna(0.0).max())
    if max_w_sd > 1e-6:
        raise RuntimeError(f"Gene-constant weight check failed: max_sd={max_w_sd}")
    if "y_ko_centered" in df.columns and df["y_ko_centered"].notna().all():
        max_wsum = float(
            pd.Series(w_const * df["y_ko_centered"].to_numpy(dtype=np.float64), index=df.index)
            .groupby(grp_key).sum().abs().max()
        )
        if max_wsum > 1e-5:
            raise RuntimeError(f"Exact zero weighted residual sum check failed: max_abs={max_wsum}")
    return w_const


def fit_xgb_gene_cv(
    df: pd.DataFrame,
    features: list[str],
    target_col: str,
    use_mono: bool = True,
    use_gene_weights: bool = False,
    folds: int = 5,
    max_rounds: int = 800,
) -> tuple[XGBRegressor, int]:
    groups = df["ensembl_gene_id"].astype(str).to_numpy()
    gkf = GroupKFold(n_splits=folds)
    X = df[features]
    y = df[target_col].to_numpy(dtype=np.float32)
    sw = compute_gene_constant_weights(df) if use_gene_weights else None

    params = dict(XGB_BASE_PARAMS)
    if use_mono:
        params["monotone_constraints"] = mono_tuple(features, True)

    best_rounds = []
    for tr_i, va_i in gkf.split(X, y, groups):
        m = XGBRegressor(**params, n_estimators=max_rounds, early_stopping_rounds=40)
        fkw: dict[str, Any] = {"eval_set": [(X.iloc[va_i], y[va_i])], "verbose": False}
        if sw is not None:
            fkw["sample_weight"] = sw[tr_i]
            fkw["sample_weight_eval_set"] = [sw[va_i]]
        m.fit(X.iloc[tr_i], y[tr_i], **fkw)
        bi = getattr(m, "best_iteration", None)
        best_rounds.append(int(bi + 1) if bi is not None else max_rounds)
    rounds = max(60, int(round(float(np.median(best_rounds)))))
    final_m = XGBRegressor(**params, n_estimators=rounds)
    if sw is not None:
        final_m.fit(X, y, sample_weight=sw, verbose=False)
    else:
        final_m.fit(X, y, verbose=False)
    return final_m, rounds


class OOFMixedEffectsXGBoost:
    """EM Mixed-Effects XGBoost with 5-Fold Gene-Grouped OOF E-step & Gene-Constant Weights.

    Eliminates in-sample fixed-effect overfitting bias in the E-step by computing
    f_hat_oof(X_ig) strictly out-of-fold (entire ensembl_gene_id held out!) at EVERY
    EM iteration before updating Empirical Bayes random intercepts b_{g,l}.
    """

    def __init__(
        self,
        features: list[str],
        use_mono: bool = True,
        use_gene_weights: bool = True,
        n_em_iters: int = 5,
        n_estimators: int = 230,
        oof_folds: int = 5,
    ) -> None:
        self.features = features
        self.use_mono = use_mono
        self.use_gene_weights = use_gene_weights
        self.n_em_iters = n_em_iters
        self.n_estimators = n_estimators
        self.oof_folds = oof_folds
        self.model_: XGBRegressor | None = None
        self.history_: list[dict[str, float]] = []

    def fit(self, df: pd.DataFrame, y_col: str = "r_std", cluster_col: str = "gene_lib_id") -> "OOFMixedEffectsXGBoost":
        X = df[self.features]
        y = df[y_col].to_numpy(dtype=np.float64)
        sw = compute_gene_constant_weights(df) if self.use_gene_weights else None
        codes, uniques = pd.factorize(df[cluster_col].astype(str), sort=False)
        gene_groups = df["ensembl_gene_id"].astype(str).to_numpy()
        n_groups = len(uniques)
        n_obs = len(y)
        counts = np.bincount(codes, minlength=n_groups).astype(np.float64)

        # Initialize b_{g,l} as centered cluster means so iteration 1 starts purely within-gene!
        sums_y = np.bincount(codes, weights=y, minlength=n_groups)
        b_g = (sums_y / np.maximum(counts, 1.0)) - float(np.mean(y))
        sigma_b2 = max(1e-3, float(np.var(b_g)))
        sigma_e2 = max(1e-3, float(np.var(y - b_g[codes])))

        params = dict(XGB_BASE_PARAMS)
        params["min_child_weight"] = 20
        params["reg_lambda"] = 8.0
        if self.use_mono:
            params["monotone_constraints"] = mono_tuple(self.features, True)

        gkf = GroupKFold(n_splits=self.oof_folds)
        splits = list(gkf.split(X, y, gene_groups))

        for it in range(1, self.n_em_iters + 1):
            y_star = (y - b_g[codes]).astype(np.float32)

            # Strictly out-of-fold (gene-blind!) fixed-effect predictions for unbiased E-step!
            f_oof = np.empty(n_obs, dtype=np.float64)
            for tr_i, va_i in splits:
                m_f = XGBRegressor(**params, n_estimators=self.n_estimators)
                if sw is not None:
                    m_f.fit(X.iloc[tr_i], y_star[tr_i], sample_weight=sw[tr_i], verbose=False)
                else:
                    m_f.fit(X.iloc[tr_i], y_star[tr_i], verbose=False)
                f_oof[va_i] = m_f.predict(X.iloc[va_i])

            # E-step: exact Empirical Bayes posterior mean & variance using OOF residuals
            resid = y - f_oof
            sum_r = np.bincount(codes, weights=resid, minlength=n_groups)
            mean_r = sum_r / np.maximum(counts, 1.0)
            shrink = (counts * sigma_b2) / (counts * sigma_b2 + sigma_e2)
            b_new = shrink * mean_r
            b_new -= float(np.mean(b_new))
            v_g = (sigma_b2 * sigma_e2) / (counts * sigma_b2 + sigma_e2)

            max_db = float(np.max(np.abs(b_new - b_g)))
            b_g = b_new

            err = y - f_oof - b_g[codes]
            sigma_e2 = max(1e-4, float((np.sum(err ** 2) + np.sum(counts * v_g)) / n_obs))
            sigma_b2 = max(1e-4, float((np.sum(b_g ** 2) + np.sum(v_g)) / n_groups))
            icc = sigma_b2 / (sigma_b2 + sigma_e2)
            self.history_.append({
                "iter": it, "sigma_b2": round(sigma_b2, 4),
                "sigma_e2": round(sigma_e2, 4), "icc": round(icc, 4),
                "max_db": round(max_db, 5),
            })
            if it >= 3 and max_db < 8e-3:
                break

        # Final full-data fixed-effect fit using converged OOF-estimated random intercepts b_g
        y_star_final = (y - b_g[codes]).astype(np.float32)
        final_m = XGBRegressor(**params, n_estimators=self.n_estimators)
        if sw is not None:
            final_m.fit(X, y_star_final, sample_weight=sw, verbose=False)
        else:
            final_m.fit(X, y_star_final, verbose=False)
        self.model_ = final_m
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        assert self.model_ is not None
        return self.model_.predict(df[self.features]).astype(np.float64)


class OOBMERFRandomForest:
    """Hajjem et al. (2014) Mixed-Effects Random Forest with OOB E-step & Gene-Constant Weights."""

    def __init__(self, features: list[str], use_gene_weights: bool = True, n_em_iters: int = 5, n_estimators: int = 180) -> None:
        self.features = features
        self.use_gene_weights = use_gene_weights
        self.n_em_iters = n_em_iters
        self.n_estimators = n_estimators
        self.imputer_: SimpleImputer | None = None
        self.rf_: RandomForestRegressor | None = None
        self.history_: list[dict[str, float]] = []

    def fit(self, df: pd.DataFrame, y_col: str = "r_std", cluster_col: str = "gene_lib_id") -> "OOBMERFRandomForest":
        self.imputer_ = SimpleImputer(strategy="median")
        X_imp = self.imputer_.fit_transform(df[self.features].to_numpy(dtype=np.float32))
        y = df[y_col].to_numpy(dtype=np.float64)
        sw = compute_gene_constant_weights(df) if self.use_gene_weights else None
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
            self.history_.append({"iter": it, "sigma_b2": round(sigma_b2, 4), "sigma_e2": round(sigma_e2, 4), "icc": round(sigma_b2 / (sigma_b2 + sigma_e2), 4), "max_db": round(max_db, 5)})
            if it >= 3 and max_db < 8e-3:
                break

        self.rf_ = rf
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        assert self.rf_ is not None and self.imputer_ is not None
        X_imp = self.imputer_.transform(df[self.features].to_numpy(dtype=np.float32))
        return self.rf_.predict(X_imp).astype(np.float64)


def between_gene_var_pct(values: np.ndarray, genes: np.ndarray) -> float:
    mask = np.isfinite(values)
    v = values[mask]
    g = genes[mask]
    tot = float(np.var(v, ddof=1)) if len(v) > 1 else 0.0
    if tot <= 0:
        return 0.0
    codes, _ = pd.factorize(g, sort=False)
    cnt = np.bincount(codes).astype(np.float64)
    means = np.bincount(codes, weights=v) / np.maximum(cnt, 1.0)
    gmean_per_obs = means[codes]
    return float(100.0 * np.var(gmean_per_obs, ddof=1) / tot)


def permutation_between_var_null(values: np.ndarray, genes: np.ndarray, n_perm: int = 200, seed: int = 42) -> dict[str, float]:
    """Empirical permutation baseline: shuffle gene labels across guides preserving exact per-gene k_g."""
    mask = np.isfinite(values)
    v = values[mask]
    g = genes[mask]
    tot = float(np.var(v, ddof=1)) if len(v) > 1 else 0.0
    if tot <= 0:
        return {"obs_pct": 0.0, "perm_mean_pct": 0.0, "perm_p025_pct": 0.0, "perm_p975_pct": 0.0, "excess_pct": 0.0}
    codes, _ = pd.factorize(g, sort=False)
    cnt = np.bincount(codes).astype(np.float64)
    obs_means = np.bincount(codes, weights=v) / np.maximum(cnt, 1.0)
    obs_pct = float(100.0 * np.var(obs_means[codes], ddof=1) / tot)

    rng = np.random.default_rng(seed)
    null_vals = np.empty(n_perm, dtype=float)
    for b in range(n_perm):
        shuf_v = rng.permutation(v)
        m_b = np.bincount(codes, weights=shuf_v) / np.maximum(cnt, 1.0)
        null_vals[b] = 100.0 * float(np.var(m_b[codes], ddof=1)) / tot

    return {
        "obs_pct": obs_pct,
        "perm_mean_pct": float(np.mean(null_vals)),
        "perm_p025_pct": float(np.percentile(null_vals, 2.5)),
        "perm_p975_pct": float(np.percentile(null_vals, 97.5)),
        "excess_pct": obs_pct - float(np.mean(null_vals)),
    }


def detailed_paired_stats(
    obs: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    genes: np.ndarray,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Full Reviewer #2 paired stats: exact Win/Tie/Loss%, Non-Tie mean/median/IQR, Wilcoxon p, & 2000x gene-cluster bootstrap CI."""
    sa = per_gene_spearman_series(obs, pred_a, genes)
    sb = per_gene_spearman_series(obs, pred_b, genes)
    common_g = sa.index.intersection(sb.index)
    a = sa.loc[common_g].to_numpy(dtype=float)
    b = sb.loc[common_g].to_numpy(dtype=float)
    diff = a - b
    n = len(diff)
    if n < 3:
        return {"n_paired_genes": n}

    wins = diff > 1e-12
    losses = diff < -1e-12
    ties = ~(wins | losses)
    n_win, n_tie, n_loss = int(wins.sum()), int(ties.sum()), int(losses.sum())
    n_nt = n_win + n_loss
    nt_diff = diff[~ties]

    if n_nt >= 1 and not np.all(diff == 0):
        w_p = float(wilcoxon(a, b, alternative="two-sided", zero_method="wilcox").pvalue)
    else:
        w_p = np.nan

    # 2,000x gene-cluster paired bootstrap for mean delta rho
    rng = np.random.default_rng(42)
    b_idx = rng.integers(0, n, size=(n_boot, n))
    b_means = diff[b_idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(b_means, [2.5, 97.5])
    boot_p = float(2.0 * min(np.mean(b_means <= 0.0), np.mean(b_means >= 0.0)))
    boot_p = max(boot_p, 1.0 / (n_boot + 1))

    nt_mean = float(np.mean(nt_diff)) if n_nt else np.nan
    nt_med = float(np.median(nt_diff)) if n_nt else np.nan
    ratio = float(nt_mean / nt_med) if (n_nt and abs(nt_med) > 1e-9) else np.nan

    return {
        "n_paired_genes": int(n),
        "mean_rho_a": float(np.mean(a)),
        "mean_rho_b": float(np.mean(b)),
        "delta_mean_rho": float(np.mean(diff)),
        "delta_median_rho": float(np.median(a) - np.median(b)),
        "boot_ci95_lo": float(ci_lo),
        "boot_ci95_hi": float(ci_hi),
        "boot_p": boot_p,
        "wilcoxon_p": w_p,
        "win_pct": float(100.0 * n_win / n),
        "tie_pct": float(100.0 * n_tie / n),
        "loss_pct": float(100.0 * n_loss / n),
        "nontie_win_pct": float(100.0 * n_win / n_nt) if n_nt else np.nan,
        "nontie_mean_diff": nt_mean,
        "nontie_median_diff": nt_med,
        "nontie_mean_to_median_ratio": ratio,
        "nontie_q25": float(np.percentile(nt_diff, 25)) if n_nt else np.nan,
        "nontie_q75": float(np.percentile(nt_diff, 75)) if n_nt else np.nan,
    }


def predict_model(m_obj: Any, df: pd.DataFrame, feats: list[str]) -> np.ndarray:
    if isinstance(m_obj, (OOFMixedEffectsXGBoost, OOBMERFRandomForest)):
        return m_obj.predict(df)
    return m_obj.predict(df[feats]).astype(np.float64)


def main() -> None:
    RES_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Load upgraded real-WGS-CN + real-RNA-seq-TPM modeling tables & external caches
    ky = add_lib_standardized_target(pd.read_csv(DATA_DIR / "KY_q1_modeling_table.csv", low_memory=False), "KY")
    av = add_lib_standardized_target(pd.read_csv(DATA_DIR / "Avana_q1_modeling_table.csv", low_memory=False), "Avana")
    mz = pd.read_csv(DATA_DIR / "Munoz_q1_modeling_table.csv", low_memory=False)
    tl_feat, facs_feat = prepare_external_datasets()

    for d in (ky, av, mz, tl_feat, facs_feat):
        for f in CLEAN_26:
            if f in d.columns:
                d[f] = pd.to_numeric(d[f], errors="coerce")

    # Attach cached official VBC-Scores
    t23, t20 = set(), set()
    for d in (ky, av, mz, tl_feat, facs_feat):
        r30 = d["rs3_30mer"].dropna().astype(str).str.upper()
        t23.update(r30.str.slice(4, 27).tolist())
        t20.update(r30.str.slice(4, 24).tolist())
    map_23, map_e20, map_20 = extract_vbc_lookup(t23, t20)
    ky = attach_vbc(ky, map_23, map_e20, map_20)
    av = attach_vbc(av, map_23, map_e20, map_20)
    mz = attach_vbc(mz, map_23, map_e20, map_20)
    tl_feat = attach_vbc(tl_feat, map_23, map_e20, map_20)
    facs_feat = attach_vbc(facs_feat, map_23, map_e20, map_20)

    ky_e = ky[ky["ko_eligible_train"] == True].copy()
    av_e = av[av["ko_eligible_train"] == True].copy()

    # =========================================================================
    # CONSORT SAMPLE-FLOW ACCOUNTING (#8)
    # =========================================================================
    consort = {
        "KY": {
            "raw_library_guides": int(len(ky)),
            "raw_unique_genes": int(ky["ensembl_gene_id"].nunique()),
            "post_wgs_cn_snp_eligible_guides": int(len(ky_e)),
            "post_wgs_cn_snp_eligible_genes": int(ky_e["ensembl_gene_id"].nunique()),
            "eligible_pan_essential_genes": int(ky_e.loc[ky_e["dependency_regime"] == "pan_essential", "ensembl_gene_id"].nunique()),
            "eligible_broad_selective_genes": int(ky_e.loc[ky_e["dependency_regime"] == "broad_selective", "ensembl_gene_id"].nunique()),
            "eligible_cancer_specific_selective_genes": int(ky_e.loc[ky_e["dependency_regime"] == "cancer_specific_selective", "ensembl_gene_id"].nunique()),
            "rs3_and_vbc_common_guides": int((ky_e["rs3_seq_target_matched"].notna() & ky_e["vbc_score_official"].notna()).sum()),
            "rs3_and_vbc_common_genes": int(ky_e.loc[ky_e["rs3_seq_target_matched"].notna() & ky_e["vbc_score_official"].notna(), "ensembl_gene_id"].nunique()),
        },
        "Avana": {
            "raw_library_guides": int(len(av)),
            "raw_unique_genes": int(av["ensembl_gene_id"].nunique()),
            "post_wgs_cn_snp_eligible_guides": int(len(av_e)),
            "post_wgs_cn_snp_eligible_genes": int(av_e["ensembl_gene_id"].nunique()),
            "eligible_pan_essential_genes": int(av_e.loc[av_e["dependency_regime"] == "pan_essential", "ensembl_gene_id"].nunique()),
            "eligible_broad_selective_genes": int(av_e.loc[av_e["dependency_regime"] == "broad_selective", "ensembl_gene_id"].nunique()),
            "eligible_cancer_specific_selective_genes": int(av_e.loc[av_e["dependency_regime"] == "cancer_specific_selective", "ensembl_gene_id"].nunique()),
            "rs3_and_vbc_common_guides": int((av_e["rs3_seq_target_matched"].notna() & av_e["vbc_score_official"].notna()).sum()),
            "rs3_and_vbc_common_genes": int(av_e.loc[av_e["rs3_seq_target_matched"].notna() & av_e["vbc_score_official"].notna(), "ensembl_gene_id"].nunique()),
        },
        "Munoz": {
            "raw_mapped_rows": int(len(mz)),
            "primary_unique_guides": int((mz["primary_unique"] == True).sum()),
            "dep_matched_eligible_guides": int((mz["munoz_ko_eligible"] == True).sum()),
            "dep_matched_eligible_genes": int(mz.loc[mz["munoz_ko_eligible"] == True, "ensembl_gene_id"].nunique()),
            "rs3_unseen_dep_genes": int(mz.loc[(mz["munoz_ko_eligible"] == True) & (~mz["in_rs3_munoz_train_gene"].fillna(False)), "ensembl_gene_id"].nunique()),
            "vbc_common_dep_guides": int(((mz["munoz_ko_eligible"] == True) & mz["rs3_seq_target_matched"].notna() & mz["vbc_score_official"].notna()).sum()),
        },
        "DeWeirdt2022": {
            "coding_essential_and_noness_guides": int(len(tl_feat)),
            "unseen_essential_rs3_valid_guides": int(((tl_feat["Category"] == "Essential") & (~tl_feat["in_rs3_train_spacer"]) & tl_feat["Hsu_2013_lfc"].notna() & tl_feat["RS3 Sequence (Hsu2013 tracr) + Target Score"].notna()).sum()),
            "unseen_essential_vbc_common_guides": int(((tl_feat["Category"] == "Essential") & (~tl_feat["in_rs3_train_spacer"]) & tl_feat["Hsu_2013_lfc"].notna() & tl_feat["RS3 Sequence (Hsu2013 tracr) + Target Score"].notna() & tl_feat["vbc_score_official"].notna()).sum()),
            "essential_genes": int(tl_feat.loc[tl_feat["Category"] == "Essential", "ensembl_gene_id"].nunique()),
            "nonessential_genes": int(tl_feat.loc[tl_feat["Category"] == "Non-essential", "ensembl_gene_id"].nunique()),
        },
        "Doench2014_FACS": {
            "mapped_guides": int(len(facs_feat)),
            "vbc_common_guides": int((facs_feat["scaled_lfc"].notna() & facs_feat["vbc_score_official"].notna() & facs_feat["rs3_hsu"].notna()).sum()),
            "genes": sorted(facs_feat["Target Gene Symbol"].dropna().unique().tolist()),
        },
    }

    # =========================================================================
    # STAGE 1: PRE-SPECIFIED INTERNAL CROSS-LIBRARY MODEL SELECTION (#2, #6, #9)
    # Lock champion strictly from 5-fold unseen-gene KY <-> Avana CV BEFORE external eval!
    # =========================================================================
    print("\n=== STAGE 1: Pre-Specified Internal 5-Fold Unseen-Gene Cross-Library Model Selection ===", flush=True)
    all_genes = np.array(sorted(set(ky_e["ensembl_gene_id"]) | set(av_e["ensembl_gene_id"])))
    rng = np.random.default_rng(42)
    fold_bins = np.array_split(rng.permutation(all_genes), 5)

    cand_keys = [
        "1_Plain_XGB_Unweighted_26feat",
        "2_Plain_XGB_GeneConstW_26feat",
        "3_OOF_ME_XGBoost_26feat",
        "4_OOF_ME_XGBoost_NoL5_21feat",
        "5_OOB_MERF_RF_26feat",
    ]
    cv_oof_store: dict[str, pd.DataFrame] = {}
    cv_rows = []
    perm_rows = []
    all_sig_rows = []

    for src_name, src_df, dst_name, dst_df in [("KY", ky_e, "Avana", av_e), ("Avana", av_e, "KY", ky_e)]:
        oof = {k: pd.Series(np.nan, index=dst_df.index, dtype=float) for k in cand_keys}
        # Also run Gate-3 layer-by-layer OOF on internal cross-library CV!
        layer_keys = ["Abl_L1", "Abl_L1_L2", "Abl_L1_L3", "Abl_L1_L4", "Abl_L1_L5"]
        oof_abl = {k: pd.Series(np.nan, index=dst_df.index, dtype=float) for k in layer_keys}

        for f_idx, test_genes in enumerate(fold_bins, start=1):
            tset = set(test_genes)
            tr = src_df[~src_df["ensembl_gene_id"].isin(tset)]
            te = dst_df[dst_df["ensembl_gene_id"].isin(tset)]
            if te.empty:
                continue
            assert not (set(tr["ensembl_gene_id"]) & set(te["ensembl_gene_id"]))

            m1, _ = fit_xgb_gene_cv(tr, CLEAN_26, "y_ko_scaled", use_mono=True, use_gene_weights=False, folds=4, max_rounds=700)
            m2, r2 = fit_xgb_gene_cv(tr, CLEAN_26, "y_ko_scaled", use_mono=True, use_gene_weights=True, folds=4, max_rounds=700)
            n_est = max(160, min(280, r2))
            m3 = OOFMixedEffectsXGBoost(CLEAN_26, use_mono=True, use_gene_weights=True, n_em_iters=5, n_estimators=n_est, oof_folds=5).fit(tr)
            m4 = OOFMixedEffectsXGBoost(CLEAN_NO_L5_21, use_mono=True, use_gene_weights=True, n_em_iters=5, n_estimators=n_est, oof_folds=5).fit(tr)
            m5 = OOBMERFRandomForest(CLEAN_26, use_gene_weights=True, n_em_iters=5, n_estimators=160).fit(tr)

            oof["1_Plain_XGB_Unweighted_26feat"].loc[te.index] = m1.predict(te[CLEAN_26])
            oof["2_Plain_XGB_GeneConstW_26feat"].loc[te.index] = m2.predict(te[CLEAN_26])
            oof["3_OOF_ME_XGBoost_26feat"].loc[te.index] = m3.predict(te)
            oof["4_OOF_ME_XGBoost_NoL5_21feat"].loc[te.index] = m4.predict(te)
            oof["5_OOB_MERF_RF_26feat"].loc[te.index] = m5.predict(te)

            # Gate-3 layer ablations on the same fold (gene-constant weighted XGB for clean layer isolation)
            for lk, fl in [
                ("Abl_L1", L1_CLEAN),
                ("Abl_L1_L2", L1_CLEAN + L2_CLEAN),
                ("Abl_L1_L3", L1_CLEAN + L2_CLEAN + L3_CLEAN),
                ("Abl_L1_L4", CLEAN_NO_L5_21),
            ]:
                ma, _ = fit_xgb_gene_cv(tr, fl, "y_ko_scaled", use_mono=True, use_gene_weights=True, folds=4, max_rounds=600)
                oof_abl[lk].loc[te.index] = ma.predict(te[fl])
            oof_abl["Abl_L1_L5"].loc[te.index] = oof["2_Plain_XGB_GeneConstW_26feat"].loc[te.index]
            print(f"  {src_name}->{dst_name} fold {f_idx}/5 complete", flush=True)

        dst_eval = dst_df.copy()
        for k in cand_keys:
            dst_eval[k] = oof[k]
        for lk in layer_keys:
            dst_eval[lk] = oof_abl[lk]
        cv_oof_store[f"{src_name}_to_{dst_name}"] = dst_eval

        # Evaluate on EXACT common guides (including RS3 & VBC)
        common_c = dst_eval[cand_keys[0]].notna() & dst_eval["rs3_seq_target_matched"].notna() & dst_eval["vbc_score_official"].notna()
        sub_all = dst_eval[common_c]

        # Empirical 200x permutation null for between-gene variance on this tier (#2)
        g_all = sub_all["ensembl_gene_id"].astype(str).to_numpy()
        for lbl, col in [
            ("Observed_Target_ko_penetrance_raw", "ko_penetrance_raw"),
            *[(k, k) for k in cand_keys],
            ("Official_RS3_SeqTarget", "rs3_seq_target_matched"),
            ("Official_VBC_Score", "vbc_score_official"),
        ]:
            p_res = permutation_between_var_null(sub_all[col].to_numpy(dtype=float), g_all, n_perm=200)
            perm_rows.append({"tier": f"Tier3_{src_name}_to_{dst_name}", "model": lbl, "rows": len(sub_all), "genes": int(pd.Series(g_all).nunique()), **p_res})

        for regime in ["ALL_DEPENDENT", "pan_essential", "cancer_specific_selective"]:
            sub = sub_all if regime == "ALL_DEPENDENT" else sub_all[sub_all["dependency_regime"] == regime]
            y_obs = sub["ko_penetrance_raw"].to_numpy(dtype=float)
            g_arr = sub["ensembl_gene_id"].astype(str).to_numpy()
            for lbl, col in [
                *[(k, k) for k in cand_keys],
                ("Official_RS3_SeqTarget", "rs3_seq_target_matched"),
                ("Official_VBC_Score", "vbc_score_official"),
                ("Official_RS3_SeqOnly", "rs3_seq_matched"),
            ]:
                st = evaluate_within_gene(y_obs, sub[col].to_numpy(dtype=float), g_arr)
                cv_rows.append({"direction": f"{src_name}_to_{dst_name}", "regime": regime, "model": lbl, **st})

    # Pre-specified Champion Selection Rule (#9): highest macro-average across the 4 core
    # unseen-gene internal CV cells (2 directions x {pan_essential, cancer_specific_selective})
    cv_df = pd.DataFrame(cv_rows)
    sel_cells = cv_df[cv_df["model"].isin(cand_keys) & cv_df["regime"].isin(["pan_essential", "cancer_specific_selective"])]
    sel_summary = sel_cells.groupby("model")["within_gene_spearman_mean"].mean().sort_values(ascending=False)
    champion_key = str(sel_summary.index[0])
    print("\n  Pre-Specified Internal CV Selection Scores (4-cell macro mean within-gene rho):", flush=True)
    for k, v in sel_summary.items():
        tag = " <-- LOCKED CHAMPION" if k == champion_key else ""
        print(f"    {k:36s}: {v:.5f}{tag}", flush=True)

    # Pairwise significance tests for model selection (#9) + Tier 3 Champion vs RS3 & VBC (#1)
    for direction in ["KY_to_Avana", "Avana_to_KY"]:
        de = cv_oof_store[direction]
        common_c = de[champion_key].notna() & de["rs3_seq_target_matched"].notna() & de["vbc_score_official"].notna()
        sub_all = de[common_c]
        for regime in ["ALL_DEPENDENT", "pan_essential", "cancer_specific_selective"]:
            sub = sub_all if regime == "ALL_DEPENDENT" else sub_all[sub_all["dependency_regime"] == regime]
            y_obs = sub["ko_penetrance_raw"].to_numpy(dtype=float)
            g_arr = sub["ensembl_gene_id"].astype(str).to_numpy()
            for comp_lbl, comp_col in [
                ("Official_RS3_SeqTarget", "rs3_seq_target_matched"),
                ("Official_VBC_Score", "vbc_score_official"),
                ("Plain_XGB_Unweighted_26feat", "1_Plain_XGB_Unweighted_26feat"),
                ("OOF_ME_XGBoost_26feat", "3_OOF_ME_XGBoost_26feat"),
            ]:
                if comp_col == champion_key:
                    continue
                ds = detailed_paired_stats(y_obs, sub[champion_key].to_numpy(dtype=float), sub[comp_col].to_numpy(dtype=float), g_arr)
                all_sig_rows.append({"family": "Tier3_CrossLibrary", "screen": f"{direction}_{regime}", "comparison": f"{champion_key}_vs_{comp_lbl}", **ds})

        # Also save unseen-gene OOF predictions for KY & Avana for Phase 8B real single-cell-line rescue!
        save_cols = ["sgRNA", "Gene_&_entrez_id", "ensembl_gene_id", "dependency_regime", "ko_penetrance_raw", "rs3_seq_target_matched", "vbc_score_official", *cand_keys]
        atomic_csv(de[save_cols], DATA_DIR / f"phase8_oof_{direction}.csv")

    # =========================================================================
    # STAGE 2B & STAGE 3: EXTERNAL BENCHMARKS (DeWeirdt 2022, Muñoz, FACS)
    # + Gate-3 Progressive Layer Ablation CIs + Empirical Permutation Nulls
    # =========================================================================
    pool = pd.concat([ky_e, av_e], ignore_index=True)
    pool_syms = pool["Gene_&_entrez_id"].astype(str).str.replace(r"\s*\(\d+\)\s*$", "", regex=True).str.strip()

    def fit_clean_suite(tr_df: pd.DataFrame) -> tuple[dict[str, tuple[Any, list[str]]], dict[str, Any]]:
        m1, r1 = fit_xgb_gene_cv(tr_df, CLEAN_26, "y_ko_scaled", use_mono=True, use_gene_weights=False, folds=5)
        m2, r2 = fit_xgb_gene_cv(tr_df, CLEAN_26, "y_ko_scaled", use_mono=True, use_gene_weights=True, folds=5)
        n_est = max(180, min(300, r2))
        m3 = OOFMixedEffectsXGBoost(CLEAN_26, use_mono=True, use_gene_weights=True, n_em_iters=5, n_estimators=n_est, oof_folds=5).fit(tr_df)
        m4 = OOFMixedEffectsXGBoost(CLEAN_NO_L5_21, use_mono=True, use_gene_weights=True, n_em_iters=5, n_estimators=n_est, oof_folds=5).fit(tr_df)
        m5 = OOBMERFRandomForest(CLEAN_26, use_gene_weights=True, n_em_iters=5, n_estimators=200).fit(tr_df)
        suite = {
            "1_Plain_XGB_Unweighted_26feat": (m1, CLEAN_26),
            "2_Plain_XGB_GeneConstW_26feat": (m2, CLEAN_26),
            "3_OOF_ME_XGBoost_26feat": (m3, CLEAN_26),
            "4_OOF_ME_XGBoost_NoL5_21feat": (m4, CLEAN_NO_L5_21),
            "5_OOB_MERF_RF_26feat": (m5, CLEAN_26),
        }
        meta = {"rounds_unweighted": r1, "rounds_weighted": r2, "oof_me_history": m3.history_, "oof_me_nol5_history": m4.history_, "merf_history": m5.history_}
        return suite, meta

    # --- A. DeWeirdt + FACS Strictly Gene-Blind Suite ---
    print("\n=== STAGE 2-3: DeWeirdt 2022 + FACS Strictly Gene-Blind Suite & Gate-3 Ablations ===", flush=True)
    dw_raw = pd.read_csv(EXT_DIR / "Tiling_Library_lfc_v1.csv", usecols=["Target Gene ID", "Target Gene Symbol"])
    fa_raw = pd.read_csv(EXT_DIR / "Doench2014_human_activity.csv", usecols=["Target Gene Symbol"])
    ext_ens = set(dw_raw["Target Gene ID"].dropna().astype(str).str.split(".").str[0])
    ext_syms = set(dw_raw["Target Gene Symbol"].dropna().astype(str).str.strip()) | set(fa_raw["Target Gene Symbol"].dropna().astype(str).str.strip())
    tr_ext = pool[~(pool["ensembl_gene_id"].astype(str).isin(ext_ens) | pool_syms.isin(ext_syms))].copy()
    assert not (set(tr_ext["ensembl_gene_id"].astype(str)) & ext_ens)

    ext_suite, ext_meta = fit_clean_suite(tr_ext)
    # Save hardened universal OOF-ME-XGBoost & GeneConstW-XGB models
    ext_suite["3_OOF_ME_XGBoost_26feat"][0].model_.save_model(MODEL_DIR / "phase8_oof_me_xgboost_26feat.json")
    ext_suite["2_Plain_XGB_GeneConstW_26feat"][0].save_model(MODEL_DIR / "phase8_plain_xgb_geneconstw_26feat.json")

    # Fit Gate-3 progressive ablation models on DeWeirdt-blocked pool (using OOF-ME-XGBoost & Plain GeneConstW)
    abl_specs = [
        ("L1_Cleavage", L1_CLEAN),
        ("L1_L2_Repair", L1_CLEAN + L2_CLEAN),
        ("L1_L3_3DStructure", L1_CLEAN + L2_CLEAN + L3_CLEAN),
        ("L1_L4_IsoformNMD", CLEAN_NO_L5_21),
        ("L1_L5_Dosage", CLEAN_26),
    ]
    ext_abl_models: dict[str, tuple[Any, list[str]]] = {}
    for aname, fl in abl_specs:
        if aname == "L1_L4_IsoformNMD":
            ext_abl_models[aname] = ext_suite["4_OOF_ME_XGBoost_NoL5_21feat"]
        elif aname == "L1_L5_Dosage":
            ext_abl_models[aname] = ext_suite["3_OOF_ME_XGBoost_26feat"]
        else:
            ma = OOFMixedEffectsXGBoost(fl, use_mono=True, use_gene_weights=True, n_em_iters=5, n_estimators=220, oof_folds=5).fit(tr_ext)
            ext_abl_models[aname] = (ma, fl)

    ext_h2h_rows = []
    gate3_rows = []

    for screen_name, lfc_col, rs3_seq_col, rs3_st_col in [
        ("DeWeirdt2022_Hsu2013", "Hsu_2013_lfc", "RS3 Sequence Score (Hsu2013 tracr)", "RS3 Sequence (Hsu2013 tracr) + Target Score"),
        ("DeWeirdt2022_Chen2013", "Chen_2013_lfc", "RS3 Sequence Score (Chen2013 tracr)", "RS3 Sequence (Chen2013 tracr) + Target Score"),
        ("DeWeirdt2022_DeWeirdt2020", "DeWeirdt_2020_lfc", "RS3 Sequence Score (Chen2013 tracr)", "RS3 Sequence (Chen2013 tracr) + Target Score"),
    ]:
        cur = tl_feat.copy()
        cur["rs3_seq_matched"] = pd.to_numeric(cur[rs3_seq_col], errors="coerce")
        for k, (mo, fl) in ext_suite.items():
            cur[k] = predict_model(mo, cur, fl)
        for aname, (mo, fl) in ext_abl_models.items():
            cur[f"abl_{aname}"] = predict_model(mo, cur, fl)

        common = (
            (~cur["in_rs3_train_spacer"])
            & cur[lfc_col].notna()
            & cur[rs3_st_col].notna()
            & cur["vbc_score_official"].notna()
            & cur["Rule Set 2 score"].notna()
        )
        sub_both = cur[common].copy()
        ess_df = sub_both[sub_both["Category"] == "Essential"].copy()
        y_obs = -pd.to_numeric(ess_df[lfc_col], errors="coerce").to_numpy(dtype=float)
        g_arr = ess_df["ensembl_gene_id"].astype(str).to_numpy()

        # Permutation null for between-gene variance on Tier 1
        for lbl, col in [
            ("Observed_Target_neg_LFC", lfc_col),
            *[(k, k) for k in cand_keys],
            ("Official_RS3_SeqTarget", rs3_st_col),
            ("Official_VBC_Score", "vbc_score_official"),
        ]:
            vals = -pd.to_numeric(ess_df[col], errors="coerce").to_numpy(dtype=float) if col == lfc_col else pd.to_numeric(ess_df[col], errors="coerce").to_numpy(dtype=float)
            p_res = permutation_between_var_null(vals, g_arr, n_perm=200)
            perm_rows.append({"tier": f"Tier1_{screen_name}", "model": lbl, "rows": len(ess_df), "genes": int(pd.Series(g_arr).nunique()), **p_res})

        for lbl, col in [
            *[(k, k) for k in cand_keys],
            ("Official_RS3_SeqTarget", rs3_st_col),
            ("Official_VBC_Score", "vbc_score_official"),
            ("Official_RS3_SeqOnly", rs3_seq_col),
            ("Rule_Set_2", "Rule Set 2 score"),
        ]:
            st = evaluate_within_gene(y_obs, pd.to_numeric(ess_df[col], errors="coerce").to_numpy(dtype=float), g_arr)
            st["ssmd_3guides"] = compute_ssmd_library_simulation(sub_both, col, lfc_col, k_guides=3)
            st["ssmd_4guides"] = compute_ssmd_library_simulation(sub_both, col, lfc_col, k_guides=4)
            ext_h2h_rows.append({"tier": "Tier1_DeWeirdt2022_CommonVBC", "screen": screen_name, "model": lbl, **st})
            print(f"  [{screen_name}] {lbl:32s}: rho={st['within_gene_spearman_mean']:.4f}, med={st['within_gene_spearman_median']:.4f}, SSMD@3={st['ssmd_3guides']:.3f}, SSMD@4={st['ssmd_4guides']:.3f}", flush=True)

        # Pairwise significance for BOTH locked champion AND OOF-ME-XGBoost vs RS3, VBC, RS2
        eval_heads = sorted(set([champion_key, "3_OOF_ME_XGBoost_26feat"]))
        for head_k in eval_heads:
            for comp_lbl, comp_col in [
                ("Official_RS3_SeqTarget", rs3_st_col),
                ("Official_VBC_Score", "vbc_score_official"),
                ("Rule_Set_2", "Rule Set 2 score"),
            ]:
                ds = detailed_paired_stats(y_obs, ess_df[head_k].to_numpy(dtype=float), pd.to_numeric(ess_df[comp_col], errors="coerce").to_numpy(dtype=float), g_arr)
                b3 = paired_bootstrap_ssmd(sub_both, head_k, comp_col, lfc_col, k_guides=3, n_boot=2000)
                b4 = paired_bootstrap_ssmd(sub_both, head_k, comp_col, lfc_col, k_guides=4, n_boot=2000)
                all_sig_rows.append({
                    "family": "Tier1_DeWeirdt2022", "screen": screen_name, "comparison": f"{head_k}_vs_{comp_lbl}", **ds,
                    "delta_ssmd3": b3["delta_ssmd"], "ssmd3_ci95_lo": b3["ci95_lo"], "ssmd3_ci95_hi": b3["ci95_hi"], "ssmd3_boot_p": b3["boot_p"],
                    "delta_ssmd4": b4["delta_ssmd"], "ssmd4_ci95_lo": b4["ci95_lo"], "ssmd4_ci95_hi": b4["ci95_hi"], "ssmd4_boot_p": b4["boot_p"],
                })

        # Gate-3 progressive ablation increments (step k vs step k-1)
        a_names = [x[0] for x in abl_specs]
        for idx_a in range(1, len(a_names)):
            prev_n, curr_n = a_names[idx_a - 1], a_names[idx_a]
            ds = detailed_paired_stats(y_obs, ess_df[f"abl_{curr_n}"].to_numpy(dtype=float), ess_df[f"abl_{prev_n}"].to_numpy(dtype=float), g_arr)
            gate3_rows.append({"benchmark": screen_name, "step": f"{prev_n}_to_{curr_n}", **ds})

    # --- B. Tier 4 FACS Per-Gene Bootstrap CIs (#5) ---
    print("\n=== TIER 4: Doench 2014 FACS Per-Gene 2,000x Guide-Level Bootstrap CIs (n=3 Genes) ===", flush=True)
    for k, (mo, fl) in ext_suite.items():
        facs_feat[k] = predict_model(mo, facs_feat, fl)
    crispor_tab = pd.read_csv(EXT_DIR / "doench2014-Hs.scores.tab", sep="\t")
    crispor_tab["sgRNA"] = crispor_tab["seq"].astype(str).str[:20].str.upper()
    facs_m = facs_feat.merge(crispor_tab[["sgRNA", "fusi"]].drop_duplicates("sgRNA"), on="sgRNA", how="left")
    ok_f = facs_m["scaled_lfc"].notna() & facs_m["vbc_score_official"].notna() & facs_m["rs3_hsu"].notna()
    sub_f = facs_m[ok_f].copy()

    facs_gene_rows = []
    rng_f = np.random.default_rng(42)
    for sym, grp in sub_f.groupby("Target Gene Symbol"):
        yg = pd.to_numeric(grp["scaled_lfc"], errors="coerce").to_numpy(dtype=float)
        ng = len(yg)
        for lbl, col in [
            *[(k, k) for k in cand_keys],
            ("Official_RS3_SeqOnly_InSample", "rs3_hsu"),
            ("Official_VBC_Score_InSample", "vbc_score_official"),
            ("Rule_Set_2_InSample", "fusi"),
        ]:
            pg = pd.to_numeric(grp[col], errors="coerce").to_numpy(dtype=float)
            okg = np.isfinite(yg) & np.isfinite(pg)
            yv, pv = yg[okg], pg[okg]
            rho_obs = float(spearmanr(yv, pv).statistic)
            # 2,000x guide-level bootstrap CI for this gene
            boots = []
            for _ in range(2000):
                bi = rng_f.integers(0, len(yv), size=len(yv))
                r_b = float(spearmanr(yv[bi], pv[bi]).statistic)
                if np.isfinite(r_b):
                    boots.append(r_b)
            ci_lo, ci_hi = np.percentile(boots, [2.5, 97.5])
            facs_gene_rows.append({"gene": sym, "n_guides": int(len(yv)), "model": lbl, "spearman_rho": rho_obs, "ci95_lo": float(ci_lo), "ci95_hi": float(ci_hi)})

    # Permutation null on FACS
    g_f = sub_f["ensembl_gene_id"].astype(str).to_numpy()
    for lbl, col in [
        ("Observed_Target_FACS_lfc", "scaled_lfc"),
        *[(k, k) for k in cand_keys],
        ("Official_RS3_SeqOnly", "rs3_hsu"),
        ("Official_VBC_Score", "vbc_score_official"),
    ]:
        p_res = permutation_between_var_null(pd.to_numeric(sub_f[col], errors="coerce").to_numpy(dtype=float), g_f, n_perm=200)
        perm_rows.append({"tier": "Tier4_Doench2014_FACS", "model": lbl, "rows": len(sub_f), "genes": 3, **p_res})

    # --- C. Tier 2 Muñoz 159-Gene-Blind Suite + OOF Predictions for Phase 5 Calibrator (#3) ---
    print("\n=== TIER 2: 159-Gene-Blind Muñoz Suite + Saving Muñoz-Blocked OOF Predictions for Phase 5 ===", flush=True)
    mz_genes = set(mz["ensembl_gene_id"].dropna().astype(str))
    mz_syms = set(mz["Gene_&_entrez_id"].astype(str).str.replace(r"\s*\(\d+\)\s*$", "", regex=True).str.strip())
    tr_mz = pool[~(pool["ensembl_gene_id"].astype(str).isin(mz_genes) | pool_syms.isin(mz_syms))].copy()
    assert not (set(tr_mz["ensembl_gene_id"].astype(str)) & mz_genes)

    mz_suite, mz_meta = fit_clean_suite(tr_mz)
    mz_eval = mz[mz["primary_unique"] == True].copy()
    for k, (mo, fl) in mz_suite.items():
        mz_eval[k] = predict_model(mo, mz_eval, fl)

    # Also compute strictly 5-fold gene-grouped OOF predictions on tr_mz for Phase 5 calibrator (#3)!
    print("  Computing 5-fold gene-grouped OOF predictions on Muñoz-blocked training pool (zero-leakage calibrator)...", flush=True)
    gkf_cal = GroupKFold(n_splits=5)
    oof_cal_pred = np.empty(len(tr_mz), dtype=np.float64)
    oof_cal_me = np.empty(len(tr_mz), dtype=np.float64)
    for tr_i, va_i in gkf_cal.split(tr_mz, tr_mz["y_ko_scaled"], tr_mz["ensembl_gene_id"].astype(str)):
        tr_sub, va_sub = tr_mz.iloc[tr_i], tr_mz.iloc[va_i]
        m_c = OOFMixedEffectsXGBoost(CLEAN_26, use_mono=True, use_gene_weights=True, n_em_iters=4, n_estimators=220, oof_folds=4).fit(tr_sub)
        oof_cal_me[va_i] = m_c.predict(va_sub)
        m_p, _ = fit_xgb_gene_cv(tr_sub, CLEAN_26, "y_ko_scaled", use_mono=True, use_gene_weights=True, folds=4, max_rounds=600)
        oof_cal_pred[va_i] = m_p.predict(va_sub[CLEAN_26])
    cal_df = pd.DataFrame({
        "ensembl_gene_id": tr_mz["ensembl_gene_id"].astype(str).to_numpy(),
        "ko_penetrance_raw": tr_mz["ko_penetrance_raw"].to_numpy(dtype=float),
        "r_std": tr_mz["r_std"].to_numpy(dtype=float),
        "oof_pred_oof_me_xgb": oof_cal_me,
        "oof_pred_plain_geneconstw": oof_cal_pred,
    })
    atomic_csv(cal_df, DATA_DIR / "phase8_munoz_blocked_oof_calibration_table.csv")
    atomic_csv(mz_eval, RES_DIR / "phase8_munoz_hardened_predictions.csv")

    # Gate-3 progressive ablation on Muñoz + Internal CV!
    mz_abl_models: dict[str, tuple[Any, list[str]]] = {}
    for aname, fl in abl_specs:
        if aname == "L1_L4_IsoformNMD":
            mz_abl_models[aname] = mz_suite["4_OOF_ME_XGBoost_NoL5_21feat"]
        elif aname == "L1_L5_Dosage":
            mz_abl_models[aname] = mz_suite["3_OOF_ME_XGBoost_26feat"]
        else:
            ma = OOFMixedEffectsXGBoost(fl, use_mono=True, use_gene_weights=True, n_em_iters=5, n_estimators=220, oof_folds=5).fit(tr_mz)
            mz_abl_models[aname] = (ma, fl)
    for aname, (mo, fl) in mz_abl_models.items():
        mz_eval[f"abl_{aname}"] = predict_model(mo, mz_eval, fl)

    common_mz = (mz_eval["munoz_ko_eligible"] == True) & mz_eval["rs3_seq_target_matched"].notna() & mz_eval["vbc_score_official"].notna()
    for sc_name, mask in [
        ("Munoz_All96_DepMatched_CommonVBC", common_mz),
        ("Munoz_26_RS3_Unseen_CommonVBC", common_mz & (~mz_eval["in_rs3_munoz_train_gene"].fillna(False))),
    ]:
        sub_m = mz_eval[mask].copy()
        ym = sub_m["munoz_ko_penetrance_raw"].to_numpy(dtype=float)
        gm = sub_m["ensembl_gene_id"].astype(str).to_numpy()

        if sc_name == "Munoz_All96_DepMatched_CommonVBC":
            for lbl, col in [
                ("Observed_Target_munoz_penetrance", "munoz_ko_penetrance_raw"),
                *[(k, k) for k in cand_keys],
                ("Official_RS3_SeqTarget", "rs3_seq_target_matched"),
                ("Official_VBC_Score", "vbc_score_official"),
            ]:
                p_res = permutation_between_var_null(pd.to_numeric(sub_m[col], errors="coerce").to_numpy(dtype=float), gm, n_perm=200)
                perm_rows.append({"tier": "Tier2_Munoz_All96", "model": lbl, "rows": len(sub_m), "genes": int(pd.Series(gm).nunique()), **p_res})

        for lbl, col in [
            *[(k, k) for k in cand_keys],
            ("Official_RS3_SeqTarget", "rs3_seq_target_matched"),
            ("Official_VBC_Score", "vbc_score_official"),
            ("Official_RS3_SeqOnly", "rs3_seq_matched"),
        ]:
            st = evaluate_within_gene(ym, pd.to_numeric(sub_m[col], errors="coerce").to_numpy(dtype=float), gm)
            ext_h2h_rows.append({"tier": "Tier2_Munoz2016_CommonVBC", "screen": sc_name, "model": lbl, **st})

        for head_k in sorted(set([champion_key, "3_OOF_ME_XGBoost_26feat"])):
            for comp_lbl, comp_col in [("Official_RS3_SeqTarget", "rs3_seq_target_matched"), ("Official_VBC_Score", "vbc_score_official")]:
                ds = detailed_paired_stats(ym, sub_m[head_k].to_numpy(dtype=float), pd.to_numeric(sub_m[comp_col], errors="coerce").to_numpy(dtype=float), gm)
                all_sig_rows.append({"family": "Tier2_Munoz2016", "screen": sc_name, "comparison": f"{head_k}_vs_{comp_lbl}", **ds})

        a_names = [x[0] for x in abl_specs]
        for idx_a in range(1, len(a_names)):
            prev_n, curr_n = a_names[idx_a - 1], a_names[idx_a]
            ds = detailed_paired_stats(ym, sub_m[f"abl_{curr_n}"].to_numpy(dtype=float), sub_m[f"abl_{prev_n}"].to_numpy(dtype=float), gm)
            gate3_rows.append({"benchmark": sc_name, "step": f"{prev_n}_to_{curr_n}", **ds})

    # Add Gate-3 internal cross-library ablation tests!
    for direction in ["KY_to_Avana", "Avana_to_KY"]:
        de = cv_oof_store[direction]
        common_c = de["Abl_L1"].notna() & de["rs3_seq_target_matched"].notna() & de["vbc_score_official"].notna()
        sub = de[common_c]
        y_obs = sub["ko_penetrance_raw"].to_numpy(dtype=float)
        g_arr = sub["ensembl_gene_id"].astype(str).to_numpy()
        l_seq = ["Abl_L1", "Abl_L1_L2", "Abl_L1_L3", "Abl_L1_L4", "Abl_L1_L5"]
        for idx_a in range(1, len(l_seq)):
            prev_n, curr_n = l_seq[idx_a - 1], l_seq[idx_a]
            ds = detailed_paired_stats(y_obs, sub[curr_n].to_numpy(dtype=float), sub[prev_n].to_numpy(dtype=float), g_arr)
            gate3_rows.append({"benchmark": f"InternalCV_{direction}_ALL", "step": f"{prev_n}_to_{curr_n}", **ds})

    # =========================================================================
    # GLOBAL MULTIPLE-TESTING CORRECTION (BH-FDR & Holm-Bonferroni) (#7)
    # =========================================================================
    sig_df = pd.DataFrame(all_sig_rows)
    sig_df["wilcoxon_fdr_q"] = bh_fdr(sig_df["wilcoxon_p"].to_numpy(dtype=float))
    sig_df["wilcoxon_holm_p"] = holm_bonferroni(sig_df["wilcoxon_p"].to_numpy(dtype=float))
    if "ssmd4_boot_p" in sig_df.columns:
        sig_df["ssmd4_fdr_q"] = bh_fdr(sig_df["ssmd4_boot_p"].to_numpy(dtype=float))
        sig_df["ssmd4_holm_p"] = holm_bonferroni(sig_df["ssmd4_boot_p"].to_numpy(dtype=float))
    if "ssmd3_boot_p" in sig_df.columns:
        sig_df["ssmd3_fdr_q"] = bh_fdr(sig_df["ssmd3_boot_p"].to_numpy(dtype=float))
        sig_df["ssmd3_holm_p"] = holm_bonferroni(sig_df["ssmd3_boot_p"].to_numpy(dtype=float))

    gate3_df = pd.DataFrame(gate3_rows)
    gate3_df["wilcoxon_fdr_q"] = bh_fdr(gate3_df["wilcoxon_p"].to_numpy(dtype=float))
    gate3_df["wilcoxon_holm_p"] = holm_bonferroni(gate3_df["wilcoxon_p"].to_numpy(dtype=float))

    atomic_csv(cv_df, RES_DIR / "phase8_tier3_cross_library_unified.csv")
    atomic_csv(pd.DataFrame(ext_h2h_rows), RES_DIR / "phase8_tiers12_external_unified.csv")
    atomic_csv(pd.DataFrame(facs_gene_rows), RES_DIR / "phase8_tier4_facs_per_gene_ci.csv")
    atomic_csv(pd.DataFrame(perm_rows), RES_DIR / "phase8_between_gene_var_permutation_null.csv")
    atomic_csv(sig_df, RES_DIR / "phase8_all_significance_tests_fdr_holm.csv")
    atomic_csv(gate3_df, RES_DIR / "phase8_gate3_layer_ablation_cis.csv")

    summary_audit = {
        "prespecified_internal_cv_selection_scores": {k: round(float(v), 5) for k, v in sel_summary.items()},
        "locked_champion_by_internal_cv": champion_key,
        "consort_sample_flow": consort,
        "external_em_meta": ext_meta,
        "munoz_em_meta": mz_meta,
    }
    (AUDIT_DIR / "phase8_hardening_audit.json").write_text(json.dumps(summary_audit, indent=2) + "\n")
    print(f"\nPhase 8A complete! Locked Champion={champion_key}. Saved all phase8_*.csv tables.", flush=True)


if __name__ == "__main__":
    main()
