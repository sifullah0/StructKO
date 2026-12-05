
"""Phase 8B: Redesigned Zero-Leakage Phase 5 Small-Screen Dependency Rescue (#3, #4, #7).

Fixes Reviewer #2's Critiques #3 (calibrator leakage), #4 (saturation ceiling & missing CIs),
and #7 (multiple-testing correction):
  1. Zero-Leakage OOF Isotonic Calibration (#3):
     - Fits IsotonicRegression strictly on 5-fold gene-grouped OOF predictions from the
       159-gene-blind Muñoz-blocked pool (phase8_munoz_blocked_oof_calibration_table.csv).
     - Explicitly compares Before (legacy Phase 3 calibrator) vs After (clean OOF calibrator)
       on Muñoz Extreme Split to prove whether the prior leak affected metrics.
  2. Non-Saturated Muñoz Rescue Regimes (#4):
     - Regime A: Original Extreme Split (Chronos < -0.75 vs > -0.25) [Before/After check]
     - Regime B: Borderline / Moderate Dependencies (-0.75 <= Chronos < -0.35 vs > -0.20)
     - Regime C: Full Spectrum (ALL genes, cutoff Chronos < -0.50; zero exclusions!)
     - Regime D: Discordant / Suboptimal 4-Guide Libraries (2 standard + 2 alternative-exon /
       NMD-escape / disordered-inframe guides per gene, 250x draws)
  3. Regime E: 30 REAL Single-Cell-Line Commercial 4-Guide Screens (15 KY + 15 Avana)!
     - Zero synthetic library draws: evaluates strictly unseen-gene OOF Ê_ig weights on
       30 real individual DepMap cell lines across ~2,500-3,100 genes per line on BOTH
       Borderline (-0.75..-0.35 vs >-0.20) and Full-Spectrum (<-0.50) dependencies!
     - Paired Wilcoxon signed-rank tests + 2,000x bootstrap 95% CIs across the 30 cell lines,
       with global Benjamini-Hochberg FDR and Holm-Bonferroni multiple-testing correction!

Run with:
    conda run --no-capture-output -n crispr_score python "Q1 Direction/phase8_redesigned_phase5_rescue.py"
"""

from __future__ import annotations

import json
import os
import pickle
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path("/media/sifu/New Volume/projects/KY")
DOWNLOADS = Path("/home/sifu/Downloads")
Q1_DIR = ROOT / "Q1 Direction"
DATA_DIR = Q1_DIR / "data"
MODEL_DIR = Q1_DIR / "models"
RES_DIR = Q1_DIR / "results"
AUDIT_DIR = Q1_DIR / "audits"

sys.path.insert(0, str(Q1_DIR))
from phase8_hardened_core_and_tiers import bh_fdr, holm_bonferroni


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


def recall_at_fdr(y_true: np.ndarray, scores: np.ndarray, fdr_alpha: float = 0.05) -> float:
    order = np.argsort(-scores)
    y_ord = y_true[order]
    tp = np.cumsum(y_ord == 1)
    fp = np.cumsum(y_ord == 0)
    fdr = fp / np.maximum(1, tp + fp)
    valid = np.flatnonzero(fdr <= fdr_alpha)
    if len(valid) == 0 or y_true.sum() == 0:
        return 0.0
    return float(tp[valid[-1]] / y_true.sum())


def compute_estimators_df(sub_df: pd.DataFrame, z_col: str, weight_cols: dict[str, str], lam: float = 0.35) -> pd.DataFrame:
    """Fast vectorized groupby aggregation for gene-level dependency estimators."""
    df = sub_df.copy()
    df["_zdep"] = -pd.to_numeric(df[z_col], errors="coerce")
    df = df[df["_zdep"].notna()]
    g = df.groupby("ensembl_gene_id", sort=False)

    out = pd.DataFrame(index=g.size().index)
    out["Unweighted_Mean"] = g["_zdep"].mean()
    out["Unweighted_Median"] = g["_zdep"].median()
    # Second-best guide (RRA-like robust statistic)
    out["Second_Best_Guide_RRA"] = g["_zdep"].apply(
        lambda s: float(np.sort(s.to_numpy())[-2]) if len(s) >= 2 else float(s.iloc[0])
    )
    for est_name, wcol in weight_cols.items():
        w = pd.to_numeric(df[wcol], errors="coerce").fillna(0.5).to_numpy(dtype=float)
        z = df["_zdep"].to_numpy(dtype=float)
        tmp = pd.DataFrame({"gid": df["ensembl_gene_id"].to_numpy(), "wz": w * z, "w2": w * w})
        agg = tmp.groupby("gid", sort=False).sum()
        out[est_name] = agg["wz"] / (agg["w2"] + lam)
    return out


def paired_boot_and_wilcoxon(a: np.ndarray, b: np.ndarray, n_boot: int = 2000) -> dict[str, float]:
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    ok = np.isfinite(diff)
    diff = diff[ok]
    n = len(diff)
    if n < 3:
        return {"n": n, "delta_mean": float(np.mean(diff)) if n else np.nan, "ci95_lo": np.nan, "ci95_hi": np.nan, "wilcoxon_p": np.nan, "boot_p": np.nan}
    w_p = float(wilcoxon(diff, alternative="two-sided", zero_method="wilcox").pvalue) if not np.all(diff == 0) else 1.0
    rng = np.random.default_rng(42)
    b_means = diff[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
    ci_lo, ci_hi = np.percentile(b_means, [2.5, 97.5])
    bp = max(float(2.0 * min(np.mean(b_means <= 0.0), np.mean(b_means >= 0.0))), 1.0 / (n_boot + 1))
    return {
        "n": int(n),
        "mean_a": float(np.mean(np.asarray(a, dtype=float)[ok])),
        "mean_b": float(np.mean(np.asarray(b, dtype=float)[ok])),
        "delta_mean": float(np.mean(diff)),
        "ci95_lo": float(ci_lo),
        "ci95_hi": float(ci_hi),
        "win_pct": float(100.0 * np.mean(diff > 1e-12)),
        "wilcoxon_p": w_p,
        "boot_p": bp,
    }


def evaluate_real_single_cell_lines(
    lib_name: str,
    oof_csv: Path,
    lfc_csv: Path,
    ssm: pd.DataFrame,
    gene_effect: pd.DataFrame,
    model_meta: pd.DataFrame,
    n_lines: int = 15,
) -> tuple[list[dict], list[dict]]:
    """Evaluate strictly unseen-gene OOF calibrated Ê_ig on 15 REAL individual DepMap cell lines!"""
    print(f"\n=== Regime E [{lib_name}]: Evaluating {n_lines} REAL Single-Cell-Line 4-Guide Screens ===", flush=True)
    oof = pd.read_csv(oof_csv, low_memory=False)
    oof = oof[oof["3_OOF_ME_XGBoost_26feat"].notna() & oof["rs3_seq_target_matched"].notna()].copy()

    # Fit strictly 5-fold gene-grouped OOF isotonic calibrators on oof itself (zero leakage!)
    # Normalize ko_penetrance_raw by fold-internal 95th percentile so only top 5% reaches ceiling 1.0
    gkf = GroupKFold(n_splits=5)
    raw_y = oof["ko_penetrance_raw"].to_numpy(dtype=float)
    g_ids = oof["ensembl_gene_id"].astype(str).to_numpy()
    for col_in, col_out in [
        ("3_OOF_ME_XGBoost_26feat", "w_q1_me"),
        ("2_Plain_XGB_GeneConstW_26feat", "w_q1_plain"),
        ("rs3_seq_target_matched", "w_rs3"),
    ]:
        raw = oof[col_in].to_numpy(dtype=float)
        cal_out = np.empty(len(oof), dtype=float)
        for tr_i, va_i in gkf.split(raw, raw_y, g_ids):
            q95_tr = float(np.nanpercentile(raw_y[tr_i], 95))
            y_prob_tr = np.clip(raw_y[tr_i] / max(q95_tr, 1e-6), 0.0, 1.0)
            iso = IsotonicRegression(y_min=0.05, y_max=1.0, out_of_bounds="clip")
            iso.fit(raw[tr_i], y_prob_tr)
            cal_out[va_i] = iso.predict(raw[va_i])
        oof[col_out] = cal_out

    # Select 15 diverse passing cell lines across distinct lineages present in both LFC and GeneEffect
    sub_ssm = ssm[
        (ssm["Library"].astype(str).str.lower() == lib_name.lower())
        & (ssm["PassesQC"].astype(str).str.lower().isin({"true", "1", "yes"}))
    ].copy()
    hdr = pd.read_csv(lfc_csv, nrows=0, index_col=0).columns.tolist()
    hdr_set = set(hdr)
    sub_ssm = sub_ssm[sub_ssm["SequenceID"].isin(hdr_set) & sub_ssm["ModelID"].isin(gene_effect.index)].drop_duplicates("ModelID")
    sub_ssm = sub_ssm.merge(model_meta[["ModelID", "OncotreeLineage"]], on="ModelID", how="left")
    sub_ssm["OncotreeLineage"] = sub_ssm["OncotreeLineage"].fillna("Unknown")

    # Pick 1 representative cell line per lineage (deterministic alphabetical sort) up to n_lines
    picked_rows = []
    for lin, grp in sub_ssm.sort_values(["OncotreeLineage", "ModelID"]).groupby("OncotreeLineage", sort=True):
        picked_rows.append(grp.iloc[0])
        if len(picked_rows) >= n_lines:
            break
    picked_df = pd.DataFrame(picked_rows)
    seq_ids = picked_df["SequenceID"].tolist()
    seq_to_mid = dict(zip(picked_df["SequenceID"], picked_df["ModelID"]))
    mid_to_lin = dict(zip(picked_df["ModelID"], picked_df["OncotreeLineage"]))

    # Load ONLY those 15 sequence columns from the LFC matrix (<10 MB RAM!)
    usecols = [0] + [hdr.index(s) + 1 for s in seq_ids]
    lfc = pd.read_csv(lfc_csv, index_col=0, usecols=usecols, low_memory=False)
    lfc.index = lfc.index.astype(str)
    lfc.columns = [seq_to_mid[c] for c in lfc.columns]
    # Standardize each single-cell-line screen across all library guides (mean=0, sd=1)
    lfc = lfc.sub(lfc.mean(axis=0), axis=1).div(lfc.std(axis=0, ddof=1), axis=1)

    lfc_sub = lfc.reindex(oof["sgRNA"].astype(str).tolist())
    g_map_sym = oof.drop_duplicates("ensembl_gene_id").set_index("ensembl_gene_id")["Gene_&_entrez_id"].to_dict()
    ge_cols = set(gene_effect.columns)

    weight_cols = {
        "Q1_OOF_ME_Weighted": "w_q1_me",
        "Q1_PlainGeneConstW_Weighted": "w_q1_plain",
        "RS3_IsoCal_Weighted": "w_rs3",
    }

    per_line_rows = []
    for mid in lfc.columns:
        df_line = oof[["ensembl_gene_id", "w_q1_me", "w_q1_plain", "w_rs3"]].copy()
        df_line["z_line"] = lfc_sub[mid].to_numpy(dtype=float)
        est = compute_estimators_df(df_line, "z_line", weight_cols, lam=0.35)

        ch_series = pd.Series(
            {gid: float(gene_effect.at[mid, sym]) if sym in ge_cols else np.nan for gid, sym in g_map_sym.items()}
        ).reindex(est.index)
        ok_ch = ch_series.notna()
        est = est[ok_ch]
        ch = ch_series[ok_ch]

        # Test 2 realistic non-saturated tasks per real single cell line:
        tasks = [
            ("RealLine_Borderline_neg0.75_to_neg0.35", (ch >= -0.75) & (ch < -0.35), ch > -0.20),
            ("RealLine_FullSpectrum_Cutoff_neg0.50", ch < -0.50, ch >= -0.50),
        ]
        for task_name, pos_m, neg_m in tasks:
            eval_m = pos_m | neg_m
            y_bin = pos_m[eval_m].astype(int).to_numpy()
            y_cont = -ch[eval_m].to_numpy(dtype=float)
            if y_bin.sum() < 15 or (1 - y_bin).sum() < 15:
                continue
            for est_col in est.columns:
                sc = est.loc[eval_m, est_col].to_numpy(dtype=float)
                per_line_rows.append({
                    "library": lib_name,
                    "task": task_name,
                    "cell_line": mid,
                    "lineage": mid_to_lin.get(mid, ""),
                    "estimator": est_col,
                    "n_genes": int(len(y_bin)),
                    "n_pos": int(y_bin.sum()),
                    "roc_auc": float(roc_auc_score(y_bin, sc)),
                    "pr_auc": float(average_precision_score(y_bin, sc)),
                    "recall_at_5pct_fdr": recall_at_fdr(y_bin, sc, 0.05),
                    "spearman_vs_chronos": float(spearmanr(y_cont, sc).statistic),
                })

    print(f"  Completed {len(lfc.columns)} real {lib_name} cell lines ({len(per_line_rows)} evaluation rows)", flush=True)
    return per_line_rows, []


def main() -> None:
    RES_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Fit strictly zero-leakage OOF Muñoz-blocked isotonic calibrators (#3)
    # Normalize ko_penetrance_raw by training 95th percentile (q95 ~ 3.17) to avoid 82% ceiling collapse!
    cal_tbl = pd.read_csv(DATA_DIR / "phase8_munoz_blocked_oof_calibration_table.csv")
    mz = pd.read_csv(RES_DIR / "phase8_munoz_hardened_predictions.csv", low_memory=False)
    mz_genes = set(mz["ensembl_gene_id"].dropna().astype(str))
    ky_cal = pd.read_csv(DATA_DIR / "KY_q1_modeling_table.csv", usecols=["ensembl_gene_id", "ko_eligible_train", "ko_penetrance_raw", "rs3_seq_target_matched"], low_memory=False)
    av_cal = pd.read_csv(DATA_DIR / "Avana_q1_modeling_table.csv", usecols=["ensembl_gene_id", "ko_eligible_train", "ko_penetrance_raw", "rs3_seq_target_matched"], low_memory=False)
    pool_cal = pd.concat([
        ky_cal[(ky_cal["ko_eligible_train"] == True) & (~ky_cal["ensembl_gene_id"].astype(str).isin(mz_genes))],
        av_cal[(av_cal["ko_eligible_train"] == True) & (~av_cal["ensembl_gene_id"].astype(str).isin(mz_genes))],
    ], ignore_index=True)
    assert len(pool_cal) == len(cal_tbl), f"Calibration pool length mismatch: {len(pool_cal)} vs {len(cal_tbl)}"
    assert (pool_cal["ensembl_gene_id"].astype(str).to_numpy() == cal_tbl["ensembl_gene_id"].astype(str).to_numpy()).all(), "Calibration gene alignment mismatch"
    assert np.allclose(pool_cal["ko_penetrance_raw"].to_numpy(dtype=float), cal_tbl["ko_penetrance_raw"].to_numpy(dtype=float), equal_nan=True), "Calibration target alignment mismatch"

    raw_y_cal = cal_tbl["ko_penetrance_raw"].to_numpy(dtype=float)
    q95_cal = float(np.nanpercentile(raw_y_cal, 95))
    y_cal = np.clip(raw_y_cal / max(q95_cal, 1e-6), 0.0, 1.0)
    iso_me_clean = IsotonicRegression(y_min=0.05, y_max=1.0, out_of_bounds="clip").fit(
        cal_tbl["oof_pred_oof_me_xgb"].to_numpy(dtype=float), y_cal
    )
    iso_plain_clean = IsotonicRegression(y_min=0.05, y_max=1.0, out_of_bounds="clip").fit(
        cal_tbl["oof_pred_plain_geneconstw"].to_numpy(dtype=float), y_cal
    )
    ok_rs3_cal = pool_cal["rs3_seq_target_matched"].notna().to_numpy()
    iso_rs3_clean = IsotonicRegression(y_min=0.05, y_max=1.0, out_of_bounds="clip").fit(
        pool_cal.loc[ok_rs3_cal, "rs3_seq_target_matched"].to_numpy(dtype=float), y_cal[ok_rs3_cal]
    )
    print(f"Fitted q95-normalized OOF calibrators (n={len(cal_tbl):,}, q95={q95_cal:.4f}, ceiling_frac={100*np.mean(y_cal>=1.0):.1f}%)", flush=True)
    with open(MODEL_DIR / "phase8_oof_munoz_blocked_calibrators.pkl", "wb") as fh:
        pickle.dump({
            "iso_me_clean": iso_me_clean,
            "iso_plain_clean": iso_plain_clean,
            "iso_rs3_clean": iso_rs3_clean,
            "q95_scale": q95_cal,
        }, fh)

    # Load legacy predictions for exact Before/After calibrator audit!
    mz_old = pd.read_csv(RES_DIR / "munoz_q1_predictions.csv", usecols=["rs3_30mer", "pred_Q1_Portable_L1_L5"], low_memory=False).drop_duplicates("rs3_30mer")
    mz = mz.merge(mz_old, on="rs3_30mer", how="left")

    with open(MODEL_DIR / "q1_isotonic_calibrator.pkl", "rb") as fh:
        old_cal = pickle.load(fh)["calibrator"]

    common = (
        mz["3_OOF_ME_XGBoost_26feat"].notna()
        & mz["2_Plain_XGB_GeneConstW_26feat"].notna()
        & mz["rs3_seq_target_matched"].notna()
        & mz["z_dld1"].notna()
    )
    df = mz[common].copy()
    df["w_q1_me_clean"] = iso_me_clean.predict(df["3_OOF_ME_XGBoost_26feat"].to_numpy(dtype=float))
    df["w_q1_plain_clean"] = iso_plain_clean.predict(df["2_Plain_XGB_GeneConstW_26feat"].to_numpy(dtype=float))
    df["w_old_leaky_cal"] = old_cal.predict(df["pred_Q1_Portable_L1_L5"].fillna(0.0).to_numpy(dtype=float))
    # Apples-to-apples matched Muñoz-blocked isotonic calibration for RS3!
    df["w_rs3"] = iso_rs3_clean.predict(df["rs3_seq_target_matched"].to_numpy(dtype=float))

    # Mark biologically suboptimal guides for Regime D discordant library test
    df["is_suboptimal_guide"] = (
        (pd.to_numeric(df["weighted_isoform_disruption_frac"], errors="coerce") < 0.85)
        | (pd.to_numeric(df["nmd_escape_55nt_flag"], errors="coerce") >= 0.5)
        | (pd.to_numeric(df["inframe_x_disordered"], errors="coerce") > 0.15)
    )

    weight_cols = {
        "Q1_OOF_ME_CleanCal": "w_q1_me_clean",
        "Q1_PlainGeneConstW_CleanCal": "w_q1_plain_clean",
        "Old_Phase3_LeakyCal": "w_old_leaky_cal",
        "RS3_SeqTarget_Weighted": "w_rs3",
    }

    munoz_rows = []
    p5_sig_rows = []
    rng = np.random.default_rng(42)

    print("=== Regimes A-D: Muñoz Single-Line Redesign (Before/After Calibrator + Borderline + Discordant Libraries) ===", flush=True)
    for line_tag, z_col, ch_col in [("DLD1", "z_dld1", "chronos_dld1"), ("NCI-H1299", "z_h1299", "chronos_h1299"), ("RKO", "z_rko", "chronos_rko")]:
        gmeta = df.drop_duplicates("ensembl_gene_id").set_index("ensembl_gene_id")
        ch = pd.to_numeric(gmeta[ch_col], errors="coerce").dropna()

        # Define regimes: A (Extreme check), B (Borderline -0.75..-0.35 vs >-0.20), C (All genes cutoff -0.50)
        regimes = [
            ("RegimeA_Extreme_Check", ch < -0.75, ch > -0.25),
            ("RegimeB_Borderline_neg0.75_to_neg0.35", (ch >= -0.75) & (ch < -0.35), ch > -0.20),
            ("RegimeC_AllGenes_Cutoff_neg0.50", ch < -0.50, ch >= -0.50),
        ]
        est_full_all = compute_estimators_df(df, z_col, weight_cols, lam=0.35)

        for reg_name, pos_m, neg_m in regimes:
            ev_genes = ch.index[pos_m | neg_m]
            yb = pos_m.loc[ev_genes].astype(int).to_numpy()
            yc = -ch.loc[ev_genes].to_numpy(dtype=float)
            if yb.sum() < 8 or (1 - yb).sum() < 8:
                continue

            # 1) Full tiling screen
            ef = est_full_all.loc[ev_genes]
            for ecol in ef.columns:
                sc = ef[ecol].to_numpy(dtype=float)
                munoz_rows.append({
                    "regime": reg_name, "sampling": "Full_Tiling", "cell_line": line_tag, "estimator": ecol,
                    "n_genes": len(ev_genes), "n_pos": int(yb.sum()),
                    "roc_auc": float(roc_auc_score(yb, sc)), "pr_auc": float(average_precision_score(yb, sc)),
                    "recall_at_5pct_fdr": recall_at_fdr(yb, sc, 0.05), "spearman_vs_chronos": float(spearmanr(yc, sc).statistic),
                })

            # 2) 250x Simulated 4-Guide/Gene random draws (with paired stats across 250 draws!)
            sdf = df[df["ensembl_gene_id"].isin(ev_genes)].reset_index(drop=True)
            g_idx = sdf.groupby("ensembl_gene_id").indices
            v_genes = [g for g in ev_genes if g in g_idx and len(g_idx[g]) >= 4]
            yb_s = pos_m.loc[v_genes].astype(int).to_numpy()
            yc_s = -ch.loc[v_genes].to_numpy(dtype=float)

            draw_res = {c: {"roc": [], "pr": [], "rec5": [], "rho": []} for c in ef.columns}
            for _ in range(250):
                picks = np.concatenate([rng.choice(g_idx[g], size=4, replace=False) for g in v_genes])
                es = compute_estimators_df(sdf.iloc[picks], z_col, weight_cols, lam=0.35).loc[v_genes]
                for ecol in es.columns:
                    sc = es[ecol].to_numpy(dtype=float)
                    draw_res[ecol]["roc"].append(float(roc_auc_score(yb_s, sc)))
                    draw_res[ecol]["pr"].append(float(average_precision_score(yb_s, sc)))
                    draw_res[ecol]["rec5"].append(recall_at_fdr(yb_s, sc, 0.05))
                    draw_res[ecol]["rho"].append(float(spearmanr(yc_s, sc).statistic))

            for ecol, md in draw_res.items():
                munoz_rows.append({
                    "regime": reg_name, "sampling": "Sim4Guides_250x", "cell_line": line_tag, "estimator": ecol,
                    "n_genes": len(v_genes), "n_pos": int(yb_s.sum()),
                    "roc_auc": float(np.mean(md["roc"])), "pr_auc": float(np.mean(md["pr"])),
                    "recall_at_5pct_fdr": float(np.mean(md["rec5"])), "spearman_vs_chronos": float(np.mean(md["rho"])),
                })

            for comp in ["Unweighted_Mean", "Unweighted_Median", "Second_Best_Guide_RRA", "RS3_SeqTarget_Weighted", "Old_Phase3_LeakyCal"]:
                for m_key in ["roc", "pr", "rec5"]:
                    ps = paired_boot_and_wilcoxon(draw_res["Q1_OOF_ME_CleanCal"][m_key], draw_res[comp][m_key])
                    p5_sig_rows.append({"benchmark": f"Munoz_{reg_name}_{line_tag}", "metric": m_key, "comparison": f"Q1_OOF_ME_CleanCal_vs_{comp}", **ps})

        # Regime D: Discordant / Suboptimal 4-Guide Libraries (2 standard + 2 suboptimal guides per gene, All genes cutoff -0.50)
        pos_d = ch < -0.50
        ev_d = ch.index
        sdf_d = df[df["ensembl_gene_id"].isin(ev_d)].reset_index(drop=True)
        good_idx, bad_idx = {}, {}
        for g, idx in sdf_d.groupby("ensembl_gene_id").indices.items():
            sub_flags = sdf_d["is_suboptimal_guide"].to_numpy()[idx]
            gi, bi = idx[~sub_flags], idx[sub_flags]
            if len(gi) >= 2 and len(bi) >= 2:
                good_idx[g], bad_idx[g] = gi, bi
        v_disc = [g for g in ev_d if g in good_idx]
        if len(v_disc) >= 25:
            yb_d = pos_d.loc[v_disc].astype(int).to_numpy()
            yc_d = -ch.loc[v_disc].to_numpy(dtype=float)
            disc_res = {c: {"roc": [], "pr": [], "rec5": [], "rho": []} for c in est_full_all.columns}
            for _ in range(250):
                picks = np.concatenate([
                    np.concatenate([rng.choice(good_idx[g], size=2, replace=False), rng.choice(bad_idx[g], size=2, replace=False)])
                    for g in v_disc
                ])
                es = compute_estimators_df(sdf_d.iloc[picks], z_col, weight_cols, lam=0.35).loc[v_disc]
                for ecol in es.columns:
                    sc = es[ecol].to_numpy(dtype=float)
                    disc_res[ecol]["roc"].append(float(roc_auc_score(yb_d, sc)))
                    disc_res[ecol]["pr"].append(float(average_precision_score(yb_d, sc)))
                    disc_res[ecol]["rec5"].append(recall_at_fdr(yb_d, sc, 0.05))
                    disc_res[ecol]["rho"].append(float(spearmanr(yc_d, sc).statistic))
            for ecol, md in disc_res.items():
                munoz_rows.append({
                    "regime": "RegimeD_Discordant_2Good_2Subopt", "sampling": "Sim4Guides_250x", "cell_line": line_tag, "estimator": ecol,
                    "n_genes": len(v_disc), "n_pos": int(yb_d.sum()),
                    "roc_auc": float(np.mean(md["roc"])), "pr_auc": float(np.mean(md["pr"])),
                    "recall_at_5pct_fdr": float(np.mean(md["rec5"])), "spearman_vs_chronos": float(np.mean(md["rho"])),
                })
            for comp in ["Unweighted_Mean", "Unweighted_Median", "Second_Best_Guide_RRA", "RS3_SeqTarget_Weighted"]:
                for m_key in ["roc", "pr", "rec5"]:
                    ps = paired_boot_and_wilcoxon(disc_res["Q1_OOF_ME_CleanCal"][m_key], disc_res[comp][m_key])
                    p5_sig_rows.append({"benchmark": f"Munoz_RegimeD_Discordant_{line_tag}", "metric": m_key, "comparison": f"Q1_OOF_ME_CleanCal_vs_{comp}", **ps})

    # =========================================================================
    # REGIME E: 30 REAL INDIVIDUAL DEPMAP CANCER CELL LINES (15 KY + 15 Avana)!
    # =========================================================================
    ssm = pd.read_csv(ROOT / "ScreenSequenceMap.csv", low_memory=False)
    ge = pd.read_csv(ROOT / "CRISPRGeneEffect.csv", index_col=0, low_memory=False)
    mod_p = DOWNLOADS / "Model.csv" if (DOWNLOADS / "Model.csv").is_file() else ROOT / "Model.csv"
    mod_meta = pd.read_csv(mod_p, usecols=["ModelID", "OncotreeLineage"], low_memory=False)

    real_rows_ky, _ = evaluate_real_single_cell_lines(
        "KY", DATA_DIR / "phase8_oof_Avana_to_KY.csv", ROOT / "KYLogfoldChange.csv", ssm, ge, mod_meta, n_lines=15
    )
    real_rows_av, _ = evaluate_real_single_cell_lines(
        "Avana", DATA_DIR / "phase8_oof_KY_to_Avana.csv", DOWNLOADS / "AvanaLogfoldChange.csv", ssm, ge, mod_meta, n_lines=15
    )
    real_df = pd.DataFrame(real_rows_ky + real_rows_av)

    # Paired Wilcoxon & 2,000x bootstrap across the 30 REAL independent cell lines!
    for task_name in real_df["task"].unique():
        for scope_lbl, sub_t in [
            (f"All30RealLines_{task_name}", real_df[real_df["task"] == task_name]),
            (f"KY15RealLines_{task_name}", real_df[(real_df["task"] == task_name) & (real_df["library"] == "KY")]),
            (f"Avana15RealLines_{task_name}", real_df[(real_df["task"] == task_name) & (real_df["library"] == "Avana")]),
        ]:
            piv = {}
            for m_key in ["roc_auc", "pr_auc", "recall_at_5pct_fdr", "spearman_vs_chronos"]:
                piv[m_key] = sub_t.pivot(index=["library", "cell_line"], columns="estimator", values=m_key)
                for head_est in ["Q1_OOF_ME_Weighted", "Q1_PlainGeneConstW_Weighted"]:
                    for comp in ["Unweighted_Mean", "Unweighted_Median", "Second_Best_Guide_RRA", "RS3_IsoCal_Weighted"]:
                        ps = paired_boot_and_wilcoxon(piv[m_key][head_est].to_numpy(), piv[m_key][comp].to_numpy())
                        p5_sig_rows.append({"benchmark": scope_lbl, "metric": m_key, "comparison": f"{head_est}_vs_{comp}", **ps})

    # Comprehensive BH-FDR & Holm-Bonferroni correction across ALL Phase 5 tests (#7)!
    p5_sig_df = pd.DataFrame(p5_sig_rows)
    p5_sig_df["wilcoxon_fdr_q"] = bh_fdr(p5_sig_df["wilcoxon_p"].to_numpy(dtype=float))
    p5_sig_df["wilcoxon_holm_p"] = holm_bonferroni(p5_sig_df["wilcoxon_p"].to_numpy(dtype=float))
    p5_sig_df["boot_fdr_q"] = bh_fdr(p5_sig_df["boot_p"].to_numpy(dtype=float))

    munoz_df = pd.DataFrame(munoz_rows)
    atomic_csv(munoz_df, RES_DIR / "phase8_phase5_munoz_redesigned.csv")
    atomic_csv(real_df, RES_DIR / "phase8_phase5_real30_celllines.csv")
    atomic_csv(p5_sig_df, RES_DIR / "phase8_phase5_significance_fdr_holm.csv")

    print("\n=== Phase 8B Muñoz Summary (Averaged across DLD1, NCI-H1299, RKO) ===", flush=True)
    print(munoz_df.groupby(["regime", "sampling", "estimator"])[["roc_auc", "pr_auc", "recall_at_5pct_fdr", "spearman_vs_chronos"]].mean().round(4).to_string())
    print("\n=== Phase 8B Real 30 Individual Cell Lines Summary (15 KY + 15 Avana) ===", flush=True)
    print(real_df.groupby(["library", "task", "estimator"])[["roc_auc", "pr_auc", "recall_at_5pct_fdr", "spearman_vs_chronos"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
