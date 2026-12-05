#!/usr/bin/env python3
"""
Phase 9: Exact TreeSHAP Mechanistic Interpretability & Publication-Ready Figures.

Generates:
  1. results/phase9_treeshap_feature_summary.csv (exact TreeSHAP + layer shares on DeWeirdt 2022)
  2. results/phase9_treeshap_top_interactions.csv (exact TreeSHAP pairwise interactions)
  3. figures/Fig1_Tier1_DeWeirdt_and_Gate3_Ablation.{png,pdf}
  4. figures/Fig2_Layer3_TreeSHAP_Mechanistic.{png,pdf}
  5. figures/Fig3_Isoform_Stratification_and_Layer4_Dissociation.{png,pdf}
  6. figures/Fig4_Tier3_Asymmetry_Downsampling_and_Variance.{png,pdf}
  7. figures/Fig5_Phase5_30CellLines_and_RegimeD.{png,pdf}

Run:
  conda run --no-capture-output -n crispr_score python "Q1 Direction/phase9_shap_figures_and_package.py"
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import spearmanr

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from phase6_merf_and_l4_refinement import (
    CLEAN_26, L1_CLEAN, L2_CLEAN, L3_CLEAN, L4_CLEAN, L5_CLEAN, prepare_external_datasets,
)
from phase7_vbc_rs3_statistical_benchmark import attach_vbc, extract_vbc_lookup

Q1_DIR = Path(__file__).resolve().parent
RES_DIR = Q1_DIR / "results"
MODEL_DIR = Q1_DIR / "models"
FIG_DIR = Q1_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

LAYER_MAP = {}
for f in L1_CLEAN:
    LAYER_MAP[f] = "L1: Sequence & Cleavage"
for f in L2_CLEAN:
    LAYER_MAP[f] = "L2: DNA Repair (inDelphi)"
for f in L3_CLEAN:
    LAYER_MAP[f] = "L3: 3D Protein × Repair"
for f in L4_CLEAN:
    LAYER_MAP[f] = "L4: Isoform & NMD"
for f in L5_CLEAN:
    LAYER_MAP[f] = "L5: Gene Context"

LAYER_COLORS = {
    "L1: Sequence & Cleavage": "#2B6CB0",
    "L2: DNA Repair (inDelphi)": "#319795",
    "L3: 3D Protein × Repair": "#D95F02",
    "L4: Isoform & NMD": "#7570B3",
    "L5: Gene Context": "#718096",
}

PRETTY_NAMES = {
    "rs3_seq_matched": "RS3 Sequence Score (tracr-matched)",
    "MHless_fraction": "MH-less Deletion Fraction",
    "frameshift_frequency": "inDelphi Frameshift Frequency",
    "in_frame_deletion_fraction": "In-Frame Deletion Fraction",
    "insertion_1bp_fraction": "1-bp Insertion Fraction",
    "plddt_at_cut": "AlphaFold2 pLDDT at Cut Site",
    "pfam_domain_binary": "Annotated Protein Domain (Pfam)",
    "conservation_score": "Evolutionary Conservation (phastCons100way)",
    "inframe_x_plddt": "In-Frame × AlphaFold pLDDT",
    "inframe_x_disordered": "In-Frame × Local Disorder (1−pLDDT/100)",
    "inframe_x_conservation": "In-Frame × Conservation",
    "inframe_x_pfam": "In-Frame × Protein Domain",
    "tsl1_cds_disruption_fraction": "TSL1 Isoform CDS Disruption",
    "weighted_isoform_disruption_frac": "TPM-Weighted Isoform Disruption",
    "min_lineage_isoform_disruption": "Min-Lineage Isoform Disruption",
    "n_tsl1_isoforms_log": "Log TSL1 Coding Isoform Count",
    "cds_5prime_fraction": "Relative 5' CDS Position",
    "cds_3prime_tail_risk": "3' C-Terminal Tail Risk",
    "nmd_escape_55nt_flag": "55-nt Last-Exon NMD Escape Flag",
    "alt_atg_reinitiation_risk": "Alternative ATG Re-initiation Risk",
    "frameshift_x_nmd_competent": "Frameshift × NMD-Competent Region",
    "loeuf": "gnomAD v4.1 LOEUF Constraint",
    "protein_complex_membership": "Reactome Protein Complex Membership",
    "ppi_core_number": "BioGRID PPI k-Core Number",
    "max_paralog_identity": "Max Paralog Sequence Identity",
    "paralog_buffer_mean": "Mean Paralog Buffer Score",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIG_DIR / stem}.{{png,pdf}}", flush=True)


def compute_exact_treeshap() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray]:
    print("=== Computing Exact TreeSHAP on Tier 1 DeWeirdt 2022 (Hsu2013 & Chen2013) ===", flush=True)
    tl_feat, _ = prepare_external_datasets()
    map_23, map_e20, map_20 = extract_vbc_lookup(set(), set())
    tl_feat = attach_vbc(tl_feat, map_23, map_e20, map_20)

    common = (
        (~tl_feat["in_rs3_train_spacer"])
        & (tl_feat["Category"] == "Essential")
        & tl_feat["Hsu_2013_lfc"].notna()
        & tl_feat["RS3 Sequence (Hsu2013 tracr) + Target Score"].notna()
        & tl_feat["vbc_score_official"].notna()
        & tl_feat["Rule Set 2 score"].notna()
    )
    dw_ess = tl_feat[common].copy()
    print(f"DeWeirdt 2022 Common-VBC Essential guides: {len(dw_ess):,} across {dw_ess['ensembl_gene_id'].nunique()} genes", flush=True)

    booster = xgb.Booster()
    booster.load_model(str(MODEL_DIR / "phase8_oof_me_xgboost_26feat.json"))

    rows = []
    hsu_shap = None
    hsu_X = None
    for tracr_label, rs3_seq_col in [
        ("DeWeirdt2022_Hsu2013", "RS3 Sequence Score (Hsu2013 tracr)"),
        ("DeWeirdt2022_Chen2013", "RS3 Sequence Score (Chen2013 tracr)"),
    ]:
        X_df = pd.DataFrame({f: pd.to_numeric(dw_ess[f], errors="coerce") for f in CLEAN_26})
        X_df["rs3_seq_matched"] = pd.to_numeric(dw_ess[rs3_seq_col], errors="coerce")
        dmat = xgb.DMatrix(X_df, feature_names=CLEAN_26)
        contribs = booster.predict(dmat, pred_contribs=True)  # (N, 27); last col = bias
        shap_vals = contribs[:, :-1]
        if tracr_label == "DeWeirdt2022_Hsu2013":
            hsu_shap = shap_vals
            hsu_X = X_df.copy()

        mean_abs = np.mean(np.abs(shap_vals), axis=0)
        total_abs = float(np.sum(mean_abs))
        for j, feat in enumerate(CLEAN_26):
            xv = X_df[feat].to_numpy(dtype=float)
            sv = shap_vals[:, j]
            mask = np.isfinite(xv) & np.isfinite(sv)
            r_val = float(spearmanr(xv[mask], sv[mask]).statistic) if np.std(xv[mask]) > 0 and np.std(sv[mask]) > 0 else 0.0
            rows.append({
                "screen": tracr_label,
                "feature": feat,
                "pretty_name": PRETTY_NAMES[feat],
                "layer": LAYER_MAP[feat],
                "mean_abs_shap": float(mean_abs[j]),
                "share_of_total_pct": float(100.0 * mean_abs[j] / total_abs),
                "spearman_feat_vs_shap": r_val,
                "std_shap": float(np.std(sv)),
            })

    shap_df = pd.DataFrame(rows)
    shap_df.to_csv(RES_DIR / "phase9_treeshap_feature_summary.csv", index=False)

    # Exact TreeSHAP pairwise interactions on stratified 4,000-guide subsample of DeWeirdt Hsu2013
    rng = np.random.default_rng(42)
    idx_sub = rng.choice(len(hsu_X), size=min(4000, len(hsu_X)), replace=False)
    d_sub = xgb.DMatrix(hsu_X.iloc[idx_sub], feature_names=CLEAN_26)
    inter = booster.predict(d_sub, pred_interactions=True)[:, :-1, :-1]  # (N_sub, 26, 26)
    inter_rows = []
    for i in range(len(CLEAN_26)):
        for j in range(i + 1, len(CLEAN_26)):
            mag = float(np.mean(np.abs(2.0 * inter[:, i, j])))
            inter_rows.append({
                "feature_a": CLEAN_26[i],
                "layer_a": LAYER_MAP[CLEAN_26[i]],
                "feature_b": CLEAN_26[j],
                "layer_b": LAYER_MAP[CLEAN_26[j]],
                "mean_abs_interaction": mag,
            })
    inter_df = pd.DataFrame(inter_rows).sort_values("mean_abs_interaction", ascending=False).reset_index(drop=True)
    inter_df.to_csv(RES_DIR / "phase9_treeshap_top_interactions.csv", index=False)

    print("Top 12 TreeSHAP features (DeWeirdt Hsu2013):", flush=True)
    hsu_sum = shap_df[shap_df["screen"] == "DeWeirdt2022_Hsu2013"].sort_values("mean_abs_shap", ascending=False)
    print(hsu_sum[["feature", "layer", "mean_abs_shap", "share_of_total_pct", "spearman_feat_vs_shap"]].head(12).to_string(index=False), flush=True)
    print("\nLayer-level |SHAP| share (DeWeirdt Hsu2013):", flush=True)
    print(hsu_sum.groupby("layer")["share_of_total_pct"].sum().sort_values(ascending=False).to_string(), flush=True)
    print("\nTop 8 Pairwise TreeSHAP Interactions (DeWeirdt Hsu2013):", flush=True)
    print(inter_df.head(8).to_string(index=False), flush=True)
    return shap_df, inter_df, hsu_X, hsu_shap


def make_fig1() -> None:
    t12 = pd.read_csv(RES_DIR / "phase8_tiers12_external_unified.csv")
    sig = pd.read_csv(RES_DIR / "phase8_all_significance_tests_fdr_holm.csv")
    ab = pd.read_csv(RES_DIR / "phase8_gate3_layer_ablation_cis.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.3), gridspec_kw={"width_ratios": [1.05, 1.25]})

    # Panel A: Tier 1 DeWeirdt 2022 across 3 tracrRNAs
    screens = ["DeWeirdt2022_Hsu2013", "DeWeirdt2022_Chen2013", "DeWeirdt2022_DeWeirdt2020"]
    s_labels = ["Hsu2013\n(201 unseen genes)", "Chen2013\n(201 unseen genes)", "DeWeirdt2020\n(201 unseen genes)"]
    models = [
        ("3_OOF_ME_XGBoost_26feat", "StructKO (26 feat)", "#D95F02"),
        ("Official_RS3_SeqTarget", "Official RS3 Seq+Target", "#2B6CB0"),
        ("Official_VBC_Score", "Official VBC-Score", "#319795"),
        ("Official_RS3_SeqOnly", "RS3 Sequence-Only", "#A0AEC0"),
    ]
    x = np.arange(len(screens))
    w = 0.19
    for k, (mcol, lbl, col) in enumerate(models):
        vals = [float(t12[(t12["screen"] == sc) & (t12["model"] == mcol)]["within_gene_spearman_mean"].iloc[0]) for sc in screens]
        bars = ax1.bar(x + (k - 1.5) * w, vals, width=w, label=lbl, color=col, edgecolor="white", linewidth=0.6)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold" if k == 0 else "normal")

    for i, sc in enumerate(screens):
        srow = sig[(sig["screen"] == sc) & (sig["comparison"] == "3_OOF_ME_XGBoost_26feat_vs_Official_RS3_SeqTarget")].iloc[0]
        drho = float(srow["delta_mean_rho"])
        hp = float(srow["wilcoxon_holm_p"])
        hp_str = f"{hp:.1e}".replace("e-0", "e-")
        txt = f"{drho:+.3f}\nHolm p={hp_str}"
        ytop = float(t12[(t12["screen"] == sc) & (t12["model"] == "3_OOF_ME_XGBoost_26feat")]["within_gene_spearman_mean"].iloc[0])
        ax1.text(x[i] - 0.5 * w, ytop + 0.048, txt, ha="center", va="bottom", fontsize=7.6, color="#9C4221", fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(s_labels)
    ax1.set_ylim(0, 0.74)
    ax1.set_ylabel("Mean Within-Gene Spearman ρ")
    ax1.set_title("A. Tier 1 External Benchmark (DeWeirdt 2022, 45,668 Guides)")
    ax1.legend(frameon=False, loc="upper right", fontsize=8.0)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: Gate-3 Progressive Layer Ablation CIs across 7 Benchmarks
    benches = [
        ("DeWeirdt2022_Hsu2013", "DeWeirdt Hsu2013", False),
        ("DeWeirdt2022_Chen2013", "DeWeirdt Chen2013", False),
        ("DeWeirdt2022_DeWeirdt2020", "DeWeirdt 2020", False),
        ("Munoz_All96_DepMatched_CommonVBC", "Muñoz (All 96)", False),
        ("Munoz_26_RS3_Unseen_CommonVBC", "Muñoz (26 Unseen)", False),
        ("InternalCV_Avana_to_KY_ALL", "Tier 3 Avana → KY", True),
        ("InternalCV_KY_to_Avana_ALL", "Tier 3 KY → Avana", True),
    ]
    steps = [
        ("L1_Cleavage_to_L1_L2_Repair", "Abl_L1_to_Abl_L1_L2", "+Layer 2 (Repair)", "#319795", -0.24),
        ("L1_L2_Repair_to_L1_L3_3DStructure", "Abl_L1_L2_to_Abl_L1_L3", "+Layer 3 (AlphaFold 3D×Repair)", "#D95F02", -0.08),
        ("L1_L3_3DStructure_to_L1_L4_IsoformNMD", "Abl_L1_L3_to_Abl_L1_L4", "+Layer 4 (Isoform/NMD)", "#7570B3", 0.08),
        ("L1_L4_IsoformNMD_to_L1_L5_Dosage", "Abl_L1_L4_to_Abl_L1_L5", "+Layer 5 (Gene Context)", "#718096", 0.24),
    ]
    y_pos = np.arange(len(benches))
    ax2.axvline(0.0, color="#2D3748", linewidth=1.0, linestyle="--")
    for st_ext, st_cv, st_lbl, col, dy in steps:
        d_vals, lo_err, hi_err = [], [], []
        for bk, _, is_cv in benches:
            st_key = st_cv if is_cv else st_ext
            row = ab[(ab["benchmark"] == bk) & (ab["step"] == st_key)].iloc[0]
            dv = float(row["delta_mean_rho"])
            d_vals.append(dv)
            lo_err.append(max(0.0, dv - float(row["boot_ci95_lo"])))
            hi_err.append(max(0.0, float(row["boot_ci95_hi"]) - dv))
        ax2.errorbar(
            d_vals, y_pos + dy, xerr=[lo_err, hi_err], fmt="o", color=col,
            markersize=5.2, elinewidth=1.4, capsize=2.5, label=st_lbl
        )
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([lbl for _, lbl, _ in benches])
    ax2.invert_yaxis()
    ax2.set_xlabel("Incremental Within-Gene Δρ (with 95% Bootstrap CI)")
    ax2.set_title("B. Gate-3 Progressive Layer Ablation Across All 7 Benchmarks")
    ax2.legend(frameon=False, loc="lower right", fontsize=8.0)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)

    fig.tight_layout()
    save_fig(fig, "Fig1_Tier1_DeWeirdt_and_Gate3_Ablation")


def make_fig2(shap_df: pd.DataFrame, hsu_X: pd.DataFrame, hsu_shap: np.ndarray) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.5), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Panel A: Top 15 features exact TreeSHAP + layer share legend
    hsu = shap_df[shap_df["screen"] == "DeWeirdt2022_Hsu2013"].sort_values("mean_abs_shap", ascending=False).head(15).copy()
    hsu = hsu.iloc[::-1]
    colors = [LAYER_COLORS[ly] for ly in hsu["layer"]]
    bars = ax1.barh(hsu["pretty_name"], hsu["mean_abs_shap"], color=colors, edgecolor="white", linewidth=0.5)
    for b, pct in zip(bars, hsu["share_of_total_pct"]):
        ax1.text(b.get_width() + 0.005, b.get_y() + b.get_height() / 2, f"{pct:.1f}%", va="center", ha="left", fontsize=7.8)
    ax1.set_xlabel("Mean |TreeSHAP| Attribution (Standardized KO Penetrance)")
    ax1.set_title("A. Exact TreeSHAP Feature Importance (DeWeirdt Hsu2013)")
    ax1.set_xlim(0, float(hsu["mean_abs_shap"].max()) * 1.18)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)

    layer_shares = shap_df[shap_df["screen"] == "DeWeirdt2022_Hsu2013"].groupby("layer")["share_of_total_pct"].sum()
    handles = [
        mpatches.Patch(color=LAYER_COLORS[ly], label=f"{ly} ({layer_shares.get(ly, 0.0):.1f}%)")
        for ly in LAYER_COLORS
    ]
    ax1.legend(handles=handles, frameon=True, facecolor="white", edgecolor="#E2E8F0", loc="lower right", fontsize=7.6)

    # Panel B: Mechanistic 3D-Structure × Repair Interaction (plddt_at_cut vs Combined Layer-3 SHAP, stratified by frameshift)
    plddt = hsu_X["plddt_at_cut"].to_numpy(dtype=float)
    fs = hsu_X["frameshift_frequency"].to_numpy(dtype=float)
    l3_idx = [i for i, f in enumerate(CLEAN_26) if f in L3_CLEAN]
    l3_shap = np.sum(hsu_shap[:, l3_idx], axis=1)

    valid = np.isfinite(plddt) & np.isfinite(fs) & np.isfinite(l3_shap)
    plddt_v, fs_v, l3_v = plddt[valid], fs[valid], l3_shap[valid]

    bins = np.linspace(25, 98, 16)
    centers = 0.5 * (bins[:-1] + bins[1:])
    for lbl, mask, col in [
        ("Low Frameshift (<60%, high in-frame risk)", fs_v < 0.60, "#C53030"),
        ("Medium Frameshift (60%–75%)", (fs_v >= 0.60) & (fs_v < 0.75), "#D95F02"),
        ("High Frameshift (≥75%, NMD-dominant)", fs_v >= 0.75, "#2B6CB0"),
    ]:
        means, ses = [], []
        for b0, b1 in zip(bins[:-1], bins[1:]):
            m = mask & (plddt_v >= b0) & (plddt_v < b1)
            if m.sum() >= 25:
                means.append(float(np.mean(l3_v[m])))
                ses.append(1.96 * float(np.std(l3_v[m]) / np.sqrt(m.sum())))
            else:
                means.append(np.nan)
                ses.append(np.nan)
        means = np.array(means)
        ses = np.array(ses)
        ax2.plot(centers, means, "-o", color=col, linewidth=2.0, markersize=4.5, label=lbl)
        ax2.fill_between(centers, means - ses, means + ses, color=col, alpha=0.14)

    ax2.axvline(50.0, color="#718096", linestyle=":", linewidth=1.1)
    ax2.axvline(70.0, color="#718096", linestyle=":", linewidth=1.1)
    ax2.axhline(0.0, color="#2D3748", linestyle="--", linewidth=0.9)
    yl = ax2.get_ylim()
    ax2.text(37, yl[1] - 0.12 * (yl[1] - yl[0]), "Disordered\n(pLDDT<50)", ha="center", fontsize=7.8, color="#4A5568")
    ax2.text(84, yl[1] - 0.12 * (yl[1] - yl[0]), "Structured Core\n(pLDDT≥70)", ha="center", fontsize=7.8, color="#4A5568")
    ax2.set_xlabel("AlphaFold2 Local Structural Confidence (pLDDT at Cut Site)")
    ax2.set_ylabel("Combined Layer-3 3D×Repair TreeSHAP")
    ax2.set_title("B. Mechanistic 3D Structure × Frameshift Repair Interaction")
    ax2.legend(frameon=False, loc="lower right", fontsize=8.0)
    ax2.grid(linestyle="--", alpha=0.35)

    fig.tight_layout()
    save_fig(fig, "Fig2_Layer3_TreeSHAP_Mechanistic")


def make_fig3() -> None:
    iso = pd.read_csv(RES_DIR / "phase8c_isoform_stratification_rigorous.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0))

    screens = [
        ("DeWeirdt2022_Hsu2013", "DeWeirdt\nHsu2013\n(77 / 124)"),
        ("DeWeirdt2022_Chen2013", "DeWeirdt\nChen2013\n(77 / 124)"),
        ("DeWeirdt2022_DeWeirdt2020", "DeWeirdt\n2020\n(77 / 124)"),
        ("Munoz_All96_CommonVBC", "Muñoz\nAll 96\n(36 / 60)"),
    ]
    x = np.arange(len(screens))
    w = 0.34

    ax1.axhline(0.0, color="#2D3748", linestyle="--", linewidth=1.0)
    for k, (strat, lbl, col) in enumerate([
        ("MultiIsoform_Spliced", "Multi-Isoform Spliced Genes", "#7570B3"),
        ("Constitutive_Uniform", "Constitutive Uniform Genes", "#A0AEC0"),
    ]):
        dv, lo, hi = [], [], []
        for sc, _ in screens:
            r = iso[(iso["screen"] == sc) & (iso["stratum"] == strat) & (iso["comparison"] == "OOF_ME26_vs_RS3_SeqTarget")].iloc[0]
            v = float(r["delta_mean_rho"])
            dv.append(v)
            lo.append(max(0.0, v - float(r["boot_ci95_lo"])))
            hi.append(max(0.0, float(r["boot_ci95_hi"]) - v))
        ax1.bar(x + (k - 0.5) * w, dv, width=w, yerr=[lo, hi], capsize=3.5, color=col, edgecolor="white", label=lbl)

    ax1.set_xticks(x)
    ax1.set_xticklabels([l for _, l in screens])
    ax1.set_ylabel("Δ Mean Within-Gene ρ (StructKO − RS3 Seq+Target)")
    ax1.set_title("A. Multi-Isoform Advantage Over RS3 Seq+Target (95% CI)")
    ax1.legend(frameon=False, loc="upper right", fontsize=8.2)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    ax2.axhline(0.0, color="#2D3748", linestyle="--", linewidth=1.0)
    for k, (strat, lbl, col) in enumerate([
        ("MultiIsoform_Spliced", "Multi-Isoform Spliced Genes", "#7570B3"),
        ("Constitutive_Uniform", "Constitutive Uniform Genes", "#E53E3E"),
    ]):
        dv, lo, hi, qvals = [], [], [], []
        for sc, _ in screens:
            r = iso[(iso["screen"] == sc) & (iso["stratum"] == strat) & (iso["comparison"] == "Abl_L1_L4_vs_L1_L3")].iloc[0]
            v = float(r["delta_mean_rho"])
            dv.append(v)
            lo.append(max(0.0, v - float(r["boot_ci95_lo"])))
            hi.append(max(0.0, float(r["boot_ci95_hi"]) - v))
            qvals.append(float(r["wilcoxon_fdr_q"]))
        bars = ax2.bar(x + (k - 0.5) * w, dv, width=w, yerr=[lo, hi], capsize=3.5, color=col, edgecolor="white", label=lbl)
        for b, v, q in zip(bars, dv, qvals):
            if q < 0.05:
                star = "**" if q < 0.01 else "*"
                y_txt = v + (0.0052 if v >= 0 else -0.0052)
                ax2.text(b.get_x() + b.get_width() / 2, y_txt, f"{star}\n(q={q:.3f})", ha="center", va="bottom" if v >= 0 else "top", fontsize=7.5, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels([l for _, l in screens])
    ax2.set_ylim(-0.014, 0.0185)
    ax2.set_ylabel("Stratified Layer-4 Ablation Δρ (L1–L4 − L1–L3)")
    ax2.set_title("B. Layer-4 Biological Dissociation (Positive Spliced vs. Negative Uniform)")
    ax2.legend(frameon=False, loc="upper right", fontsize=8.2)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    save_fig(fig, "Fig3_Isoform_Stratification_and_Layer4_Dissociation")


def make_fig4() -> None:
    t3 = pd.read_csv(RES_DIR / "phase8_tier3_cross_library_unified.csv")
    bp = pd.read_csv(RES_DIR / "phase8c_broad_selective_and_parsimony.csv")
    lc = pd.read_csv(RES_DIR / "phase8c_avana_downsampling_learning_curve.csv")
    vd = pd.read_csv(RES_DIR / "phase8c_variance_decomposition.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.2), gridspec_kw={"width_ratios": [1.2, 1.0]})

    regimes = [
        ("pan_essential", "Pan-\nEssential"),
        ("broad_selective", "Broad-\nSelective"),
        ("cancer_specific_selective", "Cancer-\nSelective"),
        ("ALL_DEPENDENT", "All\nDependent"),
    ]
    x = np.arange(len(regimes))
    w = 0.25

    def get_t3(direction: str, reg: str, model: str) -> float:
        if reg == "broad_selective":
            row = bp[(bp["screen"] == f"{direction}_broad_selective") & (bp["comparison"] == "3_OOF_ME_XGBoost_26feat_vs_Official_RS3_SeqTarget")].iloc[0]
            return float(row["mean_rho_a"] if model == "3_OOF_ME_XGBoost_26feat" else row["mean_rho_b"])
        return float(t3[(t3["direction"] == direction) & (t3["regime"] == reg) & (t3["model"] == model)]["within_gene_spearman_mean"].iloc[0])

    a2k_full = [get_t3("Avana_to_KY", r, "3_OOF_ME_XGBoost_26feat") - get_t3("Avana_to_KY", r, "Official_RS3_SeqTarget") for r, _ in regimes]
    k2a_full = [get_t3("KY_to_Avana", r, "3_OOF_ME_XGBoost_26feat") - get_t3("KY_to_Avana", r, "Official_RS3_SeqTarget") for r, _ in regimes]
    a2k_316 = []
    for r, _ in regimes:
        sub_mean = float(lc[(lc["n_train_lines"] == 316) & (lc["test_regime"] == r)]["oof_me_xgb_rho"].mean())
        rs3_ref = get_t3("Avana_to_KY", r, "Official_RS3_SeqTarget")
        a2k_316.append(sub_mean - rs3_ref)

    ax1.axhline(0.0, color="#2D3748", linestyle="--", linewidth=1.0)
    b1 = ax1.bar(x - w, a2k_full, width=w, color="#2B6CB0", label="Avana (N=1,046) → KY vs RS3")
    b2 = ax1.bar(x, a2k_316, width=w, color="#63B3ED", hatch="//", edgecolor="#2B6CB0", label="Avana Downsampled (N=316, 3 seeds) → KY vs RS3")
    b3 = ax1.bar(x + w, k2a_full, width=w, color="#E53E3E", label="KY (N=316) → Avana vs RS3")

    for bars in (b1, b2, b3):
        for b in bars:
            v = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, v + (0.002 if v >= 0 else -0.0025), f"{v:+.3f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=7.2)

    ax1.set_xticks(x)
    ax1.set_xticklabels([l for _, l in regimes])
    ax1.set_ylim(-0.045, 0.072)
    ax1.set_ylabel("Δ Mean Within-Gene ρ (StructKO − RS3 Seq+Target)")
    ax1.set_title("A. Tier-3 Cross-Library Asymmetry & Sample-Size Falsification")
    ax1.legend(frameon=False, loc="upper right", fontsize=7.8)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    k2a_vd = vd[vd["cohort"] == "Tier3_KY_to_Avana"].copy()
    order = [
        ("legacy_avg_dropout_z", "Legacy Avg Dropout Z\n(Averaging Dilution)"),
        ("dep_context_dropout_z_pos", "Dep-Context Dropout Z\n(Unnormalized)"),
        ("chronos_inferred_efficacy", "Broad Chronos Efficacy\n(Inferred)"),
        ("ko_penetrance_raw", "Phase-1 Target r_ig\n(Chronos-Divided)"),
        ("rs3_seq_target_matched", "RS3 Seq+Target\n(0 gene features)"),
        ("vbc_score_official", "Official VBC-Score\n(0 gene features)"),
        ("4_OOF_ME_XGBoost_NoL5_21feat", "StructKO NoL5 (21)\n(0 gene features)"),
        ("3_OOF_ME_XGBoost_26feat", "StructKO Full (26)\n(Gene-Constant W)"),
    ]
    labels, obs_vals, colors = [], [], []
    cmap = {
        "legacy_avg_dropout_z": "#A0AEC0",
        "dep_context_dropout_z_pos": "#4A5568",
        "chronos_inferred_efficacy": "#718096",
        "ko_penetrance_raw": "#319795",
        "rs3_seq_target_matched": "#2B6CB0",
        "vbc_score_official": "#63B3ED",
        "4_OOF_ME_XGBoost_NoL5_21feat": "#ED8936",
        "3_OOF_ME_XGBoost_26feat": "#D95F02",
    }
    null_mean = float(k2a_vd[k2a_vd["variable"] == "ko_penetrance_raw"]["perm_mean_pct"].iloc[0])
    null_lo = float(k2a_vd[k2a_vd["variable"] == "ko_penetrance_raw"]["perm_p025_pct"].iloc[0])
    null_hi = float(k2a_vd[k2a_vd["variable"] == "ko_penetrance_raw"]["perm_p975_pct"].iloc[0])

    for var, lbl in order:
        r = k2a_vd[k2a_vd["variable"] == var]
        if len(r):
            labels.append(lbl)
            obs_vals.append(float(r["obs_pct"].iloc[0]))
            colors.append(cmap[var])

    yp = np.arange(len(labels))
    ax2.axvspan(null_lo, null_hi, color="#ECC94B", alpha=0.35, label=f"200× Perm Null 95% CI ({null_mean:.1f}%)")
    ax2.axvline(null_mean, color="#B7791F", linestyle="--", linewidth=1.2)
    bars2 = ax2.barh(yp, obs_vals, color=colors, edgecolor="white", height=0.62)
    for b, v in zip(bars2, obs_vals):
        ax2.text(v + 1.0, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", ha="left", fontsize=8.0, fontweight="bold")
    ax2.set_yticks(yp)
    ax2.set_yticklabels(labels, fontsize=8.2)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 82)
    ax2.set_xlabel("Between-Gene Variance Share (%)")
    ax2.set_title("B. KY → Avana Variance Decomposition & Chronos-Ratio Compression")
    ax2.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=8.0)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)

    fig.tight_layout()
    save_fig(fig, "Fig4_Tier3_Asymmetry_Downsampling_and_Variance")


def make_fig5() -> None:
    r30 = pd.read_csv(RES_DIR / "phase8_phase5_real30_celllines.csv")
    regd = pd.read_csv(RES_DIR / "phase8c_munoz_regimeD_rs3_unseen.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0))

    b30 = r30[r30["task"] == "RealLine_Borderline_neg0.75_to_neg0.35"].copy()
    ests = [
        ("Unweighted_Mean", "Unweighted\nMean"),
        ("Unweighted_Median", "Unweighted\nMedian"),
        ("Second_Best_Guide_RRA", "2nd-Best\n(RRA)"),
        ("Q1_OOF_ME_Weighted", "StructKO\n(q95 IsoCal)"),
        ("RS3_IsoCal_Weighted", "RS3\n(q95 IsoCal)"),
    ]
    x = np.arange(len(ests))
    w = 0.35
    roc_m = [float(b30[b30["estimator"] == e]["roc_auc"].mean()) for e, _ in ests]
    roc_se = [float(b30[b30["estimator"] == e]["roc_auc"].std() / np.sqrt(30)) * 1.96 for e, _ in ests]
    rec_m = [float(b30[b30["estimator"] == e]["recall_at_5pct_fdr"].mean()) for e, _ in ests]
    rec_se = [float(b30[b30["estimator"] == e]["recall_at_5pct_fdr"].std() / np.sqrt(30)) * 1.96 for e, _ in ests]

    b_roc = ax1.bar(x - w / 2, roc_m, width=w, yerr=roc_se, capsize=3, color="#2B6CB0", label="ROC-AUC (mean ± 95% SE)")
    b_rec = ax1.bar(x + w / 2, rec_m, width=w, yerr=rec_se, capsize=3, color="#D95F02", label="Recall @ 5% FDR (mean ± 95% SE)")
    for b, v, se in zip(b_roc, roc_m, roc_se):
        ax1.text(b.get_x() + b.get_width() / 2, v + se + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    for b, v, se in zip(b_rec, rec_m, rec_se):
        ax1.text(b.get_x() + b.get_width() / 2, v + se + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)

    ax1.set_xticks(x)
    ax1.set_xticklabels([l for _, l in ests])
    ax1.set_ylim(0, 1.18)
    ax1.set_ylabel("Score Across 30 Real Cell Lines (15 KY + 15 Avana)")
    ax1.set_title("A. Real Commercial 4-Guide Screens (Borderline Dependency)")
    ax1.legend(frameon=False, loc="upper center", ncol=2, fontsize=8.0)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    lines = ["DLD1", "NCI-H1299", "RKO"]
    x2 = np.arange(len(lines))
    w2 = 0.25
    ax2.axhline(0.0, color="#2D3748", linestyle="--", linewidth=1.0)
    series = [
        ("RegimeD_AllGenes", "Q1_OOF_ME_CleanCal_vs_Unweighted_Mean", "All Genes: StructKO − Unweighted Mean", "#319795"),
        ("RegimeD_AllGenes", "Q1_OOF_ME_CleanCal_vs_RS3_SeqTarget_Weighted", "All Genes: StructKO − RS3 (Matched IsoCal)", "#2B6CB0"),
        ("RegimeD_RS3_Unseen_Genes_Only", "Q1_OOF_ME_CleanCal_vs_RS3_SeqTarget_Weighted", "RS3-Unseen (n=61): StructKO − RS3 (Matched IsoCal)", "#D95F02"),
    ]
    for k, (sc, cmp, lbl, col) in enumerate(series):
        dv, lo, hi = [], [], []
        for ln in lines:
            r = regd[(regd["scope"] == sc) & (regd["cell_line"] == ln) & (regd["metric"] == "rec5") & (regd["comparison"] == cmp)].iloc[0]
            v = float(r["delta_mean"])
            dv.append(v)
            lo.append(max(0.0, v - float(r["ci95_lo"])))
            hi.append(max(0.0, float(r["ci95_hi"]) - v))
        bars = ax2.bar(x2 + (k - 1) * w2, dv, width=w2, yerr=[lo, hi], capsize=3, color=col, edgecolor="white", label=lbl)
        for b, v, l_err, h_err in zip(bars, dv, lo, hi):
            y_pos_txt = (v + h_err + 0.0018) if v >= 0 else (v - l_err - 0.0020)
            ax2.text(b.get_x() + b.get_width() / 2, y_pos_txt, f"{v:+.3f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=7.4)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(lines)
    ax2.set_ylim(-0.025, 0.052)
    ax2.set_ylabel("Δ Recall @ 5% FDR (250 Monte Carlo Draws)")
    ax2.set_title("B. Muñoz Regime D Discordant Libraries (Matched q95 IsoCal)")
    ax2.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", loc="upper left", fontsize=7.4)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    save_fig(fig, "Fig5_Phase5_30CellLines_and_RegimeD")


def make_fig6() -> None:
    l3 = pd.read_csv(RES_DIR / "phase10_within_layer3_ablation.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2), gridspec_kw={"width_ratios": [1.22, 1.0]})

    conds = [
        ("DeWeirdt2022_Hsu2013", "C1: DeWeirdt\nHsu2013"),
        ("DeWeirdt2022_Chen2013", "C1: DeWeirdt\nChen2013"),
        ("DeWeirdt2022_DeWeirdt2020", "C1: DeWeirdt\n2020"),
        ("Munoz_All96_CommonVBC", "C2: Muñoz\nAll 96"),
        ("Munoz_26_RS3_Unseen_CommonVBC", "C2: Muñoz\n26 Unseen"),
        ("Avana_to_KY_ALL", "C3: DepMap\nAvana → KY"),
        ("KY_to_Avana_ALL", "C3: DepMap\nKY → Avana"),
    ]
    y = np.arange(len(conds))

    # Panel A: Forward 4-way step-by-step incremental Δρ
    ax1.axvline(0.0, color="#2D3748", linestyle="--", linewidth=1.0)
    steps = [
        ("Step1_ConsPfam_Main_over_L1L2", "Step 1: +Cons & Pfam Main (over L1+L2)", "#4A5568", -0.24),
        ("Step2_ConsPfam_Int_over_Main", "Step 2: +Cons/Pfam × In-Frame", "#A0AEC0", -0.08),
        ("Step3_AF_pLDDT_Main_over_ConsPfam", "Step 3: +AlphaFold2 pLDDT (over Cons/Pfam)", "#D95F02", 0.08),
        ("Step4_AF_Int_over_AF_Main", "Step 4: +Explicit pLDDT × In-Frame Products", "#2B6CB0", 0.24),
    ]
    for st_key, lbl, col, dy in steps:
        dv, lo, hi = [], [], []
        for ck, _ in conds:
            r = l3[(l3["condition"] == ck) & (l3["step"] == st_key)].iloc[0]
            v = float(r["delta_mean_rho"])
            dv.append(v)
            lo.append(max(0.0, v - float(r["boot_ci95_lo"])))
            hi.append(max(0.0, float(r["boot_ci95_hi"]) - v))
        ax1.errorbar(
            dv, y + dy, xerr=[lo, hi], fmt="o", color=col,
            markersize=5.2, elinewidth=1.45, capsize=2.5, label=lbl,
        )
    ax1.set_yticks(y)
    ax1.set_yticklabels([l for _, l in conds], fontsize=8.4)
    ax1.invert_yaxis()
    ax1.set_xlabel("Incremental Within-Gene Δρ (with 95% Bootstrap CI)")
    ax1.set_title("A. Forward 4-Way Within-Layer-3 Ablation (3 Cohorts)")
    ax1.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=7.6)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)

    # Panel B: Marginal Symmetry — AlphaFold over Cons/Pfam vs Cons/Pfam over AlphaFold
    w = 0.34
    af_over_cp, af_lo, af_hi = [], [], []
    cp_over_af, cp_lo, cp_hi = [], [], []
    for ck, _ in conds:
        ra = l3[(l3["condition"] == ck) & (l3["step"] == "Total_AF_Marginal_over_ConsPfam")].iloc[0]
        rc = l3[(l3["condition"] == ck) & (l3["step"] == "Reverse_ConsPfam_Marginal_over_AF")].iloc[0]
        va, vc = float(ra["delta_mean_rho"]), float(rc["delta_mean_rho"])
        af_over_cp.append(va)
        af_lo.append(max(0.0, va - float(ra["boot_ci95_lo"])))
        af_hi.append(max(0.0, float(ra["boot_ci95_hi"]) - va))
        cp_over_af.append(vc)
        cp_lo.append(max(0.0, vc - float(rc["boot_ci95_lo"])))
        cp_hi.append(max(0.0, float(rc["boot_ci95_hi"]) - vc))

    ax2.axvline(0.0, color="#2D3748", linestyle="--", linewidth=1.0)
    b1 = ax2.barh(y - w / 2, af_over_cp, height=w, xerr=[af_lo, af_hi], capsize=2.5, color="#D95F02", edgecolor="white", label="AlphaFold2 Added AFTER Cons+Pfam")
    b2 = ax2.barh(y + w / 2, cp_over_af, height=w, xerr=[cp_lo, cp_hi], capsize=2.5, color="#4A5568", edgecolor="white", label="Cons+Pfam Added AFTER AlphaFold2")
    for b, v, h_err in zip(b1, af_over_cp, af_hi):
        ax2.text(v + h_err + 0.002, b.get_y() + b.get_height() / 2, f"+{v:.3f}", va="center", ha="left", fontsize=7.6, fontweight="bold", color="#9C4221")
    for b, v, l_err, h_err in zip(b2, cp_over_af, cp_lo, cp_hi):
        x_txt = (v + h_err + 0.002) if v >= 0 else (v - l_err - 0.002)
        ax2.text(x_txt, b.get_y() + b.get_height() / 2, f"{v:+.3f}", va="center", ha="left" if v >= 0 else "right", fontsize=7.4, color="#2D3748")

    ax2.set_yticks(y)
    ax2.set_yticklabels([l for _, l in conds], fontsize=8.4)
    ax2.invert_yaxis()
    ax2.set_xlim(-0.032, 0.095)
    ax2.set_xlabel("Unique Marginal Within-Gene Δρ (with 95% Bootstrap CI)")
    ax2.set_title("B. Unique Marginal Signal: AlphaFold2 vs. Cons+Pfam")
    ax2.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=1, fontsize=7.8)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)

    fig.tight_layout()
    save_fig(fig, "Fig6_Within_Layer3_AlphaFold_vs_Conservation")


def main() -> None:
    shap_df, _, hsu_X, hsu_shap = compute_exact_treeshap()
    make_fig1()
    make_fig2(shap_df, hsu_X, hsu_shap)
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    print("\n=== Phase 9 TreeSHAP & Publication Figures COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
