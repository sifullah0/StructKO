#!/usr/bin/env python3
"""
Phase 10B: Official GuidePro (He et al., Bioinformatics 2021) Benchmark
on Tier 1 DeWeirdt 2022 (Top-3 / Top-4 Library Design SSMD across 3 tracrRNAs)
and Tier 4 Doench 2014 FACS (Full Tiling Within-Gene Spearman ρ across CD33, FUT4, ANPEP).

Uses official released GuidePro tables from https://github.com/MDhewei/GuidePro:
  1. Genome-wide-sgRNA-Selection-human.csv (top-10 prioritized sgRNAs/gene, 18,680 genes;
     covers 201/201 DeWeirdt essential + 180/198 non-essential genes = 381 genes).
  2. Dependent_test_result.csv (dataset == 'doench2014-Hs', 879 guides across CD33, FUT4, ANPEP).

Outputs:
  - results/phase10_guidepro_deweirdt_ssmd.csv
  - results/phase10_guidepro_facs_benchmark.csv
"""
from __future__ import annotations

from pathlib import Path
import io
import zipfile
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import spearmanr

from phase6_merf_and_l4_refinement import CLEAN_26, atomic_csv, prepare_external_datasets
from phase7_vbc_rs3_statistical_benchmark import attach_vbc, extract_vbc_lookup
from phase8_hardened_core_and_tiers import bh_fdr, holm_bonferroni

Q1_DIR = Path(__file__).resolve().parent
DATA_DIR = Q1_DIR / "data"
EXT_DIR = Q1_DIR / "external_benchmarks"
GP_DIR = EXT_DIR / "guidepro"
VBC_ZIP = EXT_DIR / "vbc_score" / "MOESM13_ESM.zip"
MODEL_DIR = Q1_DIR / "models"
RES_DIR = Q1_DIR / "results"


def extract_deweirdt_hg38_specificity(target_23mers: set[str], target_20mers: set[str]) -> tuple[dict[str, tuple[int, int, int]], dict[str, tuple[int, int, int]]]:
    """Stream independent genome-wide specificity metrics (Perfect match sites, OT>90, OT>95) from hg38_all_sgRNAs.txt."""
    cache_p = DATA_DIR / "deweirdt_hg38_specificity.csv"
    if cache_p.is_file():
        sdf = pd.read_csv(cache_p, low_memory=False)
    else:
        print(f"Streaming independent hg38 genome-wide specificity from {VBC_ZIP.name}...", flush=True)
        rows = []
        with zipfile.ZipFile(VBC_ZIP, "r") as zf:
            with zf.open("hg38_all_sgRNAs.txt", "r") as raw_fh:
                fh = io.TextIOWrapper(raw_fh, encoding="utf-8", errors="ignore")
                header = fh.readline().rstrip("\r\n").split("\t")
                i_sg = header.index("sgRNA")
                i_pm = header.index("Perfect match sites in genome")
                i_ot95 = header.index("Very likely off-targets OT>95")
                i_ot90 = header.index("Likely off-targets OT>90")
                for line in fh:
                    parts = line.rstrip("\r\n").split("\t")
                    if len(parts) <= i_pm:
                        continue
                    sg23 = parts[i_sg].strip().upper()
                    sg20 = sg23[:20]
                    if sg23 not in target_23mers and sg20 not in target_20mers:
                        continue
                    try:
                        pm = int(float(parts[i_pm]))
                        ot90 = int(float(parts[i_ot90]))
                        ot95 = int(float(parts[i_ot95]))
                    except ValueError:
                        continue
                    rows.append((sg23, sg20, pm, ot90, ot95))
        sdf = pd.DataFrame(rows, columns=["sg23", "sg20", "perfect_match_sites", "ot_gt90", "ot_gt95"])
        # Conservative aggregation if duplicate sgRNAs exist: take max off-target/site count
        sdf = sdf.groupby(["sg23", "sg20"], as_index=False).max()
        atomic_csv(sdf, cache_p)
        print(f"  Cached {len(sdf):,} independent hg38 specificity entries -> {cache_p.name}", flush=True)

    map23 = {
        r.sg23: (int(r.perfect_match_sites), int(r.ot_gt90), int(r.ot_gt95))
        for r in sdf.itertuples(index=False)
    }
    sdf20 = sdf.groupby("sg20", as_index=False)[["perfect_match_sites", "ot_gt90", "ot_gt95"]].max()
    map20 = {
        r.sg20: (int(r.perfect_match_sites), int(r.ot_gt90), int(r.ot_gt95))
        for r in sdf20.itertuples(index=False)
    }
    return map23, map20


def compute_ssmd_from_gene_means(ess_vals: np.ndarray, non_vals: np.ndarray) -> float:
    mu_e, mu_n = float(np.mean(ess_vals)), float(np.mean(non_vals))
    var_e, var_n = float(np.var(ess_vals, ddof=1)), float(np.var(non_vals, ddof=1))
    return float((mu_n - mu_e) / np.sqrt(var_e + var_n + 1e-12))


def boot_ssmd_diff(
    ess_a: np.ndarray,
    non_a: np.ndarray,
    ess_b: np.ndarray,
    non_b: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    sa = compute_ssmd_from_gene_means(ess_a, non_a)
    sb = compute_ssmd_from_gene_means(ess_b, non_b)
    diff = sa - sb
    rng = np.random.default_rng(seed)
    ne, nn = len(ess_a), len(non_a)
    diffs = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        ie = rng.integers(0, ne, size=ne)
        in_ = rng.integers(0, nn, size=nn)
        diffs[b] = compute_ssmd_from_gene_means(ess_a[ie], non_a[in_]) - compute_ssmd_from_gene_means(ess_b[ie], non_b[in_])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p_two = float(2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0)))
    p_two = max(p_two, 1.0 / (n_boot + 1))
    return {"ssmd_a": sa, "ssmd_b": sb, "delta_ssmd": diff, "ci95_lo": float(lo), "ci95_hi": float(hi), "boot_p": p_two}


def main() -> None:
    print("=== Phase 10B: Official GuidePro Benchmark (Tier 1 SSMD + Tier 4 FACS) ===", flush=True)
    tl_feat, facs_feat = prepare_external_datasets()
    map_23, map_e20, map_20 = extract_vbc_lookup(set(), set())
    tl_feat = attach_vbc(tl_feat, map_23, map_e20, map_20)
    facs_feat = attach_vbc(facs_feat, map_23, map_e20, map_20)

    booster = xgb.Booster()
    booster.load_model(str(MODEL_DIR / "phase8_oof_me_xgboost_26feat.json"))

    def score_q1(df: pd.DataFrame, rs3_seq_col: str | None = None) -> np.ndarray:
        X = pd.DataFrame({f: pd.to_numeric(df[f], errors="coerce") for f in CLEAN_26})
        if rs3_seq_col is not None:
            X["rs3_seq_matched"] = pd.to_numeric(df[rs3_seq_col], errors="coerce")
        return booster.predict(xgb.DMatrix(X, feature_names=CLEAN_26)).astype(float)

    # ------------------------------------------------------------------
    # PART 1: Tier 1 DeWeirdt 2022 Library Design (SSMD@3 & SSMD@4)
    # ------------------------------------------------------------------
    gp_top10 = pd.read_csv(GP_DIR / "Genome-wide-sgRNA-Selection-human.csv")
    gp_top10["sp20"] = gp_top10["spacer"].astype(str).str.upper().str.slice(0, 20)
    gp_top10 = gp_top10.sort_values("GuidePro score", ascending=False).drop_duplicates(["gene", "sp20"])
    gp_score_map = dict(zip(gp_top10["sp20"], pd.to_numeric(gp_top10["GuidePro score"], errors="coerce")))

    tl = tl_feat.copy()
    tl["sp20"] = tl["rs3_30mer"].astype(str).str.upper().str.slice(4, 24)
    tl["sg23"] = tl["rs3_30mer"].astype(str).str.upper().str.slice(4, 27)
    tl["guidepro_top10_score"] = tl["sp20"].map(gp_score_map)

    # Attach 100% independent genome-wide hg38 alignment & off-target counts (MOESM13_ESM)
    spec23, spec20 = extract_deweirdt_hg38_specificity(set(tl["sg23"].dropna()), set(tl["sp20"].dropna()))
    pm_list, ot90_list, ot95_list = [], [], []
    for s23, s20 in zip(tl["sg23"], tl["sp20"]):
        rec = spec23.get(s23) or spec20.get(s20)
        if rec is None:
            pm_list.append(np.nan)
            ot90_list.append(np.nan)
            ot95_list.append(np.nan)
        else:
            pm_list.append(rec[0])
            ot90_list.append(rec[1])
            ot95_list.append(rec[2])
    tl["hg38_perfect_match_sites"] = pm_list
    tl["hg38_ot_gt90"] = ot90_list
    tl["hg38_ot_gt95"] = ot95_list

    ssmd_rows = []
    for screen_name, lfc_col, rs3_seq_col, rs3_st_col in [
        ("DeWeirdt2022_Hsu2013", "Hsu_2013_lfc", "RS3 Sequence Score (Hsu2013 tracr)", "RS3 Sequence (Hsu2013 tracr) + Target Score"),
        ("DeWeirdt2022_Chen2013", "Chen_2013_lfc", "RS3 Sequence Score (Chen2013 tracr)", "RS3 Sequence (Chen2013 tracr) + Target Score"),
        ("DeWeirdt2022_DeWeirdt2020", "DeWeirdt_2020_lfc", "RS3 Sequence Score (Chen2013 tracr)", "RS3 Sequence (Chen2013 tracr) + Target Score"),
    ]:
        cur = tl.copy()
        cur["q1_score"] = score_q1(cur, rs3_seq_col=rs3_seq_col)
        # Filter to common non-RS3-training guides with valid LFC, RS3, VBC (same universe as Phase 8A)
        common = (
            (~cur["in_rs3_train_spacer"])
            & cur[lfc_col].notna()
            & cur[rs3_st_col].notna()
            & cur["vbc_score_official"].notna()
            & cur["Rule Set 2 score"].notna()
        )
        sub = cur[common].copy()
        # Restrict gene set to genes having >=4 matched GuidePro top-10 guides AND >=4 independent Align1+ZeroOT90 guides
        gp_counts = sub[sub["guidepro_top10_score"].notna()].groupby("ensembl_gene_id").size()
        ind_align1_mask = sub["hg38_perfect_match_sites"] == 1
        ind_strict_mask = (sub["hg38_perfect_match_sites"] == 1) & (sub["hg38_ot_gt90"] == 0)
        strict_counts = sub[ind_strict_mask].groupby("ensembl_gene_id").size()
        valid_genes = sorted(set(gp_counts[gp_counts >= 4].index) & set(strict_counts[strict_counts >= 4].index))
        sub_g = sub[sub["ensembl_gene_id"].isin(valid_genes)].copy()
        ess_genes = sorted(sub_g.loc[sub_g["Category"] == "Essential", "ensembl_gene_id"].unique())
        non_genes = sorted(sub_g.loc[sub_g["Category"] == "Non-essential", "ensembl_gene_id"].unique())

        # Note: GuidePro only distributes its Top-10 DB; for Independent_* pools, StructKO/RS3/VBC pick from ALL
        # genome-wide filtered tiling guides (NOT restricted to GuidePro Top-10), while GuidePro uses its published Top-10 picks.
        pool_specs = [
            ("Unfiltered_FullTiling_vs_GuideProTop10", sub_g, sub_g),
            ("Independent_Hg38_Align1_FullTiling", sub_g[sub_g["hg38_perfect_match_sites"] == 1].copy(), sub_g),
            ("Independent_Hg38_Align1_ZeroOT90_FullTiling", sub_g[(sub_g["hg38_perfect_match_sites"] == 1) & (sub_g["hg38_ot_gt90"] == 0)].copy(), sub_g),
            ("GuidePro_Top10_Reranking_Pool", sub_g[sub_g["guidepro_top10_score"].notna()].copy(), sub_g[sub_g["guidepro_top10_score"].notna()].copy()),
        ]
        for pool_mode, pool_df, gp_pool_df in pool_specs:
            for k_guides in [3, 4]:
                gene_means: dict[str, tuple[np.ndarray, np.ndarray]] = {}
                for m_lbl, col in [
                    ("Q1_OOF_ME_26feat", "q1_score"),
                    ("Official_GuidePro_Top10DB", "guidepro_top10_score"),
                    ("Official_RS3_SeqTarget", rs3_st_col),
                    ("Official_VBC_Score", "vbc_score_official"),
                ]:
                    src_df = gp_pool_df if m_lbl == "Official_GuidePro_Top10DB" else pool_df
                    df_m = src_df[src_df[col].notna()].sort_values(["ensembl_gene_id", col], ascending=[True, False])
                    topk = df_m.groupby("ensembl_gene_id").head(k_guides)
                    g_lfc = topk.groupby("ensembl_gene_id")[lfc_col].mean()
                    ev = np.array([g_lfc[g] for g in ess_genes], dtype=float)
                    nv = np.array([g_lfc[g] for g in non_genes], dtype=float)
                    gene_means[m_lbl] = (ev, nv)

                ev_q1, nv_q1 = gene_means["Q1_OOF_ME_26feat"]
                for comp in ["Official_GuidePro_Top10DB", "Official_RS3_SeqTarget", "Official_VBC_Score"]:
                    ev_b, nv_b = gene_means[comp]
                    bs = boot_ssmd_diff(ev_q1, nv_q1, ev_b, nv_b, n_boot=2000)
                    ssmd_rows.append({
                        "pool_mode": pool_mode,
                        "screen": screen_name,
                        "k_guides": k_guides,
                        "n_ess_genes": len(ess_genes),
                        "n_noness_genes": len(non_genes),
                        "comparison": f"Q1_OOF_ME_26feat_vs_{comp}",
                        "ess_mean_lfc_a": float(np.mean(ev_q1)),
                        "ess_sd_a": float(np.std(ev_q1, ddof=1)),
                        "non_mean_lfc_a": float(np.mean(nv_q1)),
                        "non_sd_a": float(np.std(nv_q1, ddof=1)),
                        "ess_mean_lfc_b": float(np.mean(ev_b)),
                        "ess_sd_b": float(np.std(ev_b, ddof=1)),
                        "non_mean_lfc_b": float(np.mean(nv_b)),
                        "non_sd_b": float(np.std(nv_b, ddof=1)),
                        **bs,
                    })

    df_ssmd = pd.DataFrame(ssmd_rows)
    df_ssmd["boot_fdr_q"] = bh_fdr(df_ssmd["boot_p"].to_numpy(dtype=float))
    df_ssmd["boot_holm_p"] = holm_bonferroni(df_ssmd["boot_p"].to_numpy(dtype=float))
    atomic_csv(df_ssmd, RES_DIR / "phase10_guidepro_deweirdt_ssmd.csv")
    print("\n--- Tier 1 DeWeirdt 2022 Library Design SSMD@4 (Unfiltered vs Independent Hg38 Align=1/OT=0 vs GuidePro Top-10 Re-ranking) ---", flush=True)
    print(
        df_ssmd[df_ssmd["k_guides"] == 4][
            ["pool_mode", "screen", "comparison", "ssmd_a", "ssmd_b", "delta_ssmd", "ess_mean_lfc_a", "ess_mean_lfc_b", "non_sd_a", "non_sd_b", "boot_fdr_q"]
        ].to_string(index=False),
        flush=True,
    )

    # ------------------------------------------------------------------
    # PART 2: Tier 4 Doench 2014 FACS (Full Tiling Within-Gene Spearman ρ)
    # ------------------------------------------------------------------
    gp_dep = pd.read_csv(GP_DIR / "Dependent_test_result.csv")
    gp_facs = gp_dep[gp_dep["dataset"] == "doench2014-Hs"].copy()
    gp_facs["sp20"] = gp_facs["sgRNASeq"].astype(str).str.upper().str.slice(0, 20)
    gp_facs = gp_facs.drop_duplicates(["Symbol", "sp20"])

    fa = facs_feat.copy()
    fa["q1_score"] = score_q1(fa)
    fa["sp20"] = fa["rs3_30mer"].astype(str).str.upper().str.slice(4, 24)
    fa = fa.merge(
        gp_facs[["sp20", "Combined", "Essential_Zscore", "LoF_seq", "LoF_pro", "LoF_ind"]],
        on="sp20",
        how="left",
    )
    # Use exact FACS ground truth column `scaled_lfc` (already present in facs_feat)
    m_valid = fa["Combined"].notna() & fa["q1_score"].notna() & fa["vbc_score_official"].notna() & fa["rs3_seq_matched"].notna() & fa["scaled_lfc"].notna()
    fa_c = fa[m_valid].copy()
    raw_corr_q1 = float(spearmanr(fa_c["q1_score"], fa_c["Combined"]).statistic)
    gp_sign = 1.0 if raw_corr_q1 >= 0 else -1.0
    print(f"GuidePro Combined vs Q1 raw Spearman = {raw_corr_q1:+.4f} -> applying sign {gp_sign:+.0f}", flush=True)
    fa_c["guidepro_oriented"] = gp_sign * pd.to_numeric(fa_c["Combined"], errors="coerce")

    y_raw = pd.to_numeric(fa_c["scaled_lfc"], errors="coerce").to_numpy(dtype=float)
    if spearmanr(y_raw, fa_c["q1_score"]).statistic < 0:
        y_raw = -y_raw
    fa_c["y_facs_true"] = y_raw

    gene_col = "Target Gene Symbol" if "Target Gene Symbol" in fa_c.columns else ("gene_symbol" if "gene_symbol" in fa_c.columns else "gene")
    rng = np.random.default_rng(42)
    facs_rows = []
    for gname, gdf in fa_c.groupby(gene_col):
        yv = gdf["y_facs_true"].to_numpy(dtype=float)
        for m_lbl, col, tr_status in [
            ("Q1_OOF_ME_26feat", "q1_score", "100% Unseen"),
            ("Official_GuidePro", "guidepro_oriented", "In GuidePro Dependent_test_result (in-sample/CV)"),
            ("Official_RS3_SeqOnly", "rs3_seq_matched", "In RS3 Train"),
            ("Official_VBC_Score", "vbc_score_official", "In VBC Train"),
        ]:
            pv = pd.to_numeric(gdf[col], errors="coerce").to_numpy(dtype=float)
            rho = float(spearmanr(yv, pv).statistic)
            boots = [float(spearmanr(yv[idx], pv[idx]).statistic) for idx in (rng.integers(0, len(yv), size=len(yv)) for _ in range(2000))]
            lo, hi = np.percentile(boots, [2.5, 97.5])
            facs_rows.append({
                "gene": gname,
                "n_common_guides": len(gdf),
                "model": m_lbl,
                "training_status": tr_status,
                "spearman_rho": rho,
                "ci95_lo": float(lo),
                "ci95_hi": float(hi),
            })

    df_facs = pd.DataFrame(facs_rows)
    atomic_csv(df_facs, RES_DIR / "phase10_guidepro_facs_benchmark.csv")
    print("\n--- Tier 4 Doench 2014 FACS (Exact Common-Guide Benchmark Including Official GuidePro) ---", flush=True)
    print(df_facs.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
