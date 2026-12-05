#!/usr/bin/env python3
"""Phase 7: Author-Official VBC-Score & RS3 Seq+Target Head-to-Head + Significance Tests.

Streams Georg Michlits's official Nature Methods 2020 Supplementary Table 11
(MOESM13_ESM.zip -> hg38_all_sgRNAs.txt, 1.87 GB) directly from zip without
unpacking, matching guides across all 4 validation tiers by exact 23-mer
(20-nt spacer + NGG PAM from rs3_30mer[4:27]) and (gene, 20-mer) fallback.

Evaluates on EXACT common guides across all models:
  - Q1 ME-XGBoost (26 clean mechanistic features, Zero-Leakage)
  - Official RS3 Seq+Target (Matched TracrRNA)
  - Official VBC-Score (Michlits et al., Nature Methods 2020)
  - Official VBC 1D Bioscore (for direct 3D AlphaFold vs 1D Bioscore contrast)
  - Official RS3 Seq-only (Matched TracrRNA)
  - Rule Set 2 (DeWeirdt 2022 & FACS)

Computes formal publication-ready statistical tests:
  - Two-sided paired Wilcoxon signed-rank tests across per-gene Spearman rho_g
  - 2,000-replicate paired gene-level bootstrap 95% CIs and p-values for
    Delta SSMD@3 and Delta SSMD@4 on DeWeirdt 2022 (Hsu2013, Chen2013, DeWeirdt2020)
  - Multi-isoform spliced vs constitutive gene stratification (ME-XGBoost vs RS3 vs VBC).

Run with:
    conda run --no-capture-output -n crispr_score python "Q1 Direction/phase7_vbc_rs3_statistical_benchmark.py"
"""

from __future__ import annotations

import io
import json
import os
import re
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from xgboost import XGBRegressor

ROOT = Path("/media/sifu/New Volume/projects/KY")
Q1_DIR = ROOT / "Q1 Direction"
DATA_DIR = Q1_DIR / "data"
EXT_DIR = Q1_DIR / "external_benchmarks"
VBC_ZIP = EXT_DIR / "vbc_score" / "MOESM13_ESM.zip"
MODEL_DIR = Q1_DIR / "models"
RES_DIR = Q1_DIR / "results"
AUDIT_DIR = Q1_DIR / "audits"

sys.path.insert(0, str(Q1_DIR))
from phase3_train_and_ablate_ko_model import evaluate_within_gene
from phase4_external_tiling_and_facs import compute_ssmd_library_simulation
from phase6_merf_and_l4_refinement import (
    CLEAN_26,
    MixedEffectsXGBoost,
    add_lib_standardized_target,
    prepare_external_datasets,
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


def extract_vbc_lookup(target_23mers: set[str], target_20mers: set[str]) -> tuple[dict[str, tuple[float, float, float]], dict[tuple[str, str], tuple[float, float, float]], dict[str, tuple[float, float, float]]]:
    """Stream MOESM13_ESM.zip -> hg38_all_sgRNAs.txt and cache matched VBC rows locally."""
    cache_p = DATA_DIR / "vbc_official_matched_scores.csv"
    if cache_p.is_file():
        print(f"Loading cached official VBC-Score matches from {cache_p.name}...", flush=True)
        vdf = pd.read_csv(cache_p, low_memory=False)
    else:
        print(f"Streaming official Nature Methods VBC-Score archive ({VBC_ZIP.name})...", flush=True)
        rows = []
        n_total = 0
        with zipfile.ZipFile(VBC_ZIP, "r") as zf:
            with zf.open("hg38_all_sgRNAs.txt", "r") as raw_fh:
                fh = io.TextIOWrapper(raw_fh, encoding="utf-8", errors="ignore")
                header = fh.readline().rstrip("\r\n").split("\t")
                col_i = {c: idx for idx, c in enumerate(header)}
                i_gene = col_i["gene"]
                i_sg = col_i["sgRNA"]
                i_vbc = col_i["VBC score"]
                i_act = col_i["sgRNA activity 0=bad 1=good"]
                i_bio = col_i["Bioscore 0=bad 1=good"]
                i_alias = col_i["alias gene names"]
                ensg_re = re.compile(r"ENSG\d{11}")

                for line in fh:
                    n_total += 1
                    parts = line.rstrip("\r\n").split("\t")
                    if len(parts) <= i_bio:
                        continue
                    sg23 = parts[i_sg].strip().upper()
                    sg20 = sg23[:20]
                    if sg23 not in target_23mers and sg20 not in target_20mers:
                        continue
                    try:
                        vbc_s = float(parts[i_vbc])
                        act_s = float(parts[i_act])
                        bio_s = float(parts[i_bio])
                    except ValueError:
                        continue
                    alias_txt = parts[i_alias] if len(parts) > i_alias else ""
                    m_ens = ensg_re.search(alias_txt)
                    ensg = m_ens.group(0) if m_ens else ""
                    rows.append((parts[i_gene].strip(), ensg, sg23, sg20, vbc_s, act_s, bio_s))
                    if n_total % 2_000_000 == 0:
                        print(f"  Streamed {n_total:,} VBC rows (matched {len(rows):,})...", flush=True)
        print(f"  Finished streaming {n_total:,} official VBC rows -> {len(rows):,} matched entries!", flush=True)
        vdf = pd.DataFrame(rows, columns=["vbc_gene", "vbc_ensg", "sg23", "sg20", "vbc_score", "vbc_activity", "vbc_bioscore"])
        atomic_csv(vdf, cache_p)

    # Build fast lookup maps:
    # 1) (ensg, sg23) -> best/mean VBC tuple; 2) sg23 -> mean; 3) (ensg, sg20) -> mean; 4) sg20 -> mean
    g_23 = vdf.groupby("sg23")[["vbc_score", "vbc_bioscore", "vbc_activity"]].mean()
    map_23 = {k: (float(r.vbc_score), float(r.vbc_bioscore), float(r.vbc_activity)) for k, r in g_23.iterrows()}

    vdf_ens = vdf[vdf["vbc_ensg"].notna() & (vdf["vbc_ensg"].astype(str) != "")]
    g_e20 = vdf_ens.groupby(["vbc_ensg", "sg20"])[["vbc_score", "vbc_bioscore", "vbc_activity"]].mean()
    map_e20 = {k: (float(r.vbc_score), float(r.vbc_bioscore), float(r.vbc_activity)) for k, r in g_e20.iterrows()}

    g_20 = vdf.groupby("sg20")[["vbc_score", "vbc_bioscore", "vbc_activity"]].mean()
    map_20 = {k: (float(r.vbc_score), float(r.vbc_bioscore), float(r.vbc_activity)) for k, r in g_20.iterrows()}
    return map_23, map_e20, map_20


def attach_vbc(df: pd.DataFrame, map_23: dict, map_e20: dict, map_20: dict) -> pd.DataFrame:
    out = df.copy()
    r30 = out["rs3_30mer"].fillna("").astype(str).str.upper()
    sg23_arr = r30.str.slice(4, 27).tolist()
    sg20_arr = r30.str.slice(4, 24).tolist()
    ensg_arr = out["ensembl_gene_id"].fillna("").astype(str).str.split(".").str[0].tolist()

    vbc_s = np.full(len(out), np.nan, dtype=np.float64)
    bio_s = np.full(len(out), np.nan, dtype=np.float64)
    act_s = np.full(len(out), np.nan, dtype=np.float64)
    for i, (e, s23, s20) in enumerate(zip(ensg_arr, sg23_arr, sg20_arr)):
        hit = map_23.get(s23) or map_e20.get((e, s20)) or map_20.get(s20)
        if hit is not None:
            vbc_s[i], bio_s[i], act_s[i] = hit
    out["vbc_score_official"] = vbc_s
    out["vbc_bioscore_official"] = bio_s
    out["vbc_activity_official"] = act_s
    return out


def per_gene_spearman_series(obs: np.ndarray, pred: np.ndarray, genes: np.ndarray) -> pd.Series:
    vals = {}
    for g in pd.unique(genes):
        idx = np.flatnonzero(genes == g)
        if len(idx) < 2:
            continue
        yg, pg = obs[idx], pred[idx]
        if np.std(yg) == 0 or np.std(pg) == 0:
            continue
        rho = float(spearmanr(yg, pg).statistic)
        if np.isfinite(rho):
            vals[g] = rho
    return pd.Series(vals, dtype=float)


def paired_wilcoxon_rho(obs: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, genes: np.ndarray) -> dict[str, Any]:
    sa = per_gene_spearman_series(obs, pred_a, genes)
    sb = per_gene_spearman_series(obs, pred_b, genes)
    common_g = sa.index.intersection(sb.index)
    a = sa.loc[common_g].to_numpy(dtype=float)
    b = sb.loc[common_g].to_numpy(dtype=float)
    diff = a - b
    n = len(diff)
    if n < 3 or np.all(diff == 0):
        return {"n_paired_genes": n, "delta_mean_rho": float(np.mean(diff)) if n else np.nan, "delta_median_rho": float(np.median(diff)) if n else np.nan, "win_rate_pct": float(100.0 * np.mean(diff > 0)) if n else np.nan, "wilcoxon_p": np.nan}
    stat = wilcoxon(a, b, alternative="two-sided", zero_method="wilcox")
    return {
        "n_paired_genes": int(n),
        "mean_rho_a": float(np.mean(a)),
        "mean_rho_b": float(np.mean(b)),
        "delta_mean_rho": float(np.mean(diff)),
        "delta_median_rho": float(np.median(a) - np.median(b)),
        "win_rate_pct": float(100.0 * np.mean(diff > 0)),
        "wilcoxon_p": float(stat.pvalue),
    }


def paired_bootstrap_ssmd(
    df: pd.DataFrame, score_a: str, score_b: str, lfc_col: str, k_guides: int = 4, n_boot: int = 2000
) -> dict[str, float]:
    """Paired gene-level bootstrap comparing SSMD@k(score_a) - SSMD@k(score_b)."""
    sub = df[df["Category"].isin(["Essential", "Non-essential"]) & df[score_a].notna() & df[score_b].notna() & df[lfc_col].notna()].copy()

    def _gene_means(scol: str) -> tuple[pd.Series, pd.Series]:
        pk = sub.sort_values(scol, ascending=False).groupby(["Category", "ensembl_gene_id"]).head(k_guides)
        gm = pk.groupby(["Category", "ensembl_gene_id"])[lfc_col].mean()
        return gm.loc["Essential"], gm.loc["Non-essential"]

    e_a, n_a = _gene_means(score_a)
    e_b, n_b = _gene_means(score_b)
    eg = e_a.index.intersection(e_b.index)
    ng = n_a.index.intersection(n_b.index)
    ea, eb = e_a.loc[eg].to_numpy(dtype=float), e_b.loc[eg].to_numpy(dtype=float)
    na, nb = n_a.loc[ng].to_numpy(dtype=float), n_b.loc[ng].to_numpy(dtype=float)

    def _ssmd(ev: np.ndarray, nv: np.ndarray) -> float:
        return float((np.mean(nv) - np.mean(ev)) / np.sqrt(np.var(nv, ddof=1) + np.var(ev, ddof=1)))

    obs_a, obs_b = _ssmd(ea, na), _ssmd(eb, nb)
    obs_diff = obs_a - obs_b

    rng = np.random.default_rng(42)
    ne, nn = len(ea), len(na)
    diffs = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        ie = rng.integers(0, ne, size=ne)
        in_ = rng.integers(0, nn, size=nn)
        diffs[b] = _ssmd(ea[ie], na[in_]) - _ssmd(eb[ie], nb[in_])

    ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5])
    # Two-sided bootstrap p-value
    p_two = float(2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0)))
    p_two = max(p_two, 1.0 / (n_boot + 1))
    return {
        "ssmd_a": obs_a,
        "ssmd_b": obs_b,
        "delta_ssmd": obs_diff,
        "ci95_lo": float(ci_lo),
        "ci95_hi": float(ci_hi),
        "boot_p": p_two,
    }


def main() -> None:
    RES_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load datasets (all cached!)
    ky = add_lib_standardized_target(pd.read_csv(DATA_DIR / "KY_q1_modeling_table.csv", low_memory=False), "KY")
    av = add_lib_standardized_target(pd.read_csv(DATA_DIR / "Avana_q1_modeling_table.csv", low_memory=False), "Avana")
    mz = pd.read_csv(DATA_DIR / "Munoz_q1_modeling_table.csv", low_memory=False)
    tl_feat, facs_feat = prepare_external_datasets()

    for d in (ky, av, mz, tl_feat, facs_feat):
        for f in CLEAN_26:
            if f in d.columns:
                d[f] = pd.to_numeric(d[f], errors="coerce")

    # 2. Collect all target 23-mers & 20-mers and stream official VBC-Score archive
    t23: set[str] = set()
    t20: set[str] = set()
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

    cov_audit = {
        "DeWeirdt_coding_vbc_coverage_pct": round(100.0 * tl_feat["vbc_score_official"].notna().mean(), 2),
        "FACS_vbc_coverage_pct": round(100.0 * facs_feat["vbc_score_official"].notna().mean(), 2),
        "Munoz_vbc_coverage_pct": round(100.0 * mz["vbc_score_official"].notna().mean(), 2),
        "KY_elig_vbc_coverage_pct": round(100.0 * ky.loc[ky["ko_eligible_train"] == True, "vbc_score_official"].notna().mean(), 2),
        "Avana_elig_vbc_coverage_pct": round(100.0 * av.loc[av["ko_eligible_train"] == True, "vbc_score_official"].notna().mean(), 2),
    }
    print(f"\nOfficial VBC-Score exact match coverage: {json.dumps(cov_audit)}", flush=True)

    # 3. Load frozen zero-leakage ME-XGBoost (DeWeirdt + FACS blocked!)
    me_ext = XGBRegressor()
    me_ext.load_model(MODEL_DIR / "q1_me_xgboost_em_clean_monol4.json")

    h2h_rows = []
    sig_rows = []
    iso_rows = []

    # =========================================================================
    # TIER 1: DeWeirdt 2022 A375 Tiling (Hsu2013, Chen2013, DeWeirdt2020)
    # 100% Out-of-Sample for ME-XGBoost, Official RS3 Seq+Target, AND VBC-Score!
    # =========================================================================
    print("\n=== TIER 1: DeWeirdt 2022 A375 Tiling (Exact Common Guides: ME-XGBoost vs RS3 vs VBC-Score) ===", flush=True)
    for screen_name, lfc_col, rs3_seq_col, rs3_st_col in [
        ("DeWeirdt2022_Hsu2013", "Hsu_2013_lfc", "RS3 Sequence Score (Hsu2013 tracr)", "RS3 Sequence (Hsu2013 tracr) + Target Score"),
        ("DeWeirdt2022_Chen2013", "Chen_2013_lfc", "RS3 Sequence Score (Chen2013 tracr)", "RS3 Sequence (Chen2013 tracr) + Target Score"),
        ("DeWeirdt2022_DeWeirdt2020", "DeWeirdt_2020_lfc", "RS3 Sequence Score (Chen2013 tracr)", "RS3 Sequence (Chen2013 tracr) + Target Score"),
    ]:
        cur = tl_feat.copy()
        cur["rs3_seq_matched"] = pd.to_numeric(cur[rs3_seq_col], errors="coerce")
        cur["pred_me_xgb"] = me_ext.predict(cur[CLEAN_26]).astype(np.float64)

        common = (
            (~cur["in_rs3_train_spacer"])
            & cur[lfc_col].notna()
            & cur[rs3_st_col].notna()
            & cur["vbc_score_official"].notna()
            & cur["Rule Set 2 score"].notna()
        )
        sub_both = cur[common].copy()
        ess_mask = sub_both["Category"] == "Essential"
        ess_df = sub_both[ess_mask].copy()
        y_obs = -pd.to_numeric(ess_df[lfc_col], errors="coerce").to_numpy(dtype=float)
        g_arr = ess_df["ensembl_gene_id"].astype(str).to_numpy()

        models = [
            ("Q1 ME-XGBoost (26-feat, Zero-Leakage)", "pred_me_xgb"),
            ("Official RS3 Seq+Target (Matched Tracr)", rs3_st_col),
            ("Official VBC-Score (Michlits 2020)", "vbc_score_official"),
            ("Official VBC 1D Bioscore-only", "vbc_bioscore_official"),
            ("Official RS3 Seq-only (Matched Tracr)", rs3_seq_col),
            ("Rule Set 2", "Rule Set 2 score"),
        ]
        for m_label, scol in models:
            st = evaluate_within_gene(y_obs, pd.to_numeric(ess_df[scol], errors="coerce").to_numpy(dtype=float), g_arr)
            st["ssmd_3guides"] = compute_ssmd_library_simulation(sub_both, scol, lfc_col, k_guides=3)
            st["ssmd_4guides"] = compute_ssmd_library_simulation(sub_both, scol, lfc_col, k_guides=4)
            h2h_rows.append({"tier": "Tier1_DeWeirdt2022_CommonVBC", "screen": screen_name, "model": m_label, **st})
            print(f"  [{screen_name}] {m_label:40s}: rho={st['within_gene_spearman_mean']:.4f}, med={st['within_gene_spearman_median']:.4f}, SSMD@3={st['ssmd_3guides']:.3f}, SSMD@4={st['ssmd_4guides']:.3f}", flush=True)

        # Formal paired Wilcoxon (within-gene rho) + 2,000x gene-bootstrap SSMD@3 & SSMD@4 tests!
        for comp_name, comp_col in [
            ("Official_RS3_SeqTarget", rs3_st_col),
            ("Official_VBC_Score", "vbc_score_official"),
            ("Official_RS3_SeqOnly", rs3_seq_col),
            ("Rule_Set_2", "Rule Set 2 score"),
        ]:
            w_res = paired_wilcoxon_rho(y_obs, ess_df["pred_me_xgb"].to_numpy(dtype=float), pd.to_numeric(ess_df[comp_col], errors="coerce").to_numpy(dtype=float), g_arr)
            b3 = paired_bootstrap_ssmd(sub_both, "pred_me_xgb", comp_col, lfc_col, k_guides=3, n_boot=2000)
            b4 = paired_bootstrap_ssmd(sub_both, "pred_me_xgb", comp_col, lfc_col, k_guides=4, n_boot=2000)
            sig_rows.append({
                "tier": "Tier1_DeWeirdt2022",
                "screen": screen_name,
                "comparison": f"Q1_ME_XGBoost_vs_{comp_name}",
                **w_res,
                "delta_ssmd3": b3["delta_ssmd"], "ssmd3_ci95_lo": b3["ci95_lo"], "ssmd3_ci95_hi": b3["ci95_hi"], "ssmd3_boot_p": b3["boot_p"],
                "delta_ssmd4": b4["delta_ssmd"], "ssmd4_ci95_lo": b4["ci95_lo"], "ssmd4_ci95_hi": b4["ci95_hi"], "ssmd4_boot_p": b4["boot_p"],
            })

        # Multi-isoform vs constitutive stratification (ME-XGBoost vs RS3 vs VBC-Score)
        g_stats = ess_df.groupby("ensembl_gene_id")["weighted_isoform_disruption_frac"].agg(["min", "max"])
        het_genes = set(g_stats[(g_stats["min"] < 0.85) & (g_stats["max"] >= 0.95)].index)
        hom_genes = set(ess_df["ensembl_gene_id"].unique()) - het_genes
        for strat_name, g_set in [("MultiIsoform_Spliced_Genes", het_genes), ("Constitutive_Uniform_Genes", hom_genes)]:
            ss = ess_df[ess_df["ensembl_gene_id"].isin(g_set)]
            ys = -pd.to_numeric(ss[lfc_col], errors="coerce").to_numpy(dtype=float)
            gs = ss["ensembl_gene_id"].astype(str).to_numpy()
            for m_label, scol in [
                ("Q1 ME-XGBoost (26-feat)", "pred_me_xgb"),
                ("Official RS3 Seq+Target", rs3_st_col),
                ("Official VBC-Score", "vbc_score_official"),
            ]:
                st = evaluate_within_gene(ys, pd.to_numeric(ss[scol], errors="coerce").to_numpy(dtype=float), gs)
                iso_rows.append({"screen": screen_name, "stratum": strat_name, "model": m_label, **st})

    # =========================================================================
    # TIER 4: Doench 2014 Human Cell-Surface FACS Protein KO (CD13, CD15, CD33)
    # =========================================================================
    print("\n=== TIER 4: Doench 2014 FACS Protein KO (Exact Common Guides: ME-XGBoost vs RS3 vs VBC-Score) ===", flush=True)
    facs_feat["pred_me_xgb"] = me_ext.predict(facs_feat[CLEAN_26]).astype(np.float64)
    crispor_tab = pd.read_csv(EXT_DIR / "doench2014-Hs.scores.tab", sep="\t")
    crispor_tab["sgRNA"] = crispor_tab["seq"].astype(str).str[:20].str.upper()
    facs_m = facs_feat.merge(crispor_tab[["sgRNA", "fusi"]].drop_duplicates("sgRNA"), on="sgRNA", how="left")

    ok_f = facs_m["scaled_lfc"].notna() & facs_m["vbc_score_official"].notna() & facs_m["rs3_hsu"].notna()
    sub_f = facs_m[ok_f].copy()
    y_facs = pd.to_numeric(sub_f["scaled_lfc"], errors="coerce").to_numpy(dtype=float)
    g_facs = sub_f["ensembl_gene_id"].astype(str).to_numpy()

    for m_label, scol in [
        ("Q1 ME-XGBoost (100% Unseen FACS Genes!)", "pred_me_xgb"),
        ("Official VBC-Score (NOTE: Doench in VBC train!)", "vbc_score_official"),
        ("Official RS3 Seq-only (NOTE: FACS in RS3 train!)", "rs3_hsu"),
        ("Official VBC 1D Bioscore-only", "vbc_bioscore_official"),
    ]:
        st = evaluate_within_gene(y_facs, pd.to_numeric(sub_f[scol], errors="coerce").to_numpy(dtype=float), g_facs)
        h2h_rows.append({"tier": "Tier4_Doench2014_FACS_CommonVBC", "screen": "CD13_CD15_CD33_FlowCytometry", "model": m_label, **st})
        print(f"  [FACS KO] {m_label:48s}: n={len(y_facs)}, rho={st['within_gene_spearman_mean']:.4f}, med={st['within_gene_spearman_median']:.4f}, global={st['global_spearman']:.4f}", flush=True)

    # =========================================================================
    # TIER 2: 159-Gene-Blind Muñoz 2016 Tiling (All 96 + 26 RS3-Unseen)
    # Note: Both RS3 (79/96) and VBC-Score trained on Muñoz 2016!
    # =========================================================================
    print("\n=== TIER 2: 159-Gene-Blind Muñoz 2016 (Exact Common Guides: ME-XGBoost vs RS3 vs VBC-Score) ===", flush=True)
    ky_e = ky[ky["ko_eligible_train"] == True].copy()
    av_e = av[av["ko_eligible_train"] == True].copy()
    pool = pd.concat([ky_e, av_e], ignore_index=True)

    mz_genes = set(mz["ensembl_gene_id"].dropna().astype(str))
    mz_syms = set(mz["Gene_&_entrez_id"].astype(str).str.replace(r"\s*\(\d+\)\s*$", "", regex=True).str.strip())
    pool_syms = pool["Gene_&_entrez_id"].astype(str).str.replace(r"\s*\(\d+\)\s*$", "", regex=True).str.strip()
    tr_mz = pool[~(pool["ensembl_gene_id"].astype(str).isin(mz_genes) | pool_syms.isin(mz_syms))].copy()
    assert not (set(tr_mz["ensembl_gene_id"].astype(str)) & mz_genes)

    me_mz = MixedEffectsXGBoost(CLEAN_26, use_mono=True, use_weights=True, n_em_iters=7, n_estimators=257).fit(tr_mz)
    mz_eval = mz[mz["primary_unique"] == True].copy()
    mz_eval["pred_me_xgb"] = me_mz.predict(mz_eval)

    common_mz = (
        (mz_eval["munoz_ko_eligible"] == True)
        & mz_eval["rs3_seq_target_matched"].notna()
        & mz_eval["vbc_score_official"].notna()
    )
    for sc_name, mask in [
        ("Munoz_All96_DepMatched_CommonVBC", common_mz),
        ("Munoz_26_RS3_Unseen_CommonVBC", common_mz & (~mz_eval["in_rs3_munoz_train_gene"].fillna(False))),
    ]:
        sub_m = mz_eval[mask].copy()
        ym = sub_m["munoz_ko_penetrance_raw"].to_numpy(dtype=float)
        gm = sub_m["ensembl_gene_id"].astype(str).to_numpy()
        for m_label, scol in [
            ("Q1 ME-XGBoost (100% Unseen Genes!)", "pred_me_xgb"),
            ("Official RS3 Seq+Target (Chen2013)", "rs3_seq_target_matched"),
            ("Official VBC-Score (NOTE: Munoz in VBC train!)", "vbc_score_official"),
            ("Official RS3 Seq-only (Chen2013)", "rs3_seq_matched"),
        ]:
            st = evaluate_within_gene(ym, pd.to_numeric(sub_m[scol], errors="coerce").to_numpy(dtype=float), gm)
            h2h_rows.append({"tier": "Tier2_Munoz2016_CommonVBC", "screen": sc_name, "model": m_label, **st})
            print(f"  [{sc_name}] {m_label:46s}: rho={st['within_gene_spearman_mean']:.4f}, med={st['within_gene_spearman_median']:.4f}, global={st['global_spearman']:.4f}", flush=True)

        for comp_name, comp_col in [("Official_RS3_SeqTarget", "rs3_seq_target_matched"), ("Official_VBC_Score", "vbc_score_official")]:
            w_res = paired_wilcoxon_rho(ym, sub_m["pred_me_xgb"].to_numpy(dtype=float), pd.to_numeric(sub_m[comp_col], errors="coerce").to_numpy(dtype=float), gm)
            sig_rows.append({"tier": "Tier2_Munoz2016", "screen": sc_name, "comparison": f"Q1_ME_XGBoost_vs_{comp_name}", **w_res})

    # =========================================================================
    # TIER 3: Whole-Genome 5-Fold Unseen-Gene Cross-Library (KY <-> Avana)
    # =========================================================================
    print("\n=== TIER 3: Whole-Genome 5-Fold Cross-Library (KY <-> Avana: ME-XGBoost vs RS3 vs VBC-Score) ===", flush=True)
    all_genes = np.array(sorted(set(ky_e["ensembl_gene_id"]) | set(av_e["ensembl_gene_id"])))
    rng = np.random.default_rng(42)
    fold_bins = np.array_split(rng.permutation(all_genes), 5)

    for src_name, src_df, dst_name, dst_df in [("KY", ky_e, "Avana", av_e), ("Avana", av_e, "KY", ky_e)]:
        oof = pd.Series(np.nan, index=dst_df.index, dtype=float)
        for test_genes in fold_bins:
            tset = set(test_genes)
            tr = src_df[~src_df["ensembl_gene_id"].isin(tset)]
            te = dst_df[dst_df["ensembl_gene_id"].isin(tset)]
            if te.empty:
                continue
            m_cv = MixedEffectsXGBoost(CLEAN_26, use_mono=True, use_weights=True, n_em_iters=6, n_estimators=240).fit(tr)
            oof.loc[te.index] = m_cv.predict(te)

        dst_eval = dst_df.copy()
        dst_eval["pred_me_xgb"] = oof
        common_c = dst_eval["pred_me_xgb"].notna() & dst_eval["rs3_seq_target_matched"].notna() & dst_eval["vbc_score_official"].notna()
        sub_all = dst_eval[common_c]
        for regime in ["ALL_DEPENDENT", "pan_essential", "cancer_specific_selective"]:
            sub = sub_all if regime == "ALL_DEPENDENT" else sub_all[sub_all["dependency_regime"] == regime]
            y_obs = sub["ko_penetrance_raw"].to_numpy(dtype=float)
            g_arr = sub["ensembl_gene_id"].astype(str).to_numpy()
            sc_tag = f"{src_name}_to_{dst_name}_{regime}"
            for m_label, scol in [
                ("Q1 ME-XGBoost (26-feat, Unseen Genes)", "pred_me_xgb"),
                ("Official RS3 Seq+Target (Matched Tracr)", "rs3_seq_target_matched"),
                ("Official VBC-Score (Michlits 2020)", "vbc_score_official"),
                ("Official RS3 Seq-only (Matched Tracr)", "rs3_seq_matched"),
            ]:
                st = evaluate_within_gene(y_obs, pd.to_numeric(sub[scol], errors="coerce").to_numpy(dtype=float), g_arr)
                h2h_rows.append({"tier": "Tier3_CrossLibrary_CommonVBC", "screen": sc_tag, "model": m_label, **st})
            for comp_name, comp_col in [("Official_RS3_SeqTarget", "rs3_seq_target_matched"), ("Official_VBC_Score", "vbc_score_official")]:
                w_res = paired_wilcoxon_rho(y_obs, sub["pred_me_xgb"].to_numpy(dtype=float), pd.to_numeric(sub[comp_col], errors="coerce").to_numpy(dtype=float), g_arr)
                sig_rows.append({"tier": "Tier3_CrossLibrary", "screen": sc_tag, "comparison": f"Q1_ME_XGBoost_vs_{comp_name}", **w_res})
            print(f"  [{sc_tag:36s}] ME-XGB={h2h_rows[-4]['within_gene_spearman_mean']:.4f}, RS3={h2h_rows[-3]['within_gene_spearman_mean']:.4f}, VBC={h2h_rows[-2]['within_gene_spearman_mean']:.4f}", flush=True)

    atomic_csv(pd.DataFrame(h2h_rows), RES_DIR / "phase7_vbc_rs3_head_to_head_all_tiers.csv")
    atomic_csv(pd.DataFrame(sig_rows), RES_DIR / "phase7_statistical_significance_tests.csv")
    atomic_csv(pd.DataFrame(iso_rows), RES_DIR / "phase7_vbc_isoform_stratification.csv")
    (AUDIT_DIR / "phase7_vbc_coverage_and_summary.json").write_text(json.dumps(cov_audit, indent=2) + "\n")
    print("\nPhase 7 complete! Saved VBC-Score + RS3 + paired significance benchmarks in Q1 Direction/results/", flush=True)


if __name__ == "__main__":
    main()
