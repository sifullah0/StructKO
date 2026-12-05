#!/usr/bin/env python3
"""Phase 4B: Complete 5-Layer Featurization & Benchmark on DeWeirdt 2022 Tiling + FACS KO.

Evaluates the frozen zero-leakage Q1 Universal Portable Model (which blocked all
DeWeirdt 2022 and Doench 2014 FACS genes prior to fitting!) across:
  - Tier 1: DeWeirdt et al. (Nat. Commun. 2022) A375 Tiling Screen (201 essential
    + 198 non-essential genes across Hsu2013, Chen2013, and DeWeirdt2020 tracrRNAs;
    removing RS3's ~6% training spacer overlap so EVERY model is 100% out-of-sample!).
    Computes within-gene Spearman, nDCG@3/5, Top-1 hit rate, AND 2/3/4-guide
    library SSMD separating essential vs. non-essential genes!
  - Tier 4: Doench 2014 Human Cell-Surface FACS Protein Knockout (ANPEP/CD13,
    FUT4/CD15, CD33 — direct antibody-staining protein loss, non-viability readout!).

Run with:
    conda run --no-capture-output -n crispr_score python "Q1 Direction/phase4_external_tiling_and_facs.py"
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
import tempfile
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from xgboost import XGBRegressor

ROOT = Path("/media/sifu/New Volume/projects/KY")
Q1_DIR = ROOT / "Q1 Direction"
DATA_DIR = Q1_DIR / "data"
EXT_DIR = Q1_DIR / "external_benchmarks"
MODEL_DIR = Q1_DIR / "models"
RES_DIR = Q1_DIR / "results"
CACHE_DIR = Q1_DIR / "cache_af_plddt"
INDELPHI_DIR = Path("/home/sifu/Desktop/software/inDelphi-model")

sys.path.insert(0, str(Q1_DIR))
from phase2_build_features import compute_guide_ensdb_features, load_ensdb_cds_models, load_optional_transcript_tpm
from phase3_train_and_ablate_ko_model import PORTABLE_L1_L5, evaluate_within_gene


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


INDELPHI_HELPER_CODE = r"""
import multiprocessing as mp
import sys
import warnings
warnings.filterwarnings("ignore")
import pandas as pd

sys.path.insert(0, "/home/sifu/Desktop/software/inDelphi-model")
import inDelphi

def _init_worker():
    warnings.filterwarnings("ignore")
    inDelphi.init_model(celltype="HCT116")

def _score_one(seq):
    pred_df, stats = inDelphi.predict(seq, 30)
    dels = pred_df[pred_df["Category"] == "del"]
    tot_del = float(dels["Predicted frequency"].sum())
    inframe = float(dels.loc[dels["Length"] % 3 == 0, "Predicted frequency"].sum() / tot_del) if tot_del > 0 else 0.0
    return (
        seq,
        float(stats["MHless del frequency"] / 100.0),
        float(stats["Frameshift frequency"] / 100.0),
        inframe,
        float(stats["1-bp ins frequency"] / 100.0),
    )

if __name__ == "__main__":
    in_txt, out_csv = sys.argv[1], sys.argv[2]
    with open(in_txt) as fh:
        seqs = [ln.strip() for ln in fh if ln.strip()]
    rows = []
    with mp.Pool(processes=4, initializer=_init_worker) as pool:
        for i, res in enumerate(pool.imap_unordered(_score_one, seqs, chunksize=64), 1):
            rows.append(res)
            if i % 5000 == 0 or i == len(seqs):
                print("  inDelphi 4-worker progress: {:,}/{:,}".format(i, len(seqs)), flush=True)
    pd.DataFrame(rows, columns=[
        "lindel_65mer", "MHless_fraction", "frameshift_frequency",
        "in_frame_deletion_fraction", "insertion_1bp_fraction",
    ]).to_csv(out_csv, index=False)
"""


def score_indelphi_65mers(unique_65mers: list[str]) -> dict[str, tuple[float, float, float, float]]:
    import subprocess
    cache_p = DATA_DIR / "external_indelphi_cache.csv"
    cached: dict[str, tuple[float, float, float, float]] = {}
    ind_cols = ["lindel_65mer", "MHless_fraction", "frameshift_frequency", "in_frame_deletion_fraction", "insertion_1bp_fraction"]

    # Seed from existing cache + KY/Avana/Munoz pre-scored 65-mers
    seed_files = [cache_p, ROOT / "KY_with_features_final.csv", ROOT / "Avana_with_features_final.csv", ROOT / "munoz_2016_hg38_mapped.csv"]
    target_set = set(unique_65mers)
    for sp in seed_files:
        if not sp.is_file():
            continue
        sdf = pd.read_csv(sp, usecols=ind_cols, low_memory=False).dropna(subset=ind_cols)
        sdf = sdf[sdf["lindel_65mer"].isin(target_set)].drop_duplicates("lindel_65mer")
        for r in sdf.itertuples(index=False):
            s_key = str(r.lindel_65mer)
            if s_key not in cached:
                cached[s_key] = (
                    float(r.MHless_fraction), float(r.frameshift_frequency),
                    float(r.in_frame_deletion_fraction), float(r.insertion_1bp_fraction),
                )

    todo = [s for s in unique_65mers if s not in cached and len(s) == 65 and set(s) <= {"A", "C", "G", "T"}]
    print(f"External 65-mers: {len(cached):,} pre-seeded from cache/libraries, {len(todo):,} remaining for inDelphi...", flush=True)
    if todo:
        in_txt = DATA_DIR / ".tmp_indelphi_todo.txt"
        out_tmp = DATA_DIR / ".tmp_indelphi_out.csv"
        helper_py = DATA_DIR / ".tmp_indelphi_worker.py"
        in_txt.write_text("\n".join(todo) + "\n")
        helper_py.write_text(INDELPHI_HELPER_CODE)
        try:
            subprocess.run(
                ["/home/sifu/miniconda3/envs/indelphi/bin/python", "-W", "ignore", str(helper_py), str(in_txt), str(out_tmp)],
                check=True,
            )
            ndf = pd.read_csv(out_tmp)
            for r in ndf.itertuples(index=False):
                cached[str(r.lindel_65mer)] = (
                    float(r.MHless_fraction), float(r.frameshift_frequency),
                    float(r.in_frame_deletion_fraction), float(r.insertion_1bp_fraction),
                )
        finally:
            for p in (in_txt, out_tmp, helper_py):
                if p.exists():
                    p.unlink()

        all_rows = [(k, *v) for k, v in cached.items()]
        atomic_csv(pd.DataFrame(all_rows, columns=ind_cols), cache_p)
    return cached


def fetch_alphafold_plddt_for_genes(target_genes: set[str]) -> dict[str, list[float]]:
    """Fetch per-residue AlphaFold pLDDT arrays (including multi-fragment & PDB fallback) across 8 threads via requests."""
    from concurrent.futures import ThreadPoolExecutor
    import threading
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    u_map_df = pd.read_csv(ROOT / "gene_to_uniprot_accession.csv")
    u_map_df["gid"] = u_map_df["gene_id_clean"].astype(str).str.split(".").str[0]
    gid_to_acc = u_map_df.drop_duplicates("gid").set_index("gid")["accession"].astype(str).to_dict()

    tls = threading.local()

    def _get_session() -> requests.Session:
        sess = getattr(tls, "session", None)
        if sess is None:
            sess = requests.Session()
            sess.headers.update({"User-Agent": "munoz-plddt-feature/1.0"})
            retry = Retry(total=4, backoff_factor=0.4, status_forcelist=[429, 500, 502, 503, 504])
            adapter = HTTPAdapter(max_retries=retry)
            sess.mount("https://", adapter)
            sess.mount("http://", adapter)
            tls.session = sess
        return sess

    def _fetch_one(gid: str) -> tuple[str, list[float] | None, bool]:
        session = _get_session()
        acc = gid_to_acc.get(gid, "").split("-")[0].strip()
        if not acc or acc == "nan":
            return gid, None, False
        cfile = CACHE_DIR / f"{acc}.json"
        if cfile.is_file():
            try:
                return gid, json.loads(cfile.read_text()), False
            except Exception:
                pass
        try:
            r = session.get(f"https://alphafold.ebi.ac.uk/api/prediction/{acc}", timeout=15)
            if not r.ok:
                return gid, None, False
            entries = r.json()
            if not isinstance(entries, list) or not entries:
                return gid, None, False
            frags = []
            max_end = 0
            for entry in entries:
                st = int(entry.get("sequenceStart") or entry.get("uniprotStart") or 1)
                en = int(entry.get("sequenceEnd") or entry.get("uniprotEnd") or 0)
                scores = None
                conf_url = entry.get("plddtDocUrl")
                if conf_url:
                    try:
                        r2 = session.get(conf_url, timeout=15)
                        if r2.ok:
                            conf = r2.json()
                            if isinstance(conf, list) and len(conf) == 1 and isinstance(conf[0], dict):
                                conf = conf[0]
                            if isinstance(conf, dict):
                                for k in ("confidenceScore", "confidence_score", "plddt"):
                                    if isinstance(conf.get(k), list):
                                        scores = [float(x) for x in conf[k]]
                                        break
                    except Exception:
                        scores = None
                if scores is None and entry.get("pdbUrl"):
                    r3 = session.get(entry["pdbUrl"], timeout=25)
                    if r3.ok:
                        scores = [float(ln[60:66]) for ln in r3.text.splitlines() if ln.startswith("ATOM") and ln[12:16].strip() == "CA"]
                if scores:
                    en = max(en, st + len(scores) - 1)
                    max_end = max(max_end, en)
                    frags.append((st, scores))
            if not frags or max_end <= 0:
                return gid, None, False
            tot_sum = np.zeros(max_end, dtype=np.float64)
            tot_cnt = np.zeros(max_end, dtype=np.int32)
            for st, sc in frags:
                idx0 = max(0, st - 1)
                ln_s = min(len(sc), max_end - idx0)
                tot_sum[idx0 : idx0 + ln_s] += np.asarray(sc[:ln_s], dtype=np.float64)
                tot_cnt[idx0 : idx0 + ln_s] += 1
            merged = [round(float(tot_sum[i] / tot_cnt[i]), 2) if tot_cnt[i] > 0 else 50.0 for i in range(max_end)]
            cfile.write_text(json.dumps(merged))
            return gid, merged, True
        except Exception:
            return gid, None, False

    plddt_by_gene: dict[str, list[float]] = {}
    fetched = 0
    with ThreadPoolExecutor(max_workers=4) as ex:
        for gid, arr, is_new in ex.map(_fetch_one, sorted(target_genes)):
            if arr:
                plddt_by_gene[gid] = arr
                if is_new:
                    fetched += 1
    print(f"AlphaFold pLDDT ready for {len(plddt_by_gene)}/{len(target_genes)} external genes (newly fetched={fetched})", flush=True)
    return plddt_by_gene


def compute_legacy_ensdb_and_plddt(
    df: pd.DataFrame,
    gene_models: dict[str, dict],
    plddt_by_gene: dict[str, list[float]],
) -> pd.DataFrame:
    """Compute legacy EnsDb architecture columns + plddt_at_cut consistently for external datasets."""
    n = len(df)
    rel_exon = np.full(n, np.nan, dtype=np.float32)
    rel_pos_in_exon = np.full(n, np.nan, dtype=np.float32)
    log_splice_dist = np.zeros(n, dtype=np.float32)
    dist_last_jxn = np.full(n, np.nan, dtype=np.float32)
    ctdf = np.zeros(n, dtype=np.float32)
    plddt_cut = np.full(n, np.nan, dtype=np.float32)

    gids = df["ensembl_gene_id"].astype(str).str.split(".").str[0].to_numpy()
    cuts = pd.to_numeric(df["cut_pos_1based"], errors="coerce").to_numpy()

    # Precompute all unique CDS exon boundaries per gene
    bounds_by_gene: dict[str, np.ndarray] = {}
    for gid, gm in gene_models.items():
        bset = set()
        for iso in gm["isoforms"]:
            for bs, be in iso["blocks"]:
                bset.add(bs)
                bset.add(be)
        bounds_by_gene[gid] = np.array(sorted(bset), dtype=np.int64)

    for i in range(n):
        gid = gids[i]
        cut = cuts[i]
        gm = gene_models.get(gid)
        if gm is None or not np.isfinite(cut):
            continue
        cut_i = int(cut)
        strand = gm["strand"]
        isos = gm["isoforms"]

        hits = sum(1 for iso in isos if any(bs <= cut_i <= be for bs, be in iso["blocks"]))
        ctdf[i] = hits / len(isos)

        b_arr = bounds_by_gene.get(gid)
        if b_arr is not None and len(b_arr) > 0:
            log_splice_dist[i] = float(np.log1p(np.min(np.abs(b_arr - cut_i))))

        can = gm["canon"]
        blocks = can["blocks"]
        n_blk = len(blocks)
        cum_nt = 0
        hit_blk_idx = None
        hit_offset = None
        for b_idx, (bs, be) in enumerate(blocks):
            w_b = be - bs + 1
            if bs <= cut_i <= be:
                hit_blk_idx = b_idx
                within = (cut_i - bs) if strand == 1 else (be - cut_i)
                hit_offset = cum_nt + within
                ew = max(1, w_b)
                rel_pos_in_exon[i] = float(np.clip(within / ew, 0.0, 1.0))
                break
            cum_nt += w_b

        if hit_blk_idx is not None:
            rel_exon[i] = float((hit_blk_idx + 1) / n_blk)
            last_jxn = can["cds_len"] - (blocks[-1][1] - blocks[-1][0] + 1)
            dist_last_jxn[i] = float(max(0, last_jxn - hit_offset))
            aa_idx = int(hit_offset // 3)
            parr = plddt_by_gene.get(gid)
            if parr is not None and 0 <= aa_idx < len(parr):
                plddt_cut[i] = float(parr[aa_idx])
        else:
            rel_exon[i] = 0.0
            rel_pos_in_exon[i] = 0.5

    return pd.DataFrame({
        "rel_exon": rel_exon,
        "rel_pos_in_exon": rel_pos_in_exon,
        "log_splice_dist": log_splice_dist,
        "distance_to_last_junction": dist_last_jxn,
        "coding_transcript_disruption_fraction": ctdf,
        "plddt_at_cut": plddt_cut,
    })


def build_gene_l5_lookup() -> pd.DataFrame:
    cols = ["ensembl_gene_id", "loeuf", "protein_complex_membership", "ppi_core_number", "max_paralog_identity", "paralog_buffer_mean"]
    ky_g = pd.read_csv(ROOT / "KY_with_features_final.csv", usecols=cols, low_memory=False).drop_duplicates("ensembl_gene_id")
    av_g = pd.read_csv(ROOT / "Avana_with_features_final.csv", usecols=cols, low_memory=False).drop_duplicates("ensembl_gene_id")
    lut = pd.concat([ky_g, av_g], ignore_index=True).drop_duplicates("ensembl_gene_id")
    lut["ensembl_gene_id"] = lut["ensembl_gene_id"].astype(str).str.split(".").str[0]
    return lut.drop_duplicates("ensembl_gene_id").set_index("ensembl_gene_id")


def assemble_external_features(
    base_df: pd.DataFrame,
    rs3_seq_col: str,
    gene_models: dict[str, dict],
    tpm_info,
    plddt_by_gene: dict[str, list[float]],
    indelphi_map: dict,
    l5_lut: pd.DataFrame,
) -> pd.DataFrame:
    df = base_df.copy()
    df["rs3_seq_matched"] = pd.to_numeric(df[rs3_seq_col], errors="coerce")

    # Map inDelphi
    s65 = df["lindel_65mer"].fillna("").astype(str)
    ind_vals = [indelphi_map.get(s, (np.nan, np.nan, np.nan, np.nan)) for s in s65]
    ind_df = pd.DataFrame(ind_vals, columns=[
        "MHless_fraction", "frameshift_frequency", "in_frame_deletion_fraction",
        "insertion_1bp_fraction",
    ], index=df.index)

    leg_ens = compute_legacy_ensdb_and_plddt(df, gene_models, plddt_by_gene)
    leg_ens.index = df.index
    new_ens = compute_guide_ensdb_features(df, gene_models, tpm_info)
    new_ens.index = df.index

    inframe = ind_df["in_frame_deletion_fraction"]
    plddt_norm = leg_ens["plddt_at_cut"] / 100.0
    cons = pd.to_numeric(df["conservation_score"], errors="coerce")
    pfam = pd.to_numeric(df["pfam_domain_binary"], errors="coerce")
    nmd_esc = new_ens["nmd_escape_55nt_flag"]

    bio_df = pd.DataFrame({
        "inframe_x_plddt": inframe * plddt_norm,
        "inframe_x_disordered": inframe * (1.0 - plddt_norm),
        "inframe_x_conservation": inframe * cons,
        "inframe_x_pfam": inframe * pfam,
        "frameshift_x_nmd_competent": (1.0 - inframe) * (1.0 - nmd_esc),
    }, index=df.index)

    g_clean = df["ensembl_gene_id"].astype(str).str.split(".").str[0]
    l5_df = l5_lut.reindex(g_clean).reset_index(drop=True)
    l5_df.index = df.index

    out = pd.concat([df, ind_df, leg_ens, new_ens, bio_df, l5_df], axis=1)
    return out


def compute_ssmd_library_simulation(
    df: pd.DataFrame, score_col: str, lfc_col: str, k_guides: int = 4
) -> float:
    """Reproduce DeWeirdt et al. 2022 Fig. 2f SSMD between 201 essential and 198 non-essential genes."""
    sub = df[df["Category"].isin(["Essential", "Non-essential"]) & df[score_col].notna() & df[lfc_col].notna()].copy()
    picked = sub.sort_values(score_col, ascending=False).groupby(["Category", "ensembl_gene_id"]).head(k_guides)
    gene_means = picked.groupby(["Category", "ensembl_gene_id"])[lfc_col].mean()
    ess = gene_means.loc["Essential"].to_numpy(dtype=float)
    non = gene_means.loc["Non-essential"].to_numpy(dtype=float)
    # SSMD = (mu_ne - mu_e) / sqrt(var_ne + var_e)
    return float((np.mean(non) - np.mean(ess)) / np.sqrt(np.var(non, ddof=1) + np.var(ess, ddof=1)))


def main() -> None:
    RES_DIR.mkdir(parents=True, exist_ok=True)
    tl_base = pd.read_csv(DATA_DIR / "DeWeirdt2022_hg38_base.csv", low_memory=False)
    facs_base = pd.read_csv(DATA_DIR / "Doench2014_FACS_hg38_base.csv", low_memory=False)

    # Filter DeWeirdt to remove any spacer seen in RS3 training (exact DeWeirdt 2022 Fig. 2b protocol!)
    tr_ess_sp = set((EXT_DIR / "training_essential_guides_v1.txt").read_text().splitlines())
    tr_non_sp = set((EXT_DIR / "training_nonessential_guides_v1.txt").read_text().splitlines())
    seen_spacers = {s.strip().upper() for s in (tr_ess_sp | tr_non_sp) if s.strip()}
    tl_base["in_rs3_train_spacer"] = tl_base["sgRNA"].astype(str).isin(seen_spacers)

    # Compute RS3 sequence + target for FACS using rs3 conda env via quick subprocess if needed
    facs_rs3_p = DATA_DIR / "Doench2014_FACS_rs3_scores.csv"
    if not facs_rs3_p.is_file():
        import subprocess
        cmd = [
            "/home/sifu/miniconda3/envs/rs3/bin/python", "-c",
            (
                "import pandas as pd; from rs3.seq import predict_seq; "
                f"d=pd.read_csv('{DATA_DIR / 'Doench2014_FACS_hg38_base.csv'}'); "
                "s=d['rs3_30mer'].astype(str).tolist(); "
                "d['rs3_hsu']=predict_seq(s, sequence_tracr='Hsu2013', n_jobs=2); "
                f"d[['row_id','rs3_hsu']].to_csv('{facs_rs3_p}', index=False)"
            ),
        ]
        subprocess.run(cmd, check=True)
    facs_rs3 = pd.read_csv(facs_rs3_p)
    facs_base["rs3_hsu"] = facs_rs3["rs3_hsu"]

    # Collect unique 65-mers across DeWeirdt Essential + Non-essential (top/sampled or all coding!) & FACS
    coding_tl = tl_base[tl_base["Category"].isin(["Essential", "Non-essential"])].copy()
    u65 = sorted(set(coding_tl["lindel_65mer"].dropna().astype(str)) | set(facs_base["lindel_65mer"].dropna().astype(str)))
    indelphi_map = score_indelphi_65mers(u65)

    ext_genes = set(coding_tl["ensembl_gene_id"].dropna().astype(str)) | set(facs_base["ensembl_gene_id"].dropna().astype(str))
    gene_models = load_ensdb_cds_models(ext_genes)
    tpm_info = load_optional_transcript_tpm()
    # Fetch AlphaFold pLDDT for all 399 DeWeirdt Essential + Non-essential genes + 3 FACS genes
    plddt_by_gene = fetch_alphafold_plddt_for_genes(ext_genes)
    l5_lut = build_gene_l5_lookup()

    # Load frozen zero-leakage Universal Portable KO Model
    model_port = XGBRegressor()
    model_port.load_model(MODEL_DIR / "q1_universal_portable_l1_l5.json")

    results = []

    # --- TIER 1: DeWeirdt 2022 A375 Tiling (Hsu2013, Chen2013, DeWeirdt2020 screens!) ---
    for screen_name, lfc_col, rs3_seq_col, rs3_st_col in [
        ("DeWeirdt2022_Hsu2013", "Hsu_2013_lfc", "RS3 Sequence Score (Hsu2013 tracr)", "RS3 Sequence (Hsu2013 tracr) + Target Score"),
        ("DeWeirdt2022_Chen2013", "Chen_2013_lfc", "RS3 Sequence Score (Chen2013 tracr)", "RS3 Sequence (Chen2013 tracr) + Target Score"),
        ("DeWeirdt2022_DeWeirdt2020", "DeWeirdt_2020_lfc", "RS3 Sequence Score (Chen2013 tracr)", "RS3 Sequence (Chen2013 tracr) + Target Score"),
    ]:
        feat_df = assemble_external_features(coding_tl, rs3_seq_col, gene_models, tpm_info, plddt_by_gene, indelphi_map, l5_lut)
        for f in PORTABLE_L1_L5:
            feat_df[f] = pd.to_numeric(feat_df[f], errors="coerce")
        feat_df["pred_q1_portable"] = model_port.predict(feat_df[PORTABLE_L1_L5])

        # Unseen spacers in Essential genes (exact DeWeirdt 2022 Fig. 2b benchmark!)
        unseen_ess = feat_df[(feat_df["Category"] == "Essential") & (~feat_df["in_rs3_train_spacer"]) & feat_df[rs3_st_col].notna() & feat_df[lfc_col].notna()].copy()
        y_obs = -pd.to_numeric(unseen_ess[lfc_col], errors="coerce").to_numpy(dtype=float)
        g_arr = unseen_ess["ensembl_gene_id"].astype(str).to_numpy()

        unseen_both = feat_df[(~feat_df["in_rs3_train_spacer"]) & feat_df[rs3_st_col].notna() & feat_df[lfc_col].notna()].copy()
        for m_label, scol in [
            ("Q1 Universal 5-Layer KO (Zero-Leakage)", "pred_q1_portable"),
            ("Official RS3 Seq+Target (Matched Tracr)", rs3_st_col),
            ("Official RS3 Seq-only (Matched Tracr)", rs3_seq_col),
            ("Rule Set 2", "Rule Set 2 score"),
        ]:
            m_stats = evaluate_within_gene(y_obs, pd.to_numeric(unseen_ess[scol], errors="coerce").to_numpy(dtype=float), g_arr)
            m_stats["ssmd_3guides"] = compute_ssmd_library_simulation(unseen_both, scol, lfc_col, k_guides=3)
            m_stats["ssmd_4guides"] = compute_ssmd_library_simulation(unseen_both, scol, lfc_col, k_guides=4)
            results.append({"tier": "Tier1_DeWeirdt2022_Tiling", "screen": screen_name, "model": m_label, **m_stats})
            print(f"[{screen_name}] {m_label:42s}: within_rho_mean={m_stats['within_gene_spearman_mean']:.4f}, med={m_stats['within_gene_spearman_median']:.4f}, SSMD@4={m_stats['ssmd_4guides']:.3f}", flush=True)

    # --- TIER 4: Doench 2014 Human Cell-Surface FACS Protein Knockout (ANPEP, FUT4, CD33) ---
    facs_feat = assemble_external_features(facs_base, "rs3_hsu", gene_models, tpm_info, plddt_by_gene, indelphi_map, l5_lut)
    for f in PORTABLE_L1_L5:
        facs_feat[f] = pd.to_numeric(facs_feat[f], errors="coerce")
    facs_feat["pred_q1_portable"] = model_port.predict(facs_feat[PORTABLE_L1_L5])

    # Merge CRISPOR baselines from doench2014-Hs.scores.tab by 20-mer sequence
    crispor_tab = pd.read_csv(EXT_DIR / "doench2014-Hs.scores.tab", sep="\t")
    crispor_tab["sgRNA"] = crispor_tab["seq"].astype(str).str[:20].str.upper()
    facs_m = facs_feat.merge(crispor_tab[["sgRNA", "fusi", "crisprScan", "wang", "chariRaw"]].drop_duplicates("sgRNA"), on="sgRNA", how="left")
    ok_f = facs_m["scaled_lfc"].notna() & facs_m["lindel_65mer"].notna()
    sub_f = facs_m[ok_f].copy()

    for m_label, scol in [
        ("Q1 Universal 5-Layer KO (100% Unseen FACS Genes!)", "pred_q1_portable"),
        ("RS3 Seq-only (Hsu2013; NOTE: FACS in RS3 train!)", "rs3_hsu"),
        ("Rule Set 2 / Fusi (NOTE: trained on Doench2014!)", "fusi"),
        ("CRISPRscan (Moreno-Mateos, out-of-sample)", "crisprScan"),
        ("Wang SVM (out-of-sample)", "wang"),
    ]:
        if scol in sub_f.columns and sub_f[scol].notna().sum() >= 500:
            v_mask = sub_f[scol].notna()
            y_facs = pd.to_numeric(sub_f.loc[v_mask, "scaled_lfc"], errors="coerce").to_numpy(dtype=float)
            g_facs = sub_f.loc[v_mask, "ensembl_gene_id"].astype(str).to_numpy()
            f_stats = evaluate_within_gene(y_facs, pd.to_numeric(sub_f.loc[v_mask, scol], errors="coerce").to_numpy(dtype=float), g_facs)
            results.append({"tier": "Tier4_Doench2014_FACS_ProteinKO", "screen": "CD13_CD15_CD33_FlowCytometry", "model": m_label, **f_stats})
            print(f"[FACS Protein KO] {m_label:50s}: n={len(y_facs)}, within_rho_mean={f_stats['within_gene_spearman_mean']:.4f}, med={f_stats['within_gene_spearman_median']:.4f}, global_rho={f_stats['global_spearman']:.4f}", flush=True)

    atomic_csv(pd.DataFrame(results), RES_DIR / "phase4_external_tiling_and_facs_results.csv")
    print(f"\nSaved Phase 4 results -> {RES_DIR / 'phase4_external_tiling_and_facs_results.csv'}", flush=True)


if __name__ == "__main__":
    main()
