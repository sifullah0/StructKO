#!/usr/bin/env python3
"""Phase 2: Build 5-Layer Mechanistic Functional-KO Features & Unified Q1 Tables.

Adds Layer 3 (Post-AlphaFold 3D Bioscore interactions) and Layer 4 (TSL1-verified
high-confidence isoform disruption, optional lineage-TPM isoform disruption,
explicit 55-nt NMD escape zone, 3'-tail truncation risk, and downstream in-frame
ATG translation re-initiation risk from EnsDb v110 protein sequences & domains),
and merges Phase-0 tracrRNA-matched RS3 scores + Phase-1 clean KO targets into:
  - Q1 Direction/data/KY_q1_modeling_table.csv
  - Q1 Direction/data/Avana_q1_modeling_table.csv
  - Q1 Direction/data/Munoz_q1_modeling_table.csv

Run with:
    conda run --no-capture-output -n crispr_score python "Q1 Direction/phase2_build_features.py"
"""

from __future__ import annotations

import gc
import json
import os
import sqlite3
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/media/sifu/New Volume/projects/KY")
DOWNLOADS = Path("/home/sifu/Downloads")
Q1_DIR = ROOT / "Q1 Direction"
DATA_DIR = Q1_DIR / "data"
AUDIT_DIR = Q1_DIR / "audits"
ENSDB_PATH = Path("/home/sifu/.cache/R/AnnotationHub/EnsDb.Hsapiens.v110.sqlite")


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


def load_ensdb_cds_models(target_genes: set[str]) -> dict[str, dict]:
    """Load CDS intervals, TSL support, canonical status, protein sequences, and first domain start for target Ensembl genes."""
    print(f"Loading EnsDb v110 CDS/TSL/protein architecture for {len(target_genes):,} genes...", flush=True)
    conn = sqlite3.connect(f"file:{ENSDB_PATH}?mode=ro", uri=True)

    q_tx = """
    SELECT t.gene_id, g.seq_strand, t.tx_id, t.tx_cds_seq_start, t.tx_cds_seq_end,
           t.tx_support_level, t.tx_is_canonical
    FROM tx t
    JOIN gene g ON t.gene_id = g.gene_id
    WHERE t.tx_biotype = 'protein_coding'
      AND t.tx_cds_seq_start IS NOT NULL
      AND t.tx_cds_seq_end IS NOT NULL
    """
    tx_df = pd.read_sql_query(q_tx, conn)
    tx_df["gene_id"] = tx_df["gene_id"].astype(str).str.split(".").str[0]
    tx_df = tx_df[tx_df["gene_id"].isin(target_genes)].copy()
    valid_tx_ids = set(tx_df["tx_id"].astype(str))

    q_ex = """
    SELECT t2e.tx_id, e.exon_seq_start, e.exon_seq_end
    FROM tx2exon t2e
    JOIN exon e ON t2e.exon_id = e.exon_id
    """
    ex_df = pd.read_sql_query(q_ex, conn)
    ex_df = ex_df[ex_df["tx_id"].isin(valid_tx_ids)].copy()

    q_prot = "SELECT tx_id, protein_id, protein_sequence FROM protein"
    prot_df = pd.read_sql_query(q_prot, conn)
    prot_df = prot_df[prot_df["tx_id"].isin(valid_tx_ids)].copy()
    valid_prot_ids = set(prot_df["protein_id"].astype(str))

    q_dom = "SELECT protein_id, prot_dom_start FROM protein_domain WHERE protein_domain_source = 'pfam'"
    dom_df = pd.read_sql_query(q_dom, conn)
    dom_df = dom_df[dom_df["protein_id"].isin(valid_prot_ids)].copy()
    conn.close()

    first_dom_by_prot = dom_df.groupby("protein_id")["prot_dom_start"].min().to_dict()
    prot_by_tx = {}
    for row in prot_df.itertuples(index=False):
        prot_by_tx[str(row.tx_id)] = (
            str(row.protein_sequence or ""),
            int(first_dom_by_prot.get(str(row.protein_id), 999999)),
        )

    ex_by_tx: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for row in ex_df.itertuples(index=False):
        ex_by_tx[str(row.tx_id)].append((int(row.exon_seq_start), int(row.exon_seq_end)))

    # Assemble per-gene structure
    gene_models: dict[str, dict] = {}
    for gid, grp in tx_df.groupby("gene_id", sort=False):
        strand = int(grp["seq_strand"].iloc[0])  # 1 or -1
        isoforms = []
        canon_model = None
        best_len = -1
        for r in grp.itertuples(index=False):
            tid = str(r.tx_id)
            cs, ce = int(r.tx_cds_seq_start), int(r.tx_cds_seq_end)
            cds_blocks = []
            for es, ee in ex_by_tx.get(tid, ()):
                bs, be = max(es, cs), min(ee, ce)
                if bs <= be:
                    cds_blocks.append((bs, be))
            if not cds_blocks:
                continue
            # Sort in 5' -> 3' coding direction
            cds_blocks.sort(key=lambda x: x[0], reverse=(strand == -1))
            cds_len = sum(be - bs + 1 for bs, be in cds_blocks)
            tsl = pd.to_numeric(r.tx_support_level, errors="coerce")
            tsl_int = int(tsl) if np.isfinite(tsl) else 5
            is_can = int(pd.to_numeric(r.tx_is_canonical, errors="coerce") or 0) == 1
            # Evidence weight when bulk transcript TPM is absent: canonical=1.0, TSL1=0.65, TSL2/3=0.20, TSL4/5=0.03
            ev_wt = 1.0 if is_can else (0.65 if tsl_int == 1 else (0.20 if tsl_int in (2, 3) else 0.03))
            pseq, first_dom = prot_by_tx.get(tid, ("", 999999))
            iso_obj = {
                "tx_id": tid,
                "blocks": cds_blocks,
                "cds_len": cds_len,
                "tsl": tsl_int,
                "is_can": is_can,
                "ev_wt": ev_wt,
                "pseq": pseq,
                "first_dom": first_dom,
            }
            isoforms.append(iso_obj)
            if is_can or (canon_model is None and cds_len > best_len) or (not canon_model["is_can"] and cds_len > best_len):
                canon_model = iso_obj
                best_len = cds_len

        if isoforms:
            gene_models[gid] = {"strand": strand, "isoforms": isoforms, "canon": canon_model}
    print(f"  Built EnsDb CDS models for {len(gene_models):,}/{len(target_genes):,} genes", flush=True)
    return gene_models


def load_optional_transcript_tpm(
    allowed_tx_ids: set[str] | None = None,
) -> tuple[dict[str, float], dict[str, dict[str, float]]] | None:
    """Stream DepMap 25Q3 transcript-level TPM CSV in low-RAM chunks (caching compact summary to disk)."""
    import pickle

    cache_p = DATA_DIR / "depmap_transcript_tpm_cache.pkl"
    if cache_p.is_file():
        with open(cache_p, "rb") as fh:
            cached = pickle.load(fh)
        print(f"Loaded cached DepMap RNA-seq transcript TPM summary: {len(cached[0]):,} ENSTs across {len(cached[1])} lineages", flush=True)
        return cached

    candidates = [
        ROOT / "OmicsExpressionTranscriptTPMLogp1HumanAllGenesStranded.csv",
        ROOT / "OmicsExpressionTranscriptTPMLogp1Stranded.csv",
        DOWNLOADS / "OmicsExpressionTranscriptTPMLogp1HumanAllGenesStranded.csv",
        DOWNLOADS / "OmicsExpressionTranscriptTPMLogp1Stranded.csv",
    ]
    tx_csv = next((p for p in candidates if p.is_file()), None)
    if tx_csv is None:
        return None

    print(f"Streaming DepMap RNA-seq transcript TPM file: {tx_csv.name}...", flush=True)
    models_p = DOWNLOADS / "Model.csv" if (DOWNLOADS / "Model.csv").is_file() else ROOT / "Model.csv"
    mod = pd.read_csv(models_p, usecols=["ModelID", "OncotreeLineage"], low_memory=False).dropna()
    m_to_lin = mod.set_index("ModelID")["OncotreeLineage"].astype(str).to_dict()

    # Load all protein-coding ENST IDs from EnsDb v110 if not provided, keeping RAM < 300 MB!
    if allowed_tx_ids is None:
        conn = sqlite3.connect(f"file:{ENSDB_PATH}?mode=ro", uri=True)
        allowed_tx_ids = set(
            pd.read_sql_query(
                "SELECT tx_id FROM tx WHERE tx_biotype = 'protein_coding' AND tx_cds_seq_start IS NOT NULL",
                conn,
            )["tx_id"].astype(str)
        )
        conn.close()

    with open(tx_csv, "r", encoding="utf-8") as fh:
        hdr = fh.readline().rstrip("\r\n").split(",")

    col_pos = {c: i for i, c in enumerate(hdr)}
    mid_i = col_pos["ModelID"]
    def_i = col_pos.get("IsDefaultEntryForModel", -1)
    first_tx_i = next(i for i, c in enumerate(hdr) if "ENST" in c)

    rel_tx_indices, clean_ids = [], []
    for i in range(first_tx_i, len(hdr)):
        c = hdr[i]
        if "ENST" not in c:
            continue
        cid = c.split("(")[-1].rstrip(")").split(".")[0].strip() if "(" in c else c.split(".")[0].strip()
        if cid in allowed_tx_ids:
            rel_tx_indices.append(i - first_tx_i)
            clean_ids.append(cid)

    n_tx = len(rel_tx_indices)
    rel_idx_arr = np.asarray(rel_tx_indices, dtype=np.int64)
    print(f"  Matched {n_tx:,} protein-coding ENST columns out of {len(hdr):,} (C-speed line streaming)...", flush=True)
    if n_tx == 0:
        return None

    pan_sum = np.zeros(n_tx, dtype=np.float64)
    pan_cnt = np.zeros(n_tx, dtype=np.int64)
    lin_sums: dict[str, np.ndarray] = {}
    lin_cnts: dict[str, np.ndarray] = {}
    lin_rows: dict[str, int] = defaultdict(int)
    seen_models: set[str] = set()
    n_expected_rest = len(hdr) - first_tx_i

    with open(tx_csv, "r", encoding="utf-8") as fh:
        _ = fh.readline()  # skip header
        for line_no, line in enumerate(fh, start=1):
            parts = line.split(",", first_tx_i)
            if len(parts) <= first_tx_i:
                continue
            if def_i >= 0 and parts[def_i].strip().lower() not in {"true", "1", "yes"}:
                continue
            mid = parts[mid_i].strip()
            if not mid or mid in seen_models:
                continue
            seen_models.add(mid)

            # C-speed parsing of all numeric columns after metadata prefix
            rest_str = parts[first_tx_i]
            vals_all = np.fromstring(rest_str, sep=",", dtype=np.float32)
            if len(vals_all) != n_expected_rest:
                # Fallback for any row containing empty/NA cells
                toks = rest_str.rstrip("\r\n").split(",")
                vals_coding = np.array(
                    [float(toks[idx]) if idx < len(toks) and toks[idx] != "" else np.nan for idx in rel_tx_indices],
                    dtype=np.float32,
                )
            else:
                vals_coding = vals_all[rel_idx_arr]

            vals = np.clip(np.power(2.0, vals_coding) - 1.0, 0.0, None)
            finite = np.isfinite(vals)
            vals_z = np.where(finite, vals, 0.0)
            pan_sum += vals_z
            pan_cnt += finite

            lin = m_to_lin.get(mid, "")
            if lin:
                if lin not in lin_sums:
                    lin_sums[lin] = np.zeros(n_tx, dtype=np.float64)
                    lin_cnts[lin] = np.zeros(n_tx, dtype=np.int64)
                lin_sums[lin] += vals_z
                lin_cnts[lin] += finite
                lin_rows[lin] += 1

            if len(seen_models) % 400 == 0:
                print(f"    Streamed {len(seen_models):,} unique default cell lines...", flush=True)

    pan_mean = np.where(pan_cnt > 0, pan_sum / np.maximum(pan_cnt, 1), 0.0)
    pan_map = dict(zip(clean_ids, pan_mean.astype(np.float32).tolist()))

    lin_maps: dict[str, dict[str, float]] = {}
    for lin, n_l in sorted(lin_rows.items()):
        if n_l >= 15:
            lm = np.where(lin_cnts[lin] > 0, lin_sums[lin] / np.maximum(lin_cnts[lin], 1), 0.0)
            lin_maps[lin] = dict(zip(clean_ids, lm.astype(np.float32).tolist()))

    result = (pan_map, lin_maps)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(cache_p, "wb") as fh:
        pickle.dump(result, fh, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"  Cached DepMap RNA-seq transcript TPM summary ({len(seen_models):,} models, {len(pan_map):,} ENSTs, {len(lin_maps)} major lineages) -> {cache_p.name}", flush=True)
    return result


def compute_guide_ensdb_features(
    df: pd.DataFrame,
    gene_models: dict[str, dict],
    tpm_info: tuple[dict[str, float], dict[str, dict[str, float]]] | None,
) -> pd.DataFrame:
    n = len(df)
    tsl1_frac = np.zeros(n, dtype=np.float32)
    ev_iso_frac = np.zeros(n, dtype=np.float32)
    min_lin_iso_frac = np.zeros(n, dtype=np.float32)
    canon_hit = np.zeros(n, dtype=np.float32)
    n_tsl1_log = np.zeros(n, dtype=np.float32)
    cds_5p_frac = np.full(n, np.nan, dtype=np.float32)
    cds_3p_tail_risk = np.zeros(n, dtype=np.float32)
    nmd_escape_55nt = np.zeros(n, dtype=np.float32)
    alt_atg_risk = np.zeros(n, dtype=np.float32)

    gids = df["ensembl_gene_id"].astype(str).str.split(".").str[0].to_numpy()
    cuts = pd.to_numeric(df["cut_pos_1based"], errors="coerce").to_numpy()

    for i in range(n):
        gid = gids[i]
        cut = cuts[i]
        gm = gene_models.get(gid)
        if gm is None or not np.isfinite(cut):
            continue
        cut_i = int(cut)
        strand = gm["strand"]
        isos = gm["isoforms"]

        tsl1_total = 0
        tsl1_hit = 0
        w_total = 0.0
        w_hit = 0.0
        hit_flags = []

        for iso in isos:
            is_hit = any(bs <= cut_i <= be for bs, be in iso["blocks"])
            hit_flags.append(is_hit)
            if iso["tsl"] == 1 or iso["is_can"]:
                tsl1_total += 1
                if is_hit:
                    tsl1_hit += 1
            if tpm_info is not None:
                wt = float(tpm_info[0].get(iso["tx_id"], 0.0))
            else:
                wt = iso["ev_wt"]
            w_total += wt
            if is_hit:
                w_hit += wt

        n_tsl1_log[i] = float(np.log1p(tsl1_total))
        t_frac = (tsl1_hit / tsl1_total) if tsl1_total > 0 else (sum(hit_flags) / len(isos))
        tsl1_frac[i] = t_frac
        ev_frac = (w_hit / w_total) if w_total > 1e-6 else t_frac
        ev_iso_frac[i] = ev_frac

        if tpm_info is not None:
            lin_fracs = []
            for lin_map in tpm_info[1].values():
                ltot = sum(lin_map.get(iso["tx_id"], 0.0) for iso in isos)
                if ltot >= 1.0:  # lineage expresses the gene at >= 1 TPM
                    lhit = sum(lin_map.get(iso["tx_id"], 0.0) for iso, h in zip(isos, hit_flags) if h)
                    lin_fracs.append(lhit / ltot)
            min_lin_iso_frac[i] = float(min(lin_fracs)) if lin_fracs else ev_frac
        else:
            # Conservative worst-case across TSL1 vs all annotated coding isoforms
            min_lin_iso_frac[i] = float(min(t_frac, sum(hit_flags) / len(isos)))

        # Canonical CDS geometry: 5' fraction, 55-nt NMD rule, and downstream in-frame ATG re-initiation risk
        can = gm["canon"]
        blocks = can["blocks"]
        cum_nt = 0
        hit_offset = None
        for bs, be in blocks:
            w_blk = be - bs + 1
            if bs <= cut_i <= be:
                within = (cut_i - bs) if strand == 1 else (be - cut_i)
                hit_offset = cum_nt + within
                break
            cum_nt += w_blk

        if hit_offset is not None and can["cds_len"] > 0:
            canon_hit[i] = 1.0
            frac5 = float(np.clip(hit_offset / max(1, can["cds_len"] - 1), 0.0, 1.0))
            cds_5p_frac[i] = frac5
            cds_3p_tail_risk[i] = float(max(0.0, (frac5 - 0.80) / 0.20))

            last_jxn_nt = can["cds_len"] - (blocks[-1][1] - blocks[-1][0] + 1)
            dist_jxn = max(0, last_jxn_nt - hit_offset)
            # NMD 50-55 nt rule: single-exon genes OR cuts <55 nt upstream of last exon-exon junction escape NMD!
            if len(blocks) == 1 or dist_jxn < 55:
                nmd_escape_55nt[i] = 1.0

            # Downstream in-frame ATG (Methionine) rescue risk for 5'-proximal cuts (first 60 codons)
            aa_pos = hit_offset // 3
            pseq = can["pseq"]
            if aa_pos < 60 and len(pseq) > aa_pos + 2:
                search_end = min(len(pseq), 75, can["first_dom"])
                if search_end > aa_pos + 1 and ("M" in pseq[aa_pos + 1:search_end]):
                    alt_atg_risk[i] = 1.0
        else:
            # Cut misses canonical CDS -> non-canonical / intronic escape risk!
            nmd_escape_55nt[i] = 1.0

    return pd.DataFrame({
        "tsl1_cds_disruption_fraction": tsl1_frac,
        "weighted_isoform_disruption_frac": ev_iso_frac,
        "min_lineage_isoform_disruption": min_lin_iso_frac,
        "canonical_cds_hit": canon_hit,
        "n_tsl1_isoforms_log": n_tsl1_log,
        "cds_5prime_fraction": cds_5p_frac,
        "cds_3prime_tail_risk": cds_3p_tail_risk,
        "nmd_escape_55nt_flag": nmd_escape_55nt,
        "alt_atg_reinitiation_risk": alt_atg_risk,
    })


def add_bioscore_and_assemble(
    name: str,
    raw_csv: Path,
    rs3_csv: Path,
    target_csv: Path,
    gene_models: dict[str, dict],
    tpm_info: tuple[dict[str, float], dict[str, dict[str, float]]] | None,
) -> dict:
    print(f"\n=== Phase 2 [{name}]: Assembling 5-Layer Q1 modeling table ===", flush=True)
    df = pd.read_csv(raw_csv, low_memory=False)
    rs3 = pd.read_csv(rs3_csv, low_memory=False)
    tgt = pd.read_csv(target_csv, low_memory=False)
    if not (len(df) == len(rs3) == len(tgt)):
        raise ValueError(f"{name} row mismatch: raw={len(df)}, rs3={len(rs3)}, tgt={len(tgt)}")

    ens_feats = compute_guide_ensdb_features(df, gene_models, tpm_info)

    # Layer 3 Post-AlphaFold 3D Bioscore interactions
    inframe = pd.to_numeric(df["in_frame_deletion_fraction"], errors="coerce")
    plddt_norm = pd.to_numeric(df["plddt_at_cut"], errors="coerce") / 100.0
    cons = pd.to_numeric(df["conservation_score"], errors="coerce")
    pfam = pd.to_numeric(df["pfam_domain_binary"], errors="coerce")
    nmd_esc = ens_feats["nmd_escape_55nt_flag"]

    bioscore_df = pd.DataFrame({
        "inframe_x_plddt": (inframe * plddt_norm).astype(np.float32),
        "inframe_x_disordered": (inframe * (1.0 - plddt_norm)).astype(np.float32),
        "inframe_x_conservation": (inframe * cons).astype(np.float32),
        "inframe_x_pfam": (inframe * pfam).astype(np.float32),
        "frameshift_x_nmd_competent": ((1.0 - inframe) * (1.0 - nmd_esc)).astype(np.float32),
    })

    # Keep clean core + all 5 feature layers + external benchmarks + clean targets
    keep_raw_cols = [
        c for c in [
            "CRISPR_NAME", "sgRNA", "Gene_&_entrez_id", "ensembl_gene_id",
            "chrom", "cut_pos_1based", "strand", "rs3_30mer",
            # Layer 1-2 (Sequence & Repair)
            "rs3_score", "crispron_notl_score", "deepcristl_leenay_score", "deepmens_wt_score",
            "MHless_fraction", "frameshift_frequency", "in_frame_deletion_fraction",
            "insertion_1bp_fraction", "mean_deletion_length",
            # Layer 3 (3D Structure & Conservation)
            "plddt_at_cut", "pfam_domain_binary", "conservation_score",
            # Layer 4 (Legacy + New Transcript/NMD Architecture)
            "rel_exon", "rel_pos_in_exon", "log_splice_dist", "log_transcript_count",
            "constitutive_exon_flag", "distance_to_last_junction",
            "coding_transcript_disruption_fraction", "is_intronic",
            # Layer 5 (Gene Dosage-Tolerance & Paralog/Complex Modifiers)
            "loeuf", "protein_complex_membership", "ppi_core_number", "ppi_degree_log",
            "ppi_pagerank", "reactome_pathway_count", "reactome_leaf_pathway_count",
            "pathway_diversity", "max_paralog_identity", "max_paralog_alignment_coverage",
            "paralog_buffer_mean", "paralog_buffer_sd", "paralog_buffer_low_frac",
            "n_paralogs_above30pct", "max_paralog_coexp_median",
            # Legacy RS3 seq+target for comparison
            "rs3_sequence_target_score",
        ] if c in df.columns
    ]

    rs3_cols = [
        c for c in [
            "native_tracr", "rs3_seq_hsu2013", "rs3_seq_chen2013", "rs3_seq_matched",
            "rs3_target_only", "rs3_seq_target_hsu2013", "rs3_seq_target_chen2013",
            "rs3_seq_target_matched", "in_rs3_munoz_train_30mer", "in_rs3_munoz_train_gene",
        ] if c in rs3.columns
    ]
    tgt_cols = [c for c in tgt.columns if c not in {"row_id", "sgRNA", "Gene_&_entrez_id", "ensembl_gene_id", "CRISPR_NAME", "rs3_30mer"}]

    combined = pd.concat([df[keep_raw_cols], rs3[rs3_cols], ens_feats, bioscore_df, tgt[tgt_cols]], axis=1)
    if combined.columns.duplicated().any():
        dups = combined.columns[combined.columns.duplicated()].tolist()
        raise RuntimeError(f"Duplicate columns in {name}: {dups}")

    out_path = DATA_DIR / f"{name}_q1_modeling_table.csv"
    atomic_csv(combined, out_path)
    gc.collect()

    audit = {
        "dataset": name,
        "rows": int(len(combined)),
        "columns": int(combined.shape[1]),
        "tpm_isoform_mode": "depmap_transcript_tpm" if tpm_info is not None else "ensdb_tsl_evidence_weighted",
        "tsl1_disruption_lt_1_pct": float(100.0 * (combined["tsl1_cds_disruption_fraction"] < 1.0).mean()),
        "nmd_escape_55nt_pct": float(100.0 * combined["nmd_escape_55nt_flag"].mean()),
        "alt_atg_reinitiation_pct": float(100.0 * combined["alt_atg_reinitiation_risk"].mean()),
        "canonical_cds_hit_pct": float(100.0 * combined["canonical_cds_hit"].mean()),
    }
    print(f"  Wrote {out_path.name}: {json.dumps(audit)}", flush=True)
    return audit


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    all_genes: set[str] = set()
    for p in (ROOT / "KY_with_features_final.csv", ROOT / "Avana_with_features_final.csv", ROOT / "munoz_2016_hg38_mapped.csv"):
        s = pd.read_csv(p, usecols=["ensembl_gene_id"], low_memory=False)["ensembl_gene_id"].dropna().astype(str).str.split(".").str[0]
        all_genes.update(s.tolist())

    gene_models = load_ensdb_cds_models(all_genes)
    tpm_info = load_optional_transcript_tpm()

    audits = {}
    for name, raw_p in [
        ("KY", ROOT / "KY_with_features_final.csv"),
        ("Avana", ROOT / "Avana_with_features_final.csv"),
        ("Munoz", ROOT / "munoz_2016_hg38_mapped.csv"),
    ]:
        audits[name] = add_bioscore_and_assemble(
            name,
            raw_p,
            DATA_DIR / f"{name}_rs3_tracr_corrected.csv",
            DATA_DIR / f"{name}_clean_ko_targets.csv",
            gene_models,
            tpm_info,
        )

    audit_path = AUDIT_DIR / "phase2_feature_engineering_audit.json"
    audit_path.write_text(json.dumps(audits, indent=2) + "\n")
    print(f"\nSaved Phase 2 audit -> {audit_path}", flush=True)


if __name__ == "__main__":
    main()
