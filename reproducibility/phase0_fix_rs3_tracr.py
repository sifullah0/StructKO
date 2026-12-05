#!/usr/bin/env python3
"""Phase 0: Compute tracrRNA-matched RS3 sequence & sequence+target scores.

Discrepancy fixed:
1. Previously, KY (Project Score / Tzelepis / Chen2013 scaffold) and Munoz 2016
   (Chen2013 scaffold) were scored with ``tracrRNA = "Hsu2013"`` in both
   ``rs3_score`` and ``rs3_sequence_target_score`` (which added Hsu2013
   ``rs3_score`` + ``rs3_target_score``).
2. Moreover, ``Munoz2016`` was one of the 7 official training datasets of
   Rule Set 3 (DeWeirdt et al., Nat. Commun. 2022, ``train_data_names.csv``).
   This script also flags exact 30-mer and gene overlap between Munoz 2016 and
   the official RS3 training table (``Munoz2016_activity.csv``) so all
   downstream evaluations can report both all-Munoz and RS3-unseen-gene splits!

Run with:
    /home/sifu/miniconda3/envs/rs3/bin/python "Q1 Direction/phase0_fix_rs3_tracr.py"
"""

from __future__ import annotations

import json
import os
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from rs3.seq import predict_seq
from rs3.predicttarg import predict_target

warnings.filterwarnings("ignore", message=r"Trying to unpickle estimator .*")
warnings.filterwarnings("ignore", message=r"X has feature names.*")

ROOT = Path("/media/sifu/New Volume/projects/KY")
Q1_DIR = ROOT / "Q1 Direction"
OUT_DIR = Q1_DIR / "data"
AUDIT_DIR = Q1_DIR / "audits"

DOMAIN_SOURCES = [
    "Pfam", "PANTHER", "HAMAP", "SuperFamily", "TIGRfam", "ncoils",
    "Gene3D", "Prosite_patterns", "Seg", "SignalP", "TMHMM",
    "MobiDBLite", "PIRSF", "PRINTS", "Smart", "Prosite_profiles",
]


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


def compute_target_scores(target_csv: Path, n_expected: int, batch_size: int = 15000) -> tuple[np.ndarray, np.ndarray]:
    tdf = pd.read_csv(target_csv, low_memory=False)
    if len(tdf) != n_expected:
        raise ValueError(f"Row mismatch on {target_csv}: {len(tdf)} vs {n_expected}")
    elig = tdf["rs3_target_model_eligible"].eq(True).to_numpy()
    scores = np.full(len(tdf), np.nan, dtype=float)
    elig_idx = np.flatnonzero(elig)
    id_cols = ["rs3_target_row_id"]
    for s in range(0, len(elig_idx), batch_size):
        idx = elig_idx[s:s + batch_size]
        b = tdf.iloc[idx]
        preds = predict_target(
            design_df=b[id_cols + ["Target Cut %", "Orientation"]],
            aa_subseq_df=b[id_cols + ["AA Subsequence"]],
            domain_feature_df=b[id_cols + DOMAIN_SOURCES],
            conservation_feature_df=b[id_cols + ["cons_4", "cons_32"]],
            id_cols=id_cols,
        )
        scores[idx] = np.asarray(preds, dtype=float)
    return scores, elig


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    datasets = {
        "KY": (ROOT / "KY_with_features_final.csv", ROOT / "other_model_data/KY_rs3_target_features.csv", "Chen2013"),
        "Avana": (ROOT / "Avana_with_features_final.csv", ROOT / "other_model_data/Avana_rs3_target_features.csv", "Hsu2013"),
        "Munoz": (ROOT / "munoz_2016_hg38_mapped.csv", ROOT / "other_model_data/Munoz_rs3_target_features.csv", "Chen2013"),
    }

    # Collect unique valid 30-mers across all three datasets so we score each unique 30-mer once!
    frames: dict[str, pd.DataFrame] = {}
    unique_30mers: set[str] = set()
    for name, (csv_path, _, _) in datasets.items():
        df = pd.read_csv(csv_path, low_memory=False)
        frames[name] = df
        s30 = df["rs3_30mer"].dropna().astype(str).str.strip().str.upper()
        s30 = s30[s30.str.fullmatch(r"[ACGT]{30}")]
        unique_30mers.update(s30.tolist())

    mers = sorted(unique_30mers)
    print(f"Scoring {len(mers):,} unique 30-mers in low-RAM 15k batches (n_jobs=2)...", flush=True)
    hsu_vals = np.empty(len(mers), dtype=np.float32)
    chen_vals = np.empty(len(mers), dtype=np.float32)
    batch_sz = 15000
    for s in range(0, len(mers), batch_sz):
        chunk = mers[s:s + batch_sz]
        hsu_vals[s:s + batch_sz] = np.asarray(predict_seq(chunk, sequence_tracr="Hsu2013", n_jobs=2), dtype=np.float32)
        chen_vals[s:s + batch_sz] = np.asarray(predict_seq(chunk, sequence_tracr="Chen2013", n_jobs=2), dtype=np.float32)
        print(f"  scored {min(s + batch_sz, len(mers)):,}/{len(mers):,} 30-mers", flush=True)
    hsu_map = dict(zip(mers, hsu_vals))
    chen_map = dict(zip(mers, chen_vals))

    # Load official RS3 Munoz training file if downloaded to flag exact RS3 training leakage
    rs3_munoz_path = Q1_DIR / "external_benchmarks/Munoz2016_activity.csv"
    rs3_train_30mers: set[str] = set()
    rs3_train_genes: set[str] = set()
    if rs3_munoz_path.is_file():
        rs3_mz = pd.read_csv(rs3_munoz_path)
        rs3_train_30mers = set(rs3_mz["sgRNA Context Sequence"].dropna().astype(str).str.upper())
        rs3_train_genes = set(rs3_mz["Target Gene Symbol"].dropna().astype(str).str.strip())
        print(f"Loaded official RS3 Munoz2016_activity.csv: {len(rs3_mz):,} rows, {len(rs3_train_genes)} genes")

    audit_summary: dict[str, dict] = {}
    for name, (_, target_csv, native_tracr) in datasets.items():
        df = frames[name]
        s30 = df["rs3_30mer"].astype(str).str.strip().str.upper()
        rs3_hsu = s30.map(hsu_map).to_numpy(dtype=float)
        rs3_chen = s30.map(chen_map).to_numpy(dtype=float)
        rs3_matched = rs3_chen if native_tracr == "Chen2013" else rs3_hsu

        if "rs3_target_score" in df.columns and df["rs3_target_score"].notna().sum() > 0:
            targ = pd.to_numeric(df["rs3_target_score"], errors="coerce").to_numpy(dtype=float)
        else:
            print(f"Recomputing RS3 target component for {name} from {target_csv.name}...", flush=True)
            targ, _ = compute_target_scores(target_csv, len(df))

        out_scores = pd.DataFrame({
            "row_id": np.arange(len(df), dtype=np.int64),
            "sgRNA": df["sgRNA"].astype(str),
            "rs3_30mer": s30,
            "ensembl_gene_id": df["ensembl_gene_id"].astype(str),
            "native_tracr": native_tracr,
            "rs3_seq_hsu2013": rs3_hsu,
            "rs3_seq_chen2013": rs3_chen,
            "rs3_seq_matched": rs3_matched,
            "rs3_target_only": targ,
            "rs3_seq_target_hsu2013": rs3_hsu + targ,
            "rs3_seq_target_chen2013": rs3_chen + targ,
            "rs3_seq_target_matched": rs3_matched + targ,
        })

        if name == "Munoz" and rs3_train_30mers:
            sym = df["Gene_&_entrez_id"].astype(str).str.replace(r"\s*\(\d+\)\s*$", "", regex=True).str.strip()
            out_scores["in_rs3_munoz_train_30mer"] = s30.isin(rs3_train_30mers)
            out_scores["in_rs3_munoz_train_gene"] = sym.isin(rs3_train_genes)

        score_path = OUT_DIR / f"{name}_rs3_tracr_corrected.csv"
        atomic_csv(out_scores, score_path)

        old_seq = pd.to_numeric(df["rs3_score"], errors="coerce").to_numpy(dtype=float)
        y = -pd.to_numeric(df["avg_dropout_z"], errors="coerce").to_numpy(dtype=float)
        ok = np.isfinite(y) & np.isfinite(rs3_hsu) & np.isfinite(rs3_chen)
        ok_t = ok & np.isfinite(targ)

        info = {
            "rows": int(len(df)),
            "native_tracr": native_tracr,
            "max_abs_diff_old_vs_hsu2013": float(np.nanmax(np.abs(old_seq - rs3_hsu))),
            "mean_abs_diff_chen_vs_hsu": float(np.nanmean(np.abs(rs3_chen - rs3_hsu))),
            "global_spearman_seq_hsu2013": float(spearmanr(y[ok], rs3_hsu[ok]).statistic),
            "global_spearman_seq_chen2013": float(spearmanr(y[ok], rs3_chen[ok]).statistic),
            "global_spearman_seq_target_hsu2013": float(spearmanr(y[ok_t], (rs3_hsu + targ)[ok_t]).statistic),
            "global_spearman_seq_target_chen2013": float(spearmanr(y[ok_t], (rs3_chen + targ)[ok_t]).statistic),
        }
        if name == "Munoz" and rs3_train_30mers:
            info["rs3_train_30mer_overlap_rows"] = int(out_scores["in_rs3_munoz_train_30mer"].sum())
            info["rs3_train_gene_overlap_genes"] = int(df.loc[out_scores["in_rs3_munoz_train_gene"], "ensembl_gene_id"].nunique())
            info["rs3_unseen_munoz_genes"] = int(df.loc[~out_scores["in_rs3_munoz_train_gene"], "ensembl_gene_id"].nunique())

        audit_summary[name] = info
        print(f"{name} ({native_tracr}): {json.dumps(info, indent=2)}", flush=True)

    audit_path = AUDIT_DIR / "phase0_tracr_and_leakage_audit.json"
    audit_path.write_text(json.dumps(audit_summary, indent=2) + "\n")
    print(f"Saved audit -> {audit_path}")


if __name__ == "__main__":
    main()
