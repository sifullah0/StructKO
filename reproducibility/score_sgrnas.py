#!/usr/bin/env python3
"""
Standalone Production CLI Scorer for the Q1 Functional-Knockout Penetrance Model
(OOF Mixed-Effects XGBoost, CLEAN_26 Feature Contract).

Given an input CSV containing the 26 CLEAN_26 mechanistic sgRNA features, this tool:
  1. Validates the CLEAN_26 feature schema (explicitly blocking legacy leaky columns).
  2. Scores every sgRNA with the locked `phase8_oof_me_xgboost_26feat.json` booster.
  3. Maps raw predictions onto calibrated knockout penetrance E_hat in [0.05, 1.0]
     using the OOF Muñoz-blocked isotonic calibrator.
  4. Computes within-gene ranks and percentiles for prospective sgRNA library design.
  5. Optionally computes exact TreeSHAP attributions aggregated by biological layer (L1–L5).

Usage Scope & Important Caveats:
  - Within-gene ranking only: scores are trained on within-gene centered targets and
    should be used to rank candidate sgRNAs *within* a target gene, NOT compared across
    different genes (between-gene variance is over-dispersed in 3–4 guide libraries).
  - Pair with an orthogonal off-target filter: CLEAN_26 models on-target functional
    knockout penetrance only; pre-filter candidate guides by genomic specificity
    (e.g. unique alignment / aggregate CFD, Drepanos et al. 2026) prior to ranking.
  - Scaffold scope: cross-library superiority over RS3 was demonstrated cleanly in the
    Avana->KY (Chen2013) direction; the released model pools Avana (Hsu2013) + KY (Chen2013).

Example:
  conda run -n crispr_score python "Q1 Direction/score_sgrnas.py" \
      --input "Q1 Direction/data/KY_q1_modeling_table.csv" \
      --output "/tmp/demo_scored_sgrnas.csv" \
      --with-shap --limit 100
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import xgboost as xgb

Q1_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = Q1_DIR / "models" / "phase8_oof_me_xgboost_26feat.json"
DEFAULT_CALIBRATOR = Q1_DIR / "models" / "phase8_oof_munoz_blocked_calibrators.pkl"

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

LAYER_GROUPS = {
    "shap_L1_cleavage": L1_CLEAN,
    "shap_L2_repair": L2_CLEAN,
    "shap_L3_3d_x_repair": L3_CLEAN,
    "shap_L4_isoform_nmd": L4_CLEAN,
    "shap_L5_context": L5_CLEAN,
}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Score candidate SpCas9 sgRNAs with the Q1 OOF-ME-XGBoost functional-knockout penetrance model."
    )
    ap.add_argument("--input", required=True, help="Path to input CSV containing CLEAN_26 features.")
    ap.add_argument("--output", required=True, help="Path to output CSV with scores, calibrated penetrance, and ranks.")
    ap.add_argument(
        "--rs3-seq-col",
        default="rs3_seq_matched",
        help="Column supplying the tracrRNA-matched RS3 sequence score (default: rs3_seq_matched).",
    )
    ap.add_argument("--gene-col", default="ensembl_gene_id", help="Column identifying the target gene for within-gene ranking.")
    ap.add_argument("--model", default=str(DEFAULT_MODEL), help="Path to phase8_oof_me_xgboost_26feat.json.")
    ap.add_argument("--calibrator", default=str(DEFAULT_CALIBRATOR), help="Path to phase8_oof_munoz_blocked_calibrators.pkl.")
    ap.add_argument("--with-shap", action="store_true", help="Attach exact per-layer TreeSHAP attributions (L1–L5).")
    ap.add_argument("--limit", type=int, default=0, help="Optional row cap for quick smoke tests (0 = all rows).")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    in_path = Path(args.input)
    out_path = Path(args.output)
    if not in_path.is_file():
        sys.exit(f"ERROR: Input file not found: {in_path}")

    df = pd.read_csv(in_path, low_memory=False)
    if args.limit > 0:
        df = df.head(args.limit).copy()

    if args.rs3_seq_col != "rs3_seq_matched":
        if args.rs3_seq_col not in df.columns:
            sys.exit(f"ERROR: Specified --rs3-seq-col '{args.rs3_seq_col}' not found in input CSV.")
        df["rs3_seq_matched"] = df[args.rs3_seq_col]

    missing = [f for f in CLEAN_26 if f not in df.columns]
    if missing:
        sys.exit(f"ERROR: Input CSV is missing {len(missing)} required CLEAN_26 feature(s): {missing}")

    X = pd.DataFrame({f: pd.to_numeric(df[f], errors="coerce") for f in CLEAN_26})
    dmat = xgb.DMatrix(X, feature_names=CLEAN_26)

    booster = xgb.Booster()
    booster.load_model(args.model)
    raw_pred = booster.predict(dmat).astype(float)

    with open(args.calibrator, "rb") as fh:
        cals = pickle.load(fh)
    iso_cal = cals["iso_me_clean"]
    cal_pred = np.clip(iso_cal.predict(raw_pred), 0.05, 1.0)

    out = df.copy()
    out["q1_raw_score"] = raw_pred
    out["q1_calibrated_penetrance"] = cal_pred

    if args.gene_col in out.columns:
        out["within_gene_rank"] = out.groupby(args.gene_col)["q1_raw_score"].rank(ascending=False, method="min").astype(int)
        out["within_gene_percentile"] = out.groupby(args.gene_col)["q1_raw_score"].rank(pct=True)

    if args.with_shap:
        contribs = booster.predict(dmat, pred_contribs=True)
        shap_vals = contribs[:, :-1]
        out["shap_base_value"] = contribs[:, -1]
        feat_to_idx = {f: i for i, f in enumerate(CLEAN_26)}
        for col_name, feats in LAYER_GROUPS.items():
            idxs = [feat_to_idx[f] for f in feats]
            out[col_name] = np.sum(shap_vals[:, idxs], axis=1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    print(f"Scored {len(out):,} sgRNAs -> {out_path}", flush=True)
    print(
        f"  q1_raw_score: mean={raw_pred.mean():.4f}, std={raw_pred.std():.4f}, "
        f"min={raw_pred.min():.4f}, max={raw_pred.max():.4f}",
        flush=True,
    )
    print(
        f"  q1_calibrated_penetrance: mean={cal_pred.mean():.4f}, "
        f"min={cal_pred.min():.4f}, max={cal_pred.max():.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
