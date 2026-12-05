"""Command-line interface for StructKO."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

from structko import __version__
from structko.schema import CLEAN_26, LAYER_GROUPS
from structko.scorer import score_dataframe


def _read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, low_memory=False)


def _write_table(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".parquet":
        df.to_parquet(path, index=False)
    else:
        df.to_csv(path, index=False)


def _cmd_score(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    out_path = Path(args.output)
    if not in_path.is_file():
        print(f"ERROR: Input file not found: {in_path}", file=sys.stderr)
        return 1

    df = _read_table(in_path)
    if args.limit > 0:
        df = df.head(args.limit).copy()

    try:
        scored = score_dataframe(
            df,
            model=args.model,
            rs3_seq_col=args.rs3_seq_col,
            gene_col=None if args.gene_col.lower() == "none" else args.gene_col,
            with_shap=args.with_shap,
            with_feature_shap=args.with_feature_shap,
            calibrator_path=args.calibrator,
        )
    except (ValueError, FileNotFoundError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    _write_table(scored, out_path)
    raw = scored["structko_raw_score"]
    cal = scored["structko_calibrated_penetrance"]
    print(f"Scored {len(scored):,} sgRNAs using model='{args.model}' -> {out_path}")
    print(
        f"  structko_raw_score:           mean={raw.mean():.4f}, std={raw.std():.4f}, "
        f"min={raw.min():.4f}, max={raw.max():.4f}"
    )
    print(
        f"  structko_calibrated_penetrance: mean={cal.mean():.4f}, "
        f"min={cal.min():.4f}, max={cal.max():.4f}"
    )
    return 0


def _cmd_schema(_args: argparse.Namespace) -> int:
    print(f"StructKO v{__version__} — Locked CLEAN_26 Feature Schema ({len(CLEAN_26)} features)")
    for layer, feats in LAYER_GROUPS.items():
        print(f"\n[{layer}] ({len(feats)} features)")
        for f in feats:
            print(f"  - {f}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="structko",
        description="StructKO: Predicting CRISPR/Cas9 functional knockout penetrance from AlphaFold2 protein structure and DNA repair outcomes.",
    )
    parser.add_argument("--version", action="version", version=f"structko {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_score = sub.add_parser(
        "score",
        help="Score candidate sgRNAs from a CSV/Parquet table containing CLEAN_26 features.",
    )
    p_score.add_argument("--input", "-i", required=True, help="Input CSV or Parquet file with CLEAN_26 columns.")
    p_score.add_argument("--output", "-o", required=True, help="Output CSV or Parquet file.")
    p_score.add_argument(
        "--model",
        default="structko",
        help="Bundled model ('structko' or 'plain') or path to a custom XGBoost JSON model (default: structko).",
    )
    p_score.add_argument(
        "--rs3-seq-col",
        default="rs3_seq_matched",
        help="Column supplying the tracrRNA-matched RS3 sequence-only score (default: rs3_seq_matched).",
    )
    p_score.add_argument(
        "--gene-col",
        default="ensembl_gene_id",
        help="Gene identifier column for within-gene ranking, or 'none' to skip ranking (default: ensembl_gene_id).",
    )
    p_score.add_argument(
        "--calibrator",
        default=None,
        help="Optional custom JSON calibrator path (default: bundled q95 OOF isotonic calibrator).",
    )
    p_score.add_argument(
        "--with-shap",
        action="store_true",
        help="Attach exact TreeSHAP attributions aggregated by biological layer (L1-L5).",
    )
    p_score.add_argument(
        "--with-feature-shap",
        action="store_true",
        help="Attach exact TreeSHAP attributions for all 26 individual features.",
    )
    p_score.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional row limit for quick smoke tests (0 = score all rows).",
    )
    p_score.set_defaults(func=_cmd_score)

    p_schema = sub.add_parser("schema", help="Print the locked CLEAN_26 feature schema grouped by layer.")
    p_schema.set_defaults(func=_cmd_schema)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
