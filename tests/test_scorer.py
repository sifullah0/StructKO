"""Unit tests for the StructKO package, JSON calibrator, TreeSHAP additivity, and CLI."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from structko import (
    CLEAN_26,
    LAYER_GROUPS,
    calibrate_scores,
    load_booster,
    load_calibrator,
    score_dataframe,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_CSV = REPO_ROOT / "examples" / "demo_clean26_50guides.csv"


def test_schema_has_exact_26_features() -> None:
    assert len(CLEAN_26) == 26
    assert len(set(CLEAN_26)) == 26
    grouped = [f for feats in LAYER_GROUPS.values() for f in feats]
    assert grouped == CLEAN_26


def test_bundled_assets_load() -> None:
    for variant in ("structko", "plain"):
        booster = load_booster(variant)
        assert booster is not None
    cal = load_calibrator()
    assert abs(cal["q95_scale"] - 3.1671774476732395) < 1e-9
    for key in ("iso_me_clean", "iso_plain_clean", "iso_rs3_clean"):
        assert key in cal["calibrators"]


def test_calibrator_monotonic_and_bounded() -> None:
    grid = np.linspace(-3.0, 3.0, 500)
    preds = calibrate_scores(grid, calibrator_key="iso_me_clean")
    assert preds.min() >= 0.05
    assert preds.max() <= 1.0
    assert np.all(np.diff(preds) >= -1e-12)


def test_score_dataframe_demo_and_shap_additivity() -> None:
    df = pd.read_csv(DEMO_CSV)
    scored = score_dataframe(df, model="structko", with_shap=True)

    assert len(scored) == len(df)
    assert "structko_raw_score" in scored.columns
    assert "structko_calibrated_penetrance" in scored.columns
    assert "within_gene_rank" in scored.columns
    assert "within_gene_percentile" in scored.columns

    assert scored["structko_raw_score"].notna().all()
    assert scored["structko_calibrated_penetrance"].between(0.05, 1.0).all()

    # Exact TreeSHAP additivity: base_value + sum(L1..L5) == raw_score
    layer_sum = scored["shap_base_value"] + sum(scored[k] for k in LAYER_GROUPS)
    max_diff = float(np.max(np.abs(layer_sum - scored["structko_raw_score"])))
    assert max_diff < 1e-5, f"TreeSHAP additivity error too large: {max_diff}"

    # Every gene has rank 1
    for _gid, grp in scored.groupby("ensembl_gene_id"):
        assert grp["within_gene_rank"].min() == 1


def test_plain_variant_and_custom_rs3_col() -> None:
    df = pd.read_csv(DEMO_CSV).rename(columns={"rs3_seq_matched": "my_rs3"})
    scored = score_dataframe(df, model="plain", rs3_seq_col="my_rs3")
    assert scored["structko_raw_score"].notna().all()
    assert scored["structko_calibrated_penetrance"].between(0.05, 1.0).all()


def test_missing_feature_raises_value_error() -> None:
    df = pd.read_csv(DEMO_CSV).drop(columns=["plddt_at_cut"])
    try:
        score_dataframe(df)
    except ValueError as exc:
        assert "plddt_at_cut" in str(exc)
    else:
        raise AssertionError("Expected ValueError when a CLEAN_26 column is missing.")


def test_cli_smoke(tmp_path: Path) -> None:
    out_csv = tmp_path / "cli_out.csv"
    res = subprocess.run(
        [
            sys.executable,
            "-m",
            "structko.cli",
            "score",
            "--input",
            str(DEMO_CSV),
            "--output",
            str(out_csv),
            "--with-shap",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out_csv.is_file()
    out_df = pd.read_csv(out_csv)
    assert len(out_df) == 50
    assert "shap_L3_3d_x_repair" in out_df.columns
    assert "Scored 50 sgRNAs" in res.stdout
