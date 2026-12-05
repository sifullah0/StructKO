"""Inference, pure-JSON q95 isotonic calibration, and exact TreeSHAP attribution for StructKO."""

from __future__ import annotations

from importlib import resources
import json
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import xgboost as xgb

from structko.schema import CLEAN_26, LAYER_GROUPS

ModelVariant = Literal["structko", "plain"]

_BUNDLED_MODELS: dict[str, tuple[str, str]] = {
    "structko": ("oof_me_xgboost_26feat.json", "iso_me_clean"),
    "plain": ("plain_xgb_26feat.json", "iso_plain_clean"),
}


def _asset_path(filename: str) -> Path:
    ref = resources.files("structko").joinpath("assets", filename)
    return Path(str(ref))


def load_booster(model: str | Path = "structko") -> xgb.Booster:
    """Load a bundled StructKO booster ('structko' or 'plain') or a custom XGBoost JSON file."""
    if isinstance(model, str) and model in _BUNDLED_MODELS:
        model_path = _asset_path(_BUNDLED_MODELS[model][0])
    else:
        model_path = Path(model)
    if not model_path.is_file():
        raise FileNotFoundError(f"StructKO model file not found: {model_path}")
    booster = xgb.Booster()
    booster.load_model(str(model_path))
    return booster


def load_calibrator(calibrator_path: str | Path | None = None) -> dict:
    """Load the version-independent pure-JSON q95-normalized OOF isotonic calibrator bundle."""
    path = _asset_path("oof_isotonic_calibrator.json") if calibrator_path is None else Path(calibrator_path)
    if not path.is_file():
        raise FileNotFoundError(f"StructKO calibrator JSON not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def calibrate_scores(
    raw_scores: np.ndarray,
    calibrator_key: str = "iso_me_clean",
    calibrator_bundle: dict | None = None,
) -> np.ndarray:
    """Map raw StructKO scores onto calibrated penetrance E_hat in [0.05, 1.0] via piecewise-linear interpolation."""
    bundle = load_calibrator() if calibrator_bundle is None else calibrator_bundle
    if calibrator_key not in bundle["calibrators"]:
        raise KeyError(
            f"Unknown calibrator key '{calibrator_key}'. Available: {sorted(bundle['calibrators'])}"
        )
    spec = bundle["calibrators"][calibrator_key]
    xk = np.asarray(spec["x_thresholds"], dtype=np.float64)
    yk = np.asarray(spec["y_thresholds"], dtype=np.float64)
    lo = float(bundle.get("clip_min", 0.05))
    hi = float(bundle.get("clip_max", 1.0))
    return np.clip(np.interp(np.asarray(raw_scores, dtype=np.float64), xk, yk), lo, hi)


def score_dataframe(
    df: pd.DataFrame,
    *,
    model: str | Path = "structko",
    rs3_seq_col: str = "rs3_seq_matched",
    gene_col: str | None = "ensembl_gene_id",
    with_shap: bool = False,
    with_feature_shap: bool = False,
    calibrator_path: str | Path | None = None,
) -> pd.DataFrame:
    """Score candidate SpCas9 sgRNAs from a DataFrame containing the 26 CLEAN_26 reference features.

    Important usage boundaries:
      - Rank guides strictly *within* each target gene (`within_gene_rank`, `within_gene_percentile`).
        Do NOT compare `structko_raw_score` across different genes.
      - Pre-filter candidate guides with an orthogonal hg38 specificity filter
        (e.g., unique alignment + zero high-risk off-targets) prior to library selection.

    Parameters
    ----------
    df : pd.DataFrame
        Input table containing all 26 CLEAN_26 reference columns.
    model : {'structko', 'plain'} or Path, default='structko'
        Bundled primary OOF mixed-effects model ('structko'), unweighted comparator ('plain'),
        or path to a custom XGBoost JSON booster trained on CLEAN_26.
    rs3_seq_col : str, default='rs3_seq_matched'
        Column providing the tracrRNA-matched Rule Set 3 sequence-only score.
    gene_col : str or None, default='ensembl_gene_id'
        Column identifying the target gene for within-gene ranking. If absent or None,
        within-gene rank columns are omitted.
    with_shap : bool, default=False
        Attach exact TreeSHAP attributions aggregated by biological layer (L1-L5) plus `shap_base_value`.
    with_feature_shap : bool, default=False
        Attach per-feature exact TreeSHAP columns (`shap_<feature>`) for all 26 features.
    calibrator_path : str or Path or None, default=None
        Optional path to a custom JSON calibrator file.

    Returns
    -------
    pd.DataFrame
        Copy of `df` with `structko_raw_score`, `structko_calibrated_penetrance`, optional
        within-gene rank/percentile columns, and optional exact TreeSHAP columns.
    """
    work = df.copy()
    if rs3_seq_col != "rs3_seq_matched":
        if rs3_seq_col not in work.columns:
            raise ValueError(f"Specified rs3_seq_col '{rs3_seq_col}' not found in DataFrame.")
        work["rs3_seq_matched"] = work[rs3_seq_col]

    missing = [col for col in CLEAN_26 if col not in work.columns]
    if missing:
        raise ValueError(
            f"Input table is missing {len(missing)} required CLEAN_26 feature(s): {missing}"
        )

    X = pd.DataFrame(
        {col: pd.to_numeric(work[col], errors="coerce") for col in CLEAN_26},
        index=work.index,
    )
    dmat = xgb.DMatrix(X, feature_names=CLEAN_26)

    booster = load_booster(model)
    raw_pred = booster.predict(dmat).astype(np.float64)

    cal_key = _BUNDLED_MODELS[model][1] if isinstance(model, str) and model in _BUNDLED_MODELS else "iso_me_clean"
    cal_bundle = load_calibrator(calibrator_path)
    cal_pred = calibrate_scores(raw_pred, calibrator_key=cal_key, calibrator_bundle=cal_bundle)

    out = df.copy()
    out["structko_raw_score"] = raw_pred
    out["structko_calibrated_penetrance"] = cal_pred

    if gene_col and gene_col in out.columns:
        out["within_gene_rank"] = (
            out.groupby(gene_col, sort=False)["structko_raw_score"]
            .rank(ascending=False, method="min")
            .astype(int)
        )
        out["within_gene_percentile"] = (
            out.groupby(gene_col, sort=False)["structko_raw_score"].rank(pct=True)
        )

    if with_shap or with_feature_shap:
        contribs = booster.predict(dmat, pred_contribs=True)
        shap_vals = contribs[:, :-1]
        out["shap_base_value"] = contribs[:, -1]
        feat_to_idx = {feat: i for i, feat in enumerate(CLEAN_26)}
        if with_shap:
            for col_name, feats in LAYER_GROUPS.items():
                idxs = [feat_to_idx[f] for f in feats]
                out[col_name] = np.sum(shap_vals[:, idxs], axis=1)
        if with_feature_shap:
            for i, feat in enumerate(CLEAN_26):
                out[f"shap_{feat}"] = shap_vals[:, i]

    return out
