"""Locked CLEAN_26 mechanistic feature schema for StructKO."""

from __future__ import annotations

L1_CLEAN: list[str] = [
    "rs3_seq_matched",
]

L2_CLEAN: list[str] = [
    "MHless_fraction",
    "frameshift_frequency",
    "in_frame_deletion_fraction",
    "insertion_1bp_fraction",
]

L3_CLEAN: list[str] = [
    "plddt_at_cut",
    "pfam_domain_binary",
    "conservation_score",
    "inframe_x_plddt",
    "inframe_x_disordered",
    "inframe_x_conservation",
    "inframe_x_pfam",
]

L4_CLEAN: list[str] = [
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

L5_CLEAN: list[str] = [
    "loeuf",
    "protein_complex_membership",
    "ppi_core_number",
    "max_paralog_identity",
    "paralog_buffer_mean",
]

CLEAN_26: list[str] = L1_CLEAN + L2_CLEAN + L3_CLEAN + L4_CLEAN + L5_CLEAN

LAYER_GROUPS: dict[str, list[str]] = {
    "shap_L1_cleavage": L1_CLEAN,
    "shap_L2_repair": L2_CLEAN,
    "shap_L3_3d_x_repair": L3_CLEAN,
    "shap_L4_isoform_nmd": L4_CLEAN,
    "shap_L5_context": L5_CLEAN,
}

# Biological monotone constraints applied to Layer 4 during training (0 = unconstrained)
MONOTONE_CONSTRAINTS: dict[str, int] = {
    "tsl1_cds_disruption_fraction": 1,
    "weighted_isoform_disruption_frac": 1,
    "min_lineage_isoform_disruption": 1,
    "n_tsl1_isoforms_log": 0,
    "cds_5prime_fraction": 1,
    "cds_3prime_tail_risk": -1,
    "nmd_escape_55nt_flag": -1,
    "alt_atg_reinitiation_risk": -1,
    "frameshift_x_nmd_competent": 1,
}

# Commercial-library placement artifacts intentionally excluded from CLEAN_26
LEGACY_BLOCKED_COLUMNS: tuple[str, ...] = (
    "rel_pos_in_exon",
    "rel_exon",
    "log_splice_dist",
    "distance_to_last_junction",
    "canonical_cds_hit",
    "coding_transcript_disruption_fraction",
)
