"""
Region-level hierarchical Bayesian BPR clock for GSE225171.

Model (for one single cell c and active region r):
    y_crj = 1(z_crj > 0)
    z_crj | w_cr ~ N(h_rj^T w_cr, 1), truncated by y_crj
    w_cr | x_c, tau2_r, delta_s ~
        N(gamma0_r + x_c gamma1_r, tau2_r * delta_s(x_c) I)
    x_c ~ Uniform(x_min, x_max)

The bulk reference is used to estimate region-specific gamma0_r/gamma1_r,
pooled and region-specific residual variances, and shared age-stage variance
multipliers. Each region may choose its own RBF basis dimension by BIC, with a
user-specified maximum. The number of age stages and their boundaries may also
be selected automatically by BIC from the standardized bulk residuals.

Region-specific variances are shrunk toward the pooled variance, while stage
multipliers are shrunk toward one. During single-cell Gibbs sampling, each
active region uses tau2_r multiplied by the variance multiplier of the current
age stage. Fixed-K and manually specified age-stage boundaries remain available
for direct comparison.

This is a hierarchical empirical-Bayes implementation because the region
selection and gamma trajectories are trained first and then used in prediction.
"""


from __future__ import annotations

import hashlib
from dataclasses import dataclass
from itertools import combinations
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.special import log_ndtr, logsumexp, ndtr, ndtri
from scipy.stats import invgamma, truncnorm


Array = np.ndarray


def generate_rbf(pos_array: Sequence[int], k_basis: int = 4) -> Array:
    """Generate normalized RBF bases within one genomic region."""
    pos = np.asarray(pos_array, dtype=float)
    if pos.ndim != 1 or len(pos) == 0:
        raise ValueError("pos_array must be a non-empty one-dimensional array.")
    if k_basis < 1:
        raise ValueError("k_basis must be >= 1.")
    if len(pos) == 1:
        return np.ones((1, k_basis), dtype=float)

    span = float(np.ptp(pos))
    if span <= 0:
        span = 1.0
    pos_norm = (pos - np.min(pos)) / span

    if k_basis == 1:
        return np.ones((len(pos), 1), dtype=float)

    centers = np.linspace(0.0, 1.0, k_basis)
    width = 1.0 / (k_basis - 1)
    return np.exp(-0.5 * ((pos_norm[:, None] - centers[None, :]) / width) ** 2)


def _make_stage_labels(n_stages: int) -> Tuple[str, ...]:
    """Return interpretable labels for one to four ordered age stages."""
    if n_stages < 1:
        raise ValueError("n_stages must be >= 1.")
    predefined = {
        1: ("all",),
        2: ("young", "old"),
        3: ("young", "middle", "old"),
        4: ("young", "early_middle", "late_middle", "old"),
    }
    if n_stages in predefined:
        return predefined[n_stages]
    return tuple(f"stage_{i + 1}" for i in range(n_stages))


def _validate_stage_cutpoints(
    ages: Array,
    cutpoints: Sequence[float],
    *,
    min_stage_samples: int = 1,
) -> Tuple[Array, Array]:
    """Validate ordered cutpoints and return cutpoints plus bulk stage counts."""
    ages = np.asarray(ages, dtype=float).reshape(-1)
    cuts = np.asarray(cutpoints, dtype=float).reshape(-1)
    if min_stage_samples < 1:
        raise ValueError("min_stage_samples must be >= 1.")
    if len(cuts) > 0:
        if not np.all(np.isfinite(cuts)) or not np.all(np.diff(cuts) > 0):
            raise ValueError("stage cutpoints must be finite and strictly increasing.")
    stage_ids = np.searchsorted(cuts, ages, side="right")
    n_stages = len(cuts) + 1
    counts = np.bincount(stage_ids, minlength=n_stages)
    if np.any(counts < min_stage_samples):
        raise ValueError(
            "Every age stage must contain at least "
            f"{min_stage_samples} bulk samples. Observed counts: {counts.tolist()}"
        )
    return cuts, counts


def _fit_region_candidate(
    positions: Array,
    z_bulk: Array,
    x_design: Array,
    xtx_inv: Array,
    *,
    k_basis: int,
    basis_ridge: float,
) -> Dict[str, object]:
    """
    Fit one candidate regional BPR model and compute an age-surface BIC.

    The criterion compares the age-predicted latent methylation surface
    (x_design @ beta) @ H.T across candidate basis dimensions.
    """
    h = generate_rbf(positions, k_basis=k_basis)
    hth = h.T @ h + np.eye(k_basis) * basis_ridge
    w_samples = np.linalg.solve(hth, h.T @ z_bulk.T).T
    beta = xtx_inv @ x_design.T @ w_samples
    fitted_w = x_design @ beta
    residual_w = w_samples - fitted_w

    fitted_z = fitted_w @ h.T
    reconstruction_rss = float(np.sum((z_bulk - fitted_z) ** 2))
    n_values = int(z_bulk.size)
    n_parameters = int(2 * k_basis)
    mse = max(reconstruction_rss / max(n_values, 1), np.finfo(float).tiny)
    bic = float(n_values * np.log(mse) + n_parameters * np.log(max(n_values, 2)))

    return {
        "h": h,
        "w_samples": w_samples,
        "beta": beta,
        "residual": residual_w,
        "bic": bic,
        "reconstruction_rss": reconstruction_rss,
    }


def _normalize_stage_deltas(
    stage_ss: Array,
    stage_component_df: Array,
) -> Tuple[Array, Array]:
    """
    Return raw stage variances and identifiable relative multipliers.

    The component-count-weighted geometric mean of the relative multipliers is
    constrained to one.
    """
    stage_ss = np.asarray(stage_ss, dtype=float)
    stage_component_df = np.asarray(stage_component_df, dtype=float)
    raw = stage_ss / np.maximum(stage_component_df, 1.0)
    raw = np.maximum(raw, np.finfo(float).tiny)
    weights = stage_component_df / np.sum(stage_component_df)
    log_delta = np.log(raw)
    log_delta -= float(np.sum(weights * log_delta))
    return raw, np.exp(log_delta)


def _select_age_stage_model(
    ages: Array,
    sample_standardized_ss: Array,
    components_per_sample: float,
    *,
    min_age_stages: int,
    max_age_stages: int,
    min_stage_samples: int,
    fixed_n_stages: Optional[int] = None,
) -> Dict[str, object]:
    """
    Select the number of ordered age stages and their boundaries by BIC.

    For every candidate stage count, all valid boundaries between observed ages
    are evaluated. Stage-specific variances are estimated from standardized BPR
    residual sums of squares. The BIC penalty uses n_stages - 1 free relative
    variance parameters.
    """
    ages = np.asarray(ages, dtype=float).reshape(-1)
    sample_standardized_ss = np.asarray(sample_standardized_ss, dtype=float).reshape(-1)
    if len(ages) != len(sample_standardized_ss):
        raise ValueError("ages and sample_standardized_ss must have equal length.")
    if components_per_sample <= 0:
        raise ValueError("components_per_sample must be positive.")
    if min_stage_samples < 1:
        raise ValueError("min_stage_samples must be >= 1.")

    unique_ages = np.unique(ages)
    candidate_cuts = 0.5 * (unique_ages[:-1] + unique_ages[1:])

    if fixed_n_stages is not None:
        stage_counts_to_try = [int(fixed_n_stages)]
    else:
        lower = max(1, int(min_age_stages))
        upper = min(
            int(max_age_stages),
            len(unique_ages),
            max(1, len(ages) // min_stage_samples),
        )
        if lower > upper:
            raise ValueError(
                "No feasible age-stage count under the requested range and "
                "min_stage_samples."
            )
        stage_counts_to_try = list(range(lower, upper + 1))

    best_overall: Optional[Dict[str, object]] = None
    best_by_count: List[Dict[str, object]] = []
    total_components = float(len(ages) * components_per_sample)

    for n_stages in stage_counts_to_try:
        if n_stages < 1:
            raise ValueError("n_age_stages must be >= 1.")
        if n_stages == 1:
            cut_combinations = [tuple()]
        else:
            if len(candidate_cuts) < n_stages - 1:
                continue
            cut_combinations = combinations(candidate_cuts, n_stages - 1)

        best_for_count: Optional[Dict[str, object]] = None
        for cut_tuple in cut_combinations:
            cuts = np.asarray(cut_tuple, dtype=float)
            stage_ids = np.searchsorted(cuts, ages, side="right")
            counts = np.bincount(stage_ids, minlength=n_stages)
            if np.any(counts < min_stage_samples):
                continue

            stage_ss = np.bincount(
                stage_ids,
                weights=sample_standardized_ss,
                minlength=n_stages,
            ).astype(float)
            stage_component_df = counts.astype(float) * float(components_per_sample)
            raw_delta, relative_delta = _normalize_stage_deltas(
                stage_ss, stage_component_df
            )

            # Relative Gaussian negative twice log likelihood, up to constants
            # common to all candidate partitions.
            objective = float(
                np.sum(
                    stage_component_df * np.log(relative_delta)
                    + stage_ss / relative_delta
                )
            )
            n_free = n_stages - 1
            bic = float(objective + n_free * np.log(max(total_components, 2.0)))

            candidate = {
                "n_stages": int(n_stages),
                "cutpoints": cuts,
                "counts": counts,
                "stage_ids": stage_ids,
                "stage_ss": stage_ss,
                "stage_component_df": stage_component_df,
                "raw_delta": raw_delta,
                "relative_delta": relative_delta,
                "bic": bic,
            }
            if best_for_count is None or bic < float(best_for_count["bic"]):
                best_for_count = candidate

        if best_for_count is not None:
            best_by_count.append(best_for_count)
            if best_overall is None or float(best_for_count["bic"]) < float(
                best_overall["bic"]
            ):
                best_overall = best_for_count

    if best_overall is None:
        raise ValueError("Could not construct a valid age-stage partition.")

    best_overall = dict(best_overall)
    best_overall["selection_n_stages"] = np.asarray(
        [row["n_stages"] for row in best_by_count], dtype=int
    )
    best_overall["selection_bic"] = np.asarray(
        [row["bic"] for row in best_by_count], dtype=float
    )
    return best_overall


def _log_standard_normal_interval(lower: float, upper: float) -> float:
    """Stable log[Phi(upper) - Phi(lower)] for lower < upper."""
    if not lower < upper:
        return -np.inf

    if np.isneginf(lower) and np.isposinf(upper):
        return 0.0
    if np.isneginf(lower):
        return float(log_ndtr(upper))
    if np.isposinf(upper):
        return float(log_ndtr(-lower))

    if upper <= 0.0:
        log_hi = float(log_ndtr(upper))
        log_lo = float(log_ndtr(lower))
    elif lower >= 0.0:
        # Phi(upper)-Phi(lower) = Phi(-lower)-Phi(-upper)
        log_hi = float(log_ndtr(-lower))
        log_lo = float(log_ndtr(-upper))
    else:
        probability = float(ndtr(upper) - ndtr(lower))
        return float(np.log(max(probability, np.finfo(float).tiny)))

    if log_lo >= log_hi:
        return -np.inf
    return float(log_hi + np.log1p(-np.exp(log_lo - log_hi)))


@dataclass
class RegionBPRPrior:
    """Bulk-trained region-level BPR prior used by the Gibbs predictor."""

    h_list: List[Array]
    gamma0_list: List[Array]
    gamma1_list: List[Array]
    bpr_cpg_sites: List[str]
    row_to_region: Array
    region_row_starts: Array
    age_center: float
    age_scale: float
    tau2_bulk: float
    tau2_region_raw: Array
    tau2_region_shrunk: Array
    tau2_region_rss: Array
    tau2_region_df: Array
    bulk_rss: float
    bulk_resid_df: int
    k_basis: int
    k_basis_per_region: Array
    k_selection_bic: Array
    stage_cutpoints_weeks: Array
    stage_delta_raw: Array
    stage_delta_shrunk: Array
    stage_counts: Array
    stage_labels: Tuple[str, ...]
    stage_selection_n_stages: Array
    stage_selection_bic: Array

    @property
    def n_age_stages(self) -> int:
        return int(len(self.stage_delta_shrunk))

    def validate(self) -> None:
        n_regions = len(self.h_list)
        if not (
            len(self.gamma0_list) == n_regions
            and len(self.gamma1_list) == n_regions
            and len(self.region_row_starts) == n_regions
        ):
            raise ValueError("Inconsistent number of regions in the prior.")
        if len(self.row_to_region) != len(self.bpr_cpg_sites):
            raise ValueError("row_to_region and bpr_cpg_sites must have equal length.")
        if not np.isfinite(self.tau2_bulk) or self.tau2_bulk <= 0:
            raise ValueError("tau2_bulk must be finite and positive.")
        if not np.isfinite(self.age_scale) or self.age_scale <= 0:
            raise ValueError("age_scale must be finite and positive.")

        for name, arr in [
            ("tau2_region_raw", self.tau2_region_raw),
            ("tau2_region_shrunk", self.tau2_region_shrunk),
            ("tau2_region_rss", self.tau2_region_rss),
            ("tau2_region_df", self.tau2_region_df),
            ("k_basis_per_region", self.k_basis_per_region),
            ("k_selection_bic", self.k_selection_bic),
        ]:
            arr = np.asarray(arr)
            if len(arr) != n_regions:
                raise ValueError(f"{name} must have one value per region.")

        if not np.all(np.isfinite(self.tau2_region_shrunk)) or np.any(
            np.asarray(self.tau2_region_shrunk) <= 0
        ):
            raise ValueError("tau2_region_shrunk must be finite and positive.")

        k_per_region = np.asarray(self.k_basis_per_region, dtype=int)
        if np.any(k_per_region < 1):
            raise ValueError("Every region must use at least one basis function.")
        if int(self.k_basis) != int(np.max(k_per_region)):
            raise ValueError("k_basis must equal the maximum selected regional K.")

        n_stages = self.n_age_stages
        stage_cutpoints = np.asarray(self.stage_cutpoints_weeks, dtype=float)
        stage_delta_raw = np.asarray(self.stage_delta_raw, dtype=float)
        stage_delta_shrunk = np.asarray(self.stage_delta_shrunk, dtype=float)
        stage_counts = np.asarray(self.stage_counts, dtype=int)
        if stage_cutpoints.shape != (max(0, n_stages - 1),):
            raise ValueError("stage_cutpoints_weeks has an invalid length.")
        if len(stage_cutpoints) > 0 and not np.all(np.diff(stage_cutpoints) > 0):
            raise ValueError("stage_cutpoints_weeks must be strictly increasing.")
        for name, arr in [
            ("stage_delta_raw", stage_delta_raw),
            ("stage_delta_shrunk", stage_delta_shrunk),
            ("stage_counts", stage_counts),
        ]:
            if arr.shape != (n_stages,):
                raise ValueError(f"{name} must contain one value per age stage.")
        if len(self.stage_labels) != n_stages:
            raise ValueError("stage_labels must contain one label per age stage.")
        if not np.all(np.isfinite(stage_delta_shrunk)) or np.any(
            stage_delta_shrunk <= 0
        ):
            raise ValueError("stage_delta_shrunk must be finite and positive.")
        if np.any(stage_counts <= 0):
            raise ValueError("Every age stage must contain at least one bulk sample.")

        selection_n = np.asarray(self.stage_selection_n_stages, dtype=int)
        selection_bic = np.asarray(self.stage_selection_bic, dtype=float)
        if selection_n.shape != selection_bic.shape or selection_n.ndim != 1:
            raise ValueError("Stage-selection diagnostics have inconsistent dimensions.")

        for rid, (h, g0, g1) in enumerate(
            zip(self.h_list, self.gamma0_list, self.gamma1_list)
        ):
            if h.ndim != 2:
                raise ValueError(f"Region {rid}: H must be two-dimensional.")
            if h.shape[1] != len(g0) or h.shape[1] != len(g1):
                raise ValueError(f"Region {rid}: H/gamma dimensions do not match.")
            if h.shape[1] != int(k_per_region[rid]):
                raise ValueError(f"Region {rid}: stored K does not match H.")


def fit_bulk_region_prior(
    df: pd.DataFrame,
    final_cpg_sites: Sequence[str],
    regions: Sequence[Sequence[int]],
    ages_weeks: Sequence[float],
    *,
    k_basis: Optional[int] = None,
    max_k_basis: int = 4,
    min_k_basis: int = 2,
    methylation_scale: float = 100.0,
    prob_clip: float = 0.01,
    basis_ridge: float = 1e-3,
    slope_ridge: float = 1e-6,
    tau2_shrink_df: float = 200.0,
    tau2_floor_ratio: float = 0.05,
    tau2_ceiling_ratio: float = 5.0,
    stage_cutpoints_weeks: Optional[Sequence[float]] = None,
    n_age_stages: Optional[int] = None,
    min_age_stages: int = 2,
    max_age_stages: int = 4,
    min_stage_samples: int = 5,
    stage_delta_shrink_df: float = 20.0,
    stage_delta_floor: float = 0.5,
    stage_delta_ceiling: float = 2.0,
) -> RegionBPRPrior:
    """
    Fit the bulk-trained regional BPR prior.

    Parameters
    ----------
    k_basis
        Fixed K for every region. Set to None to select K separately for each
        region by BIC. In adaptive mode, K lies between min_k_basis and
        min(max_k_basis, number of CpGs in the region).
    max_k_basis
        Maximum regional K in adaptive mode. Values above four are rejected in
        this implementation to keep the requested model complexity bounded.
    stage_cutpoints_weeks
        Optional fixed age boundaries. Their number determines the number of
        stages. When supplied, automatic stage selection is disabled.
    n_age_stages
        Optional fixed number of stages with boundaries chosen by BIC. When both
        this and stage_cutpoints_weeks are None, the number of stages and their
        boundaries are selected automatically by BIC over
        [min_age_stages, max_age_stages].
    """
    sites = [s for s in final_cpg_sites if s in df.index]
    if len(sites) != len(final_cpg_sites):
        missing = len(final_cpg_sites) - len(sites)
        raise ValueError(
            f"{missing} selected CpGs are absent from df. Rebuild regions after filtering."
        )

    ages = np.asarray(ages_weeks, dtype=float)
    if len(ages) != df.shape[1]:
        raise ValueError("ages_weeks length must equal the number of bulk samples.")
    if not np.all(np.isfinite(ages)):
        raise ValueError("ages_weeks contains non-finite values.")

    if max_k_basis < 1 or max_k_basis > 4:
        raise ValueError("max_k_basis must lie between 1 and 4.")
    if min_k_basis < 1 or min_k_basis > max_k_basis:
        raise ValueError("Require 1 <= min_k_basis <= max_k_basis.")
    if k_basis is not None:
        k_basis = int(k_basis)
        if k_basis < 1 or k_basis > 4:
            raise ValueError("Fixed k_basis must lie between 1 and 4.")

    age_center = float(np.mean(ages))
    age_scale = float(np.std(ages, ddof=1))
    if not np.isfinite(age_scale) or age_scale <= 0:
        raise ValueError("Bulk ages must have positive variance.")
    x_age = (ages - age_center) / age_scale
    x_design = np.column_stack([np.ones_like(x_age), x_age])

    x_final = df.loc[sites].T.copy()
    x_final = x_final.apply(pd.to_numeric, errors="coerce")
    x_final = x_final.fillna(x_final.mean(axis=0))
    x_mat = x_final.to_numpy(dtype=float)

    h_list: List[Array] = []
    gamma0_list: List[Array] = []
    gamma1_list: List[Array] = []
    bpr_cpg_sites: List[str] = []
    row_to_region: List[int] = []
    region_row_starts: List[int] = []

    rss_total = 0.0
    resid_df_total = 0
    region_rss_list: List[float] = []
    region_df_list: List[float] = []
    residual_list: List[Array] = []
    k_per_region_list: List[int] = []
    k_bic_list: List[float] = []
    row_offset = 0

    penalty = np.diag([0.0, float(slope_ridge)])
    xtx_inv = np.linalg.inv(x_design.T @ x_design + penalty)

    for rid, reg_idx_raw in enumerate(regions):
        reg_idx = np.asarray(reg_idx_raw, dtype=int)
        if len(reg_idx) < 2:
            continue
        if np.any(reg_idx < 0) or np.any(reg_idx >= len(sites)):
            raise IndexError(f"Region {rid} contains invalid CpG indices.")

        reg_sites = [sites[i] for i in reg_idx]
        positions = np.asarray([int(s.split("_")[1]) for s in reg_sites], dtype=int)
        y_region = x_mat[:, reg_idx]
        y_prob = np.clip(y_region / methylation_scale, prob_clip, 1.0 - prob_clip)
        z_bulk = ndtri(y_prob)

        if k_basis is None:
            candidate_k = range(
                min(min_k_basis, len(reg_idx)),
                min(max_k_basis, len(reg_idx)) + 1,
            )
        else:
            candidate_k = [k_basis]

        candidate_fits = [
            _fit_region_candidate(
                positions,
                z_bulk,
                x_design,
                xtx_inv,
                k_basis=int(k_r),
                basis_ridge=basis_ridge,
            )
            for k_r in candidate_k
        ]
        selected_idx = int(np.argmin([fit["bic"] for fit in candidate_fits]))
        selected = candidate_fits[selected_idx]

        h = np.asarray(selected["h"], dtype=float)
        beta = np.asarray(selected["beta"], dtype=float)
        residual = np.asarray(selected["residual"], dtype=float)
        k_r = int(h.shape[1])
        g0 = beta[0, :].copy()
        g1 = beta[1, :].copy()

        rss_r = float(np.sum(residual**2))
        df_r = int(max(1, len(ages) - 2) * k_r)
        rss_total += rss_r
        resid_df_total += df_r
        region_rss_list.append(rss_r)
        region_df_list.append(float(df_r))
        residual_list.append(residual.copy())
        k_per_region_list.append(k_r)
        k_bic_list.append(float(selected["bic"]))

        region_row_starts.append(row_offset)
        h_list.append(h)
        gamma0_list.append(g0)
        gamma1_list.append(g1)
        bpr_cpg_sites.extend(reg_sites)
        row_to_region.extend([len(h_list) - 1] * len(reg_sites))
        row_offset += len(reg_sites)

    if len(h_list) == 0:
        raise ValueError("No valid regions were available for BPR fitting.")
    if resid_df_total <= 0 or rss_total <= 0:
        raise ValueError("Could not estimate a positive pooled bulk residual variance.")

    tau2_bulk = float(rss_total / resid_df_total)

    if tau2_shrink_df < 0:
        raise ValueError("tau2_shrink_df must be non-negative.")
    if not 0 < tau2_floor_ratio <= tau2_ceiling_ratio:
        raise ValueError("Require 0 < tau2_floor_ratio <= tau2_ceiling_ratio.")

    region_rss = np.asarray(region_rss_list, dtype=float)
    region_df = np.asarray(region_df_list, dtype=float)
    tau2_region_raw = region_rss / np.maximum(region_df, 1.0)
    tau2_region_shrunk = (
        tau2_shrink_df * tau2_bulk + region_df * tau2_region_raw
    ) / (tau2_shrink_df + region_df)

    lower = max(1e-8, tau2_floor_ratio * tau2_bulk)
    upper = tau2_ceiling_ratio * tau2_bulk
    tau2_region_shrunk = np.clip(tau2_region_shrunk, lower, upper)

    if stage_delta_shrink_df < 0:
        raise ValueError("stage_delta_shrink_df must be non-negative.")
    if not 0 < stage_delta_floor <= stage_delta_ceiling:
        raise ValueError("Require 0 < stage_delta_floor <= stage_delta_ceiling.")

    # Collapse all region-standardized residual information to one sufficient
    # statistic per bulk sample. This makes exhaustive stage-boundary search fast.
    sample_standardized_ss = np.zeros(len(ages), dtype=float)
    components_per_sample = 0
    for rid, residual in enumerate(residual_list):
        tau2_r = max(float(tau2_region_shrunk[rid]), 1e-12)
        sample_standardized_ss += np.sum(residual**2, axis=1) / tau2_r
        components_per_sample += int(residual.shape[1])

    if stage_cutpoints_weeks is not None:
        stage_cutpoints, stage_counts = _validate_stage_cutpoints(
            ages,
            stage_cutpoints_weeks,
            min_stage_samples=min_stage_samples,
        )
        selected_n_stages = len(stage_cutpoints) + 1
        if n_age_stages is not None and int(n_age_stages) != selected_n_stages:
            raise ValueError(
                "n_age_stages conflicts with the number implied by "
                "stage_cutpoints_weeks."
            )
        bulk_stage_ids = np.searchsorted(stage_cutpoints, ages, side="right")
        stage_ss = np.bincount(
            bulk_stage_ids,
            weights=sample_standardized_ss,
            minlength=selected_n_stages,
        ).astype(float)
        stage_component_df = (
            stage_counts.astype(float) * float(components_per_sample)
        )
        raw_for_selection, relative_for_selection = _normalize_stage_deltas(
            stage_ss, stage_component_df
        )
        stage_objective = float(
            np.sum(
                stage_component_df * np.log(relative_for_selection)
                + stage_ss / relative_for_selection
            )
        )
        stage_bic = float(
            stage_objective
            + (selected_n_stages - 1)
            * np.log(max(float(np.sum(stage_component_df)), 2.0))
        )
        stage_selection_n_stages = np.asarray([selected_n_stages], dtype=int)
        stage_selection_bic = np.asarray([stage_bic], dtype=float)
    else:
        selected_stage_model = _select_age_stage_model(
            ages,
            sample_standardized_ss,
            float(components_per_sample),
            min_age_stages=min_age_stages,
            max_age_stages=max_age_stages,
            min_stage_samples=min_stage_samples,
            fixed_n_stages=n_age_stages,
        )
        selected_n_stages = int(selected_stage_model["n_stages"])
        stage_cutpoints = np.asarray(
            selected_stage_model["cutpoints"], dtype=float
        )
        stage_counts = np.asarray(selected_stage_model["counts"], dtype=int)
        bulk_stage_ids = np.asarray(
            selected_stage_model["stage_ids"], dtype=int
        )
        stage_ss = np.asarray(selected_stage_model["stage_ss"], dtype=float)
        stage_component_df = np.asarray(
            selected_stage_model["stage_component_df"], dtype=float
        )
        raw_for_selection = np.asarray(
            selected_stage_model["raw_delta"], dtype=float
        )
        stage_selection_n_stages = np.asarray(
            selected_stage_model["selection_n_stages"], dtype=int
        )
        stage_selection_bic = np.asarray(
            selected_stage_model["selection_bic"], dtype=float
        )

    # Keep the original empirical-Bayes shrinkage behavior, generalized to the
    # automatically selected number of stages.
    stage_delta_raw = np.clip(
        raw_for_selection, stage_delta_floor, stage_delta_ceiling
    )
    shrink_weight = stage_counts / (
        stage_counts + float(stage_delta_shrink_df)
    )
    log_delta = shrink_weight * np.log(stage_delta_raw)
    stage_proportions = stage_counts / np.sum(stage_counts)
    log_floor = float(np.log(stage_delta_floor))
    log_ceiling = float(np.log(stage_delta_ceiling))
    for _ in range(5):
        log_delta = np.clip(log_delta, log_floor, log_ceiling)
        log_delta -= float(np.sum(stage_proportions * log_delta))
    stage_delta_shrunk = np.exp(log_delta)
    stage_labels = _make_stage_labels(selected_n_stages)

    k_per_region = np.asarray(k_per_region_list, dtype=int)
    prior = RegionBPRPrior(
        h_list=h_list,
        gamma0_list=gamma0_list,
        gamma1_list=gamma1_list,
        bpr_cpg_sites=bpr_cpg_sites,
        row_to_region=np.asarray(row_to_region, dtype=int),
        region_row_starts=np.asarray(region_row_starts, dtype=int),
        age_center=age_center,
        age_scale=age_scale,
        tau2_bulk=tau2_bulk,
        tau2_region_raw=tau2_region_raw,
        tau2_region_shrunk=tau2_region_shrunk,
        tau2_region_rss=region_rss,
        tau2_region_df=region_df,
        bulk_rss=float(rss_total),
        bulk_resid_df=int(resid_df_total),
        k_basis=int(np.max(k_per_region)),
        k_basis_per_region=k_per_region,
        k_selection_bic=np.asarray(k_bic_list, dtype=float),
        stage_cutpoints_weeks=np.asarray(stage_cutpoints, dtype=float),
        stage_delta_raw=np.asarray(stage_delta_raw, dtype=float),
        stage_delta_shrunk=np.asarray(stage_delta_shrunk, dtype=float),
        stage_counts=np.asarray(stage_counts, dtype=int),
        stage_labels=stage_labels,
        stage_selection_n_stages=stage_selection_n_stages,
        stage_selection_bic=stage_selection_bic,
    )
    prior.validate()
    return prior


def build_region_variance_table(prior: RegionBPRPrior) -> pd.DataFrame:
    """Return one diagnostic row per fitted region."""
    prior.validate()
    rows = []
    for rid, h in enumerate(prior.h_list):
        rows.append({
            "Region_ID": rid,
            "N_CpG": int(h.shape[0]),
            "K_Basis": int(prior.k_basis_per_region[rid]),
            "K_Selection_BIC": float(prior.k_selection_bic[rid]),
            "Tau2_Raw": float(prior.tau2_region_raw[rid]),
            "Tau2_Shrunk": float(prior.tau2_region_shrunk[rid]),
            "Tau2_Global": float(prior.tau2_bulk),
            "Shrink_Ratio": float(
                prior.tau2_region_shrunk[rid] / prior.tau2_bulk
            ),
            "Age_Slope_Norm": float(
                np.linalg.norm(prior.gamma1_list[rid])
            ),
            "Age_Information_Score": float(
                np.sum(prior.gamma1_list[rid] ** 2)
                / prior.tau2_region_shrunk[rid]
            ),
        })
    return pd.DataFrame(rows)


def build_stage_variance_table(prior: RegionBPRPrior) -> pd.DataFrame:
    """Return shared age-stage variance multiplier diagnostics."""
    prior.validate()
    n_stages = prior.n_age_stages
    lower = np.asarray([-np.inf, *prior.stage_cutpoints_weeks], dtype=float)
    upper = np.asarray([*prior.stage_cutpoints_weeks, np.inf], dtype=float)
    return pd.DataFrame({
        "Stage_ID": np.arange(n_stages, dtype=int),
        "Stage": list(prior.stage_labels),
        "Age_Lower_Weeks": lower,
        "Age_Upper_Weeks": upper,
        "N_Bulk": np.asarray(prior.stage_counts, dtype=int),
        "Delta_Raw": np.asarray(prior.stage_delta_raw, dtype=float),
        "Delta_Shrunk": np.asarray(prior.stage_delta_shrunk, dtype=float),
    })


def build_stage_selection_table(prior: RegionBPRPrior) -> pd.DataFrame:
    """Return BIC values used to select the number of age stages."""
    prior.validate()
    n_values = np.asarray(prior.stage_selection_n_stages, dtype=int)
    bic_values = np.asarray(prior.stage_selection_bic, dtype=float)
    return pd.DataFrame({
        "N_Stages": n_values,
        "BIC": bic_values,
        "Selected": n_values == prior.n_age_stages,
    })


def stable_seed(value: object, base_seed: int = 2026) -> int:
    digest = hashlib.md5(str(value).encode("utf-8")).hexdigest()
    return (int(digest[:8], 16) + int(base_seed)) % (2**32 - 1)


def shortest_hdi(samples: Sequence[float], mass: float = 0.95) -> Tuple[float, float]:
    x = np.sort(np.asarray(samples, dtype=float))
    if len(x) == 0:
        return np.nan, np.nan
    if not 0 < mass < 1:
        raise ValueError("mass must lie between 0 and 1.")
    window = max(1, int(np.floor(mass * len(x))))
    if window >= len(x):
        return float(x[0]), float(x[-1])
    widths = x[window:] - x[: len(x) - window]
    start = int(np.argmin(widths))
    return float(x[start]), float(x[start + window])


@dataclass
class _ActiveRegion:
    rid: int
    h_obs: Array
    y_obs: Array
    gamma0: Array
    gamma1: Array
    eigvals: Array
    eigvecs: Array
    tau2_region: float


class RegionHierarchicalBPRGibbs:
    """Region-indexed Gibbs sampler for one sparse single cell."""

    def __init__(
        self,
        *,
        y_obs: Sequence[int],
        obs_indices: Sequence[int],
        prior: RegionBPRPrior,
        age_min: float = 0.0,
        age_max: float = 200.0,
        min_sites_per_region: int = 1,
        min_active_regions: int = 2,
        sample_tau2: bool = False,
        tau2_prior_strength: float = 1.0,
        use_region_tau2: bool = True,
        region_tau2_scale: float = 1.0,
        random_state: Optional[int] = None,
    ) -> None:
        self.y_obs = np.asarray(y_obs, dtype=int)
        self.obs_indices = np.asarray(obs_indices, dtype=int)
        self.prior = prior
        self.age_min = float(age_min)
        self.age_max = float(age_max)
        self.min_sites_per_region = int(min_sites_per_region)
        self.min_active_regions = int(min_active_regions)
        self.sample_tau2 = bool(sample_tau2)
        self.tau2_prior_strength = float(tau2_prior_strength)
        self.use_region_tau2 = bool(use_region_tau2)
        self.region_tau2_scale = float(region_tau2_scale)
        self.rng = np.random.default_rng(random_state)

        prior.validate()
        if len(self.y_obs) != len(self.obs_indices):
            raise ValueError("y_obs and obs_indices must have equal length.")
        if not np.all(np.isin(self.y_obs, [0, 1])):
            raise ValueError("y_obs must contain only 0/1 values.")
        if len(self.obs_indices) == 0:
            raise ValueError("No observed CpGs were supplied.")
        if np.any(self.obs_indices < 0) or np.any(
            self.obs_indices >= len(prior.bpr_cpg_sites)
        ):
            raise IndexError("obs_indices contains values outside the BPR site range.")
        if not self.age_min < self.age_max:
            raise ValueError("age_min must be smaller than age_max.")
        if self.tau2_prior_strength <= 0:
            raise ValueError("tau2_prior_strength must be positive.")
        if self.region_tau2_scale <= 0:
            raise ValueError("region_tau2_scale must be positive.")
        if self.use_region_tau2 and self.sample_tau2:
            raise ValueError(
                "For v2, use_region_tau2=True requires sample_tau2=False. "
                "First compare fixed shrunken tau2_r values."
            )

        self.x_min = (self.age_min - prior.age_center) / prior.age_scale
        self.x_max = (self.age_max - prior.age_center) / prior.age_scale
        self.n_age_stages = prior.n_age_stages
        self.stage_x_cutpoints = (
            np.asarray(prior.stage_cutpoints_weeks, dtype=float) - prior.age_center
        ) / prior.age_scale
        if len(self.stage_x_cutpoints) > 0:
            if np.any(self.stage_x_cutpoints <= self.x_min) or np.any(
                self.stage_x_cutpoints >= self.x_max
            ):
                raise ValueError(
                    "All age-stage boundaries must lie strictly inside "
                    "[age_min, age_max]."
                )
            if not np.all(np.diff(self.stage_x_cutpoints) > 0):
                raise ValueError("Age-stage boundaries must be strictly increasing.")
        self.stage_x_bounds = np.asarray(
            [self.x_min, *self.stage_x_cutpoints, self.x_max], dtype=float
        )
        self.active_regions = self._build_active_regions()
        if len(self.active_regions) < self.min_active_regions:
            raise ValueError(
                f"Too few active regions: {len(self.active_regions)} < "
                f"{self.min_active_regions}."
            )

        self.n_obs_used = int(sum(len(r.y_obs) for r in self.active_regions))
        self.n_active_regions = int(len(self.active_regions))

        # Bulk residuals act as strong information for one shared tau2.
        # Strength=1 uses all pooled bulk residual information; lower values
        # weaken it without changing its posterior mean materially.
        self.bulk_df_eff = max(
            1.0, float(prior.bulk_resid_df) * self.tau2_prior_strength
        )
        self.bulk_rss_eff = (
            float(prior.bulk_rss) * self.tau2_prior_strength
        )

    def _stage_id_from_x(self, x_age: float) -> int:
        """Return the ordered age-stage index for a standardized age."""
        return int(np.searchsorted(self.stage_x_cutpoints, x_age, side="right"))

    def _stage_delta_from_x(self, x_age: float) -> float:
        stage_id = self._stage_id_from_x(x_age)
        return float(self.prior.stage_delta_shrunk[stage_id])

    def _build_active_regions(self) -> List[_ActiveRegion]:
        row_region = self.prior.row_to_region[self.obs_indices]
        active: List[_ActiveRegion] = []

        for rid in np.unique(row_region):
            mask = row_region == rid
            if int(mask.sum()) < self.min_sites_per_region:
                continue

            global_rows = self.obs_indices[mask]
            local_rows = global_rows - self.prior.region_row_starts[int(rid)]
            h_full = self.prior.h_list[int(rid)]
            if np.any(local_rows < 0) or np.any(local_rows >= h_full.shape[0]):
                raise IndexError(f"Region {rid}: invalid local row mapping.")

            h_obs = h_full[local_rows, :]
            hth = h_obs.T @ h_obs
            eigvals, eigvecs = np.linalg.eigh(hth)
            eigvals = np.maximum(eigvals, 0.0)

            if self.use_region_tau2:
                tau2_r = float(
                    self.prior.tau2_region_shrunk[int(rid)]
                    * self.region_tau2_scale
                )
            else:
                tau2_r = float(
                    self.prior.tau2_bulk * self.region_tau2_scale
                )

            active.append(
                _ActiveRegion(
                    rid=int(rid),
                    h_obs=h_obs,
                    y_obs=self.y_obs[mask],
                    gamma0=self.prior.gamma0_list[int(rid)],
                    gamma1=self.prior.gamma1_list[int(rid)],
                    eigvals=eigvals,
                    eigvecs=eigvecs,
                    tau2_region=tau2_r,
                )
            )
        return active

    def _initial_x(self, grid_size: int = 101) -> float:
        """Initialize age from a fixed-curve Bernoulli likelihood grid."""
        x_grid = np.linspace(self.x_min, self.x_max, grid_size)
        loglik = np.zeros(grid_size, dtype=float)
        eps = 1e-8

        for region in self.active_regions:
            eta0 = region.h_obs @ region.gamma0
            eta1 = region.h_obs @ region.gamma1
            eta = eta0[None, :] + x_grid[:, None] * eta1[None, :]
            p = np.clip(ndtr(eta), eps, 1.0 - eps)
            y = region.y_obs[None, :]
            loglik += np.sum(y * np.log(p) + (1 - y) * np.log(1 - p), axis=1)

        return float(x_grid[int(np.argmax(loglik))])

    def _sample_latent_z(self, region: _ActiveRegion, w: Array) -> Array:
        """Vectorized Albert-Chib truncated-normal update."""
        eta = region.h_obs @ w
        cdf_at_zero = np.clip(ndtr(-eta), 1e-12, 1.0 - 1e-12)
        u = self.rng.random(len(eta))

        q = np.empty(len(eta), dtype=float)
        positive = region.y_obs == 1
        q[positive] = cdf_at_zero[positive] + u[positive] * (
            1.0 - cdf_at_zero[positive]
        )
        q[~positive] = u[~positive] * cdf_at_zero[~positive]
        q = np.clip(q, 1e-12, 1.0 - 1e-12)
        return eta + ndtri(q)

    def _sample_w(
        self,
        region: _ActiveRegion,
        z: Array,
        x_age: float,
        tau2_shared: float,
    ) -> Array:
        tau2_base = (
            region.tau2_region
            if self.use_region_tau2
            else tau2_shared
        )
        tau2 = tau2_base * self._stage_delta_from_x(x_age)
        mu = region.gamma0 + x_age * region.gamma1
        precision_diag = region.eigvals + 1.0 / tau2
        q = region.eigvecs

        rhs = region.h_obs.T @ z + mu / tau2
        mean = q @ ((q.T @ rhs) / precision_diag)
        noise = q @ (self.rng.standard_normal(len(mu)) / np.sqrt(precision_diag))
        return mean + noise

    def _sample_x_age(
        self,
        w_list: Sequence[Array],
        tau2_shared: float,
    ) -> float:
        """
        Draw age from the exact piecewise truncated-normal conditional.

        Within each selected age stage delta_s is fixed, so the conditional is
        normal. The stage is sampled using its integrated posterior mass.
        """
        n_stages = self.n_age_stages
        stage_log_weights = np.full(n_stages, -np.inf, dtype=float)
        stage_means = np.full(n_stages, np.nan, dtype=float)
        stage_sds = np.full(n_stages, np.nan, dtype=float)

        for stage_id in range(n_stages):
            delta = float(self.prior.stage_delta_shrunk[stage_id])
            lower = float(self.stage_x_bounds[stage_id])
            upper = float(self.stage_x_bounds[stage_id + 1])

            numerator = 0.0
            precision = 0.0
            quadratic_constant = 0.0
            log_variance_term = 0.0

            for region, w in zip(self.active_regions, w_list):
                tau2_base = (
                    region.tau2_region
                    if self.use_region_tau2
                    else tau2_shared
                )
                tau2_eff = tau2_base * delta
                centered_w = w - region.gamma0
                k_r = len(w)

                numerator += float(region.gamma1 @ centered_w / tau2_eff)
                precision += float(region.gamma1 @ region.gamma1 / tau2_eff)
                quadratic_constant += float(centered_w @ centered_w / tau2_eff)
                log_variance_term += float(k_r * np.log(tau2_eff))

            if not np.isfinite(precision) or precision <= 1e-12:
                continue

            mean = numerator / precision
            sd = np.sqrt(1.0 / precision)
            z_lower = (lower - mean) / sd
            z_upper = (upper - mean) / sd
            log_interval_mass = _log_standard_normal_interval(z_lower, z_upper)
            if not np.isfinite(log_interval_mass):
                continue

            completed_square = quadratic_constant - numerator**2 / precision
            stage_log_weights[stage_id] = (
                -0.5 * (completed_square + log_variance_term)
                + 0.5 * np.log(2.0 * np.pi / precision)
                + log_interval_mass
            )
            stage_means[stage_id] = mean
            stage_sds[stage_id] = sd

        if not np.any(np.isfinite(stage_log_weights)):
            raise ValueError("Active regions contain too little age-slope information.")

        probabilities = np.exp(stage_log_weights - logsumexp(stage_log_weights))
        stage_id = int(self.rng.choice(n_stages, p=probabilities))
        mean = float(stage_means[stage_id])
        sd = float(stage_sds[stage_id])
        lower = float(self.stage_x_bounds[stage_id])
        upper = float(self.stage_x_bounds[stage_id + 1])
        a = (lower - mean) / sd
        b = (upper - mean) / sd
        return float(
            truncnorm.rvs(a, b, loc=mean, scale=sd, random_state=self.rng)
        )

    def _sample_tau2(self, w_list: Sequence[Array], x_age: float) -> float:
        if self.use_region_tau2:
            return float(np.mean([r.tau2_region for r in self.active_regions]))
        if not self.sample_tau2:
            return float(self.prior.tau2_bulk * self.region_tau2_scale)

        cell_rss = 0.0
        n_coeff = 0
        delta = self._stage_delta_from_x(x_age)
        for region, w in zip(self.active_regions, w_list):
            resid = w - (region.gamma0 + x_age * region.gamma1)
            cell_rss += float((resid @ resid) / delta)
            n_coeff += int(len(resid))

        # Weak proper IG component plus the pooled bulk residual sufficient stats.
        a0 = 2.1
        b0 = (a0 - 1.0) * self.prior.tau2_bulk
        shape = a0 + 0.5 * (self.bulk_df_eff + n_coeff)
        scale = b0 + 0.5 * (self.bulk_rss_eff + cell_rss)
        return float(invgamma.rvs(a=shape, scale=scale, random_state=self.rng))

    def run(
        self,
        *,
        burn_in: int = 500,
        n_samples: int = 1000,
        thin: int = 1,
        init_age: Optional[float] = None,
        return_w_mean: bool = False,
    ) -> Dict[str, object]:
        if burn_in < 0 or n_samples < 1 or thin < 1:
            raise ValueError("Invalid MCMC iteration settings.")

        if init_age is None:
            x_age = self._initial_x()
        else:
            x_age = (float(init_age) - self.prior.age_center) / self.prior.age_scale
            x_age = float(np.clip(x_age, self.x_min, self.x_max))

        tau2 = float(self.prior.tau2_bulk * self.region_tau2_scale)
        w_list = [
            r.gamma0 + x_age * r.gamma1 for r in self.active_regions
        ]

        total_iterations = burn_in + n_samples * thin
        age_draws = np.empty(n_samples, dtype=float)
        tau2_draws = np.empty(n_samples, dtype=float)
        stage_id_draws = np.empty(n_samples, dtype=int)
        stage_delta_draws = np.empty(n_samples, dtype=float)

        w_sum: Optional[List[Array]] = None
        if return_w_mean:
            w_sum = [np.zeros_like(w) for w in w_list]

        saved = 0
        for iteration in range(total_iterations):
            z_list = [
                self._sample_latent_z(region, w)
                for region, w in zip(self.active_regions, w_list)
            ]

            w_list = [
                self._sample_w(region, z, x_age, tau2)
                for region, z in zip(self.active_regions, z_list)
            ]

            x_age = self._sample_x_age(w_list, tau2)
            tau2 = self._sample_tau2(w_list, x_age)

            if iteration >= burn_in and (iteration - burn_in) % thin == 0:
                age_draws[saved] = self.prior.age_center + self.prior.age_scale * x_age
                tau2_draws[saved] = tau2
                stage_id_draws[saved] = self._stage_id_from_x(x_age)
                stage_delta_draws[saved] = self._stage_delta_from_x(x_age)
                if w_sum is not None:
                    for ridx, w in enumerate(w_list):
                        w_sum[ridx] += w
                saved += 1

        if saved != n_samples:
            raise RuntimeError("Internal error: unexpected number of retained samples.")

        hdi_low, hdi_high = shortest_hdi(age_draws, mass=0.95)
        ci_low, ci_high = np.quantile(age_draws, [0.025, 0.975])
        result: Dict[str, object] = {
            "Pred_Age": float(np.mean(age_draws)),
            "Pred_Median": float(np.median(age_draws)),
            "Pred_Mode_Approx": float(
                np.histogram(age_draws, bins="auto")[1][
                    np.argmax(np.histogram(age_draws, bins="auto")[0])
                ]
            ),
            "Age_SD": float(np.std(age_draws, ddof=1)),
            "CI_Low": float(ci_low),
            "CI_High": float(ci_high),
            "HDI_Low": hdi_low,
            "HDI_High": hdi_high,
            "Tau2_Mean": float(np.mean(tau2_draws)),
            "Tau2_SD": float(np.std(tau2_draws, ddof=1)),
            "Active_Tau2_Min": float(
                np.min([r.tau2_region for r in self.active_regions])
            ),
            "Active_Tau2_Median": float(
                np.median([r.tau2_region for r in self.active_regions])
            ),
            "Active_Tau2_Max": float(
                np.max([r.tau2_region for r in self.active_regions])
            ),
            "Obs_Sites": int(self.n_obs_used),
            "Active_Regions": int(self.n_active_regions),
            "Mean_Sites_Per_Region": float(self.n_obs_used / self.n_active_regions),
            "Age_Boundary_Rate": float(
                np.mean(
                    (age_draws <= self.age_min + 1.0)
                    | (age_draws >= self.age_max - 1.0)
                )
            ),
            "age_samples": age_draws,
            "tau2_samples": tau2_draws,
            "N_Age_Stages": int(self.n_age_stages),
            "Stage_Young_Rate": float(
                np.mean(stage_id_draws == 0)
                if self.n_age_stages >= 2 else 0.0
            ),
            "Stage_Middle_Rate": float(
                np.mean(
                    (stage_id_draws > 0)
                    & (stage_id_draws < self.n_age_stages - 1)
                )
                if self.n_age_stages >= 3 else (
                    1.0 if self.n_age_stages == 1 else 0.0
                )
            ),
            "Stage_Old_Rate": float(
                np.mean(stage_id_draws == self.n_age_stages - 1)
                if self.n_age_stages >= 2 else 0.0
            ),
            "Stage_Rates": {
                label: float(np.mean(stage_id_draws == stage_id))
                for stage_id, label in enumerate(self.prior.stage_labels)
            },
            "Stage_Delta_Mean": float(np.mean(stage_delta_draws)),
            "stage_id_samples": stage_id_draws,
            "stage_delta_samples": stage_delta_draws,
            "active_region_ids": np.asarray(
                [r.rid for r in self.active_regions], dtype=int
            ),
        }
        if w_sum is not None:
            result["w_region_mean"] = [w / n_samples for w in w_sum]
        return result


def read_cov_observations(
    cell_path: str,
    site_to_index: Dict[str, int],
    *,
    binary_rule: str = "majority",
) -> Tuple[Array, Array, int]:
    """Read one Bismark-like .cov/.cov.gz file and return matched observations."""
    sc_df = pd.read_csv(
        cell_path,
        sep="\t",
        header=None,
        names=["chr", "start", "end", "pct", "meth", "unmeth"],
        dtype={"chr": str},
    )
    sc_df["chr"] = sc_df["chr"].astype(str).str.replace("chr", "", regex=False)
    sc_df["site"] = "chr" + sc_df["chr"] + "_" + sc_df["start"].astype(str)
    sc_df = sc_df[sc_df["site"].isin(site_to_index)].copy()
    if sc_df.empty:
        return np.asarray([], dtype=int), np.asarray([], dtype=int), 0

    sc_df["meth"] = pd.to_numeric(sc_df["meth"], errors="coerce").fillna(0.0)
    sc_df["unmeth"] = pd.to_numeric(sc_df["unmeth"], errors="coerce").fillna(0.0)
    grouped = sc_df.groupby("site", as_index=False)[["meth", "unmeth"]].sum()
    total = grouped["meth"].to_numpy(float) + grouped["unmeth"].to_numpy(float)
    valid = total > 0
    grouped = grouped.loc[valid].copy()
    total = total[valid]

    obs_indices = grouped["site"].map(site_to_index).to_numpy(dtype=int)
    meth = grouped["meth"].to_numpy(dtype=float)
    unmeth = grouped["unmeth"].to_numpy(dtype=float)

    if binary_rule == "majority":
        y_obs = (meth > unmeth).astype(int)
    elif binary_rule == "any_methylated":
        y_obs = (meth > 0).astype(int)
    else:
        raise ValueError("binary_rule must be 'majority' or 'any_methylated'.")

    return obs_indices, y_obs, int(np.sum(total))
