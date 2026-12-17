"""Statistical feature drift detection for tabular reference and production data.

Only configured feature columns are read; IDs, targets, and model predictions
are ignored. Numeric value distributions use a two-sided KS statistic. Tied
numeric samples use a fixed-seed permutation p-value; untied samples use
SciPy's asymptotic KS p-value. Numeric missingness is tested separately with
Fisher's exact test. Categorical Pearson tests use a fixed-seed permutation
p-value when any expected cell count is below five.

All valid p-values (numeric KS, numeric missingness, categorical tests) form
one Benjamini-Hochberg family. Numeric value drift requires both adjusted KS
p-value below alpha and finite-value PSI at/above threshold. Numeric
missingness drift separately requires both adjusted Fisher p-value below
alpha and binary missingness PSI at/above threshold. A feature is drifted if
either signal passes. Categorical drift requires adjusted p-value and PSI to
pass. Thus significance alone cannot bypass the practical-effect threshold.
This reports feature distribution changes only; model performance is not
assessed.
"""

from collections import Counter
from dataclasses import dataclass
from typing import Literal
import zlib

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, fisher_exact, ks_2samp

from src.config import DEFAULT_CONFIG, PipelineConfig
from src.preprocessing import get_model_feature_columns


_PERMUTATION_COUNT = 499
_PERMUTATION_RANDOM_STATE = 42
_MIN_EXPECTED_CHI2_COUNT = 5.0
_PSI_PSEUDOCOUNT = 1e-6


@dataclass(frozen=True)
class FeatureDriftResult:
    """Distribution-test and PSI results for one configured input feature.

    ``test_*`` describes numerical values (KS) or categories (chi-square).
    Numerical features also expose separate missingness-test results. ``psi``
    is full feature PSI including missingness; ``value_psi`` and
    ``missingness_psi`` expose the numerical components. A feature entirely
    missing in both data sets is not evaluable and has no p-values or PSI.
    """

    feature_name: str
    feature_type: Literal["numerical", "categorical"]
    test_method: str | None
    test_statistic: float | None
    raw_p_value: float | None
    adjusted_p_value: float | None
    psi: float | None
    drift_detected: bool
    evaluable: bool
    not_evaluable_reason: str | None = None
    value_psi: float | None = None
    missingness_test_method: str | None = None
    missingness_test_statistic: float | None = None
    missingness_raw_p_value: float | None = None
    missingness_adjusted_p_value: float | None = None
    missingness_psi: float | None = None
    value_drift_detected: bool = False
    missingness_drift_detected: bool = False


@dataclass(frozen=True)
class DriftReport:
    """Overall feature-drift summary; model performance is not assessed."""

    feature_results: tuple[FeatureDriftResult, ...]
    overall_drift_detected: bool
    drifted_feature_count: int
    total_features: int
    evaluable_feature_count: int
    not_evaluable_feature_count: int
    statistical_test_count: int
    reference_rows: int
    production_rows: int
    summary: str
    interpretation: str = "Feature distribution drift only; model performance is not assessed."


def _benjamini_hochberg(p_values: list[float]) -> list[float]:
    """Return monotone Benjamini-Hochberg adjusted p-values in input order."""
    if not p_values:
        return []
    values = np.asarray(p_values, dtype=float)
    if np.any(~np.isfinite(values)) or np.any((values < 0) | (values > 1)):
        raise ValueError("p-values must be finite values between 0 and 1")
    order = np.argsort(values, kind="stable")
    ranked = values[order] * len(values) / np.arange(1, len(values) + 1)
    adjusted_sorted = np.minimum.accumulate(ranked[::-1])[::-1]
    adjusted = np.empty_like(adjusted_sorted)
    adjusted[order] = np.minimum(adjusted_sorted, 1.0)
    return adjusted.tolist()


def _safe_proportions(counts: np.ndarray) -> np.ndarray:
    """Normalize counts with a small count-scale pseudocount for finite PSI."""
    proportions = counts.astype(float) / counts.sum()
    smoothed = proportions + _PSI_PSEUDOCOUNT
    return smoothed / smoothed.sum()


def _psi_from_counts(reference_counts: np.ndarray,
                     production_counts: np.ndarray) -> float:
    """Calculate PSI for aligned, nonempty bins with zero-count smoothing."""
    if reference_counts.shape != production_counts.shape or reference_counts.size == 0:
        raise ValueError("PSI requires equally sized, nonempty count arrays")
    reference_share = _safe_proportions(reference_counts)
    production_share = _safe_proportions(production_counts)
    return float(np.sum(
        (production_share - reference_share)
        * np.log(production_share / reference_share)
    ))


def _numeric_values(series: pd.Series, feature_name: str) -> np.ndarray:
    """Convert a numeric feature and reject nonnumeric non-missing values."""
    converted = pd.to_numeric(series, errors="coerce")
    invalid = series.notna() & converted.isna()
    if invalid.any():
        raise ValueError(f"Numerical feature {feature_name!r} contains nonnumeric values")
    return converted.to_numpy(dtype=float, na_value=np.nan)


def _stable_seed(feature_name: str, test_name: str) -> int:
    """Derive a stable per-feature seed without randomized Python hashing."""
    payload = f"{_PERMUTATION_RANDOM_STATE}:{test_name}:{feature_name}".encode("utf-8")
    return zlib.crc32(payload) & 0xFFFFFFFF


def _ks_statistic_from_codes(codes: np.ndarray,
                             reference_size: int,
                             category_count: int) -> float:
    """Compute two-sample KS distance from ordered-value category codes."""
    reference_counts = np.bincount(codes[:reference_size], minlength=category_count)
    production_counts = np.bincount(codes[reference_size:], minlength=category_count)
    reference_cdf = np.cumsum(reference_counts) / reference_size
    production_cdf = np.cumsum(production_counts) / (len(codes) - reference_size)
    return float(np.max(np.abs(reference_cdf - production_cdf)))


def _two_sample_ks_test(
    reference: np.ndarray,
    production: np.ndarray,
    feature_name: str,
) -> tuple[float, float, str]:
    """Run two-sided KS; permute group labels for tied pooled values.

    The permutation test preserves sample sizes and uses the observed KS
    distance as a two-sided statistic. Its plus-one Monte Carlo p-value uses
    499 permutations, has minimum resolution 1/500, and assumes independent,
    exchangeable observations. Untied data use SciPy's asymptotic p-value.
    """
    combined = np.concatenate((reference, production))
    if np.unique(combined).size == combined.size:
        result = ks_2samp(reference, production,
                          alternative="two-sided", method="asymp")
        return float(result.statistic), float(result.pvalue), "ks_asymptotic"

    _, codes = np.unique(combined, return_inverse=True)
    category_count = int(codes.max()) + 1
    reference_size = len(reference)
    observed = _ks_statistic_from_codes(codes, reference_size, category_count)
    rng = np.random.default_rng(_stable_seed(feature_name, "ks"))
    exceedances = 0
    for _ in range(_PERMUTATION_COUNT):
        permuted_codes = codes[rng.permutation(len(codes))]
        statistic = _ks_statistic_from_codes(
            permuted_codes, reference_size, category_count)
        exceedances += statistic >= observed - 1e-12
    return observed, (exceedances + 1) / (_PERMUTATION_COUNT + 1), "ks_permutation"


def _numeric_bin_edges(reference_finite: np.ndarray) -> np.ndarray:
    """Create reference-quantile bins, with a narrow constant-data fallback."""
    quantiles = np.quantile(reference_finite, np.linspace(0.0, 1.0, 11))
    if np.unique(reference_finite).size == 1:
        center = float(reference_finite[0])
        width = max(abs(center) * 1e-6, 1e-6)
        return np.array([-np.inf, center - width, center + width, np.inf])
    interior = np.unique(quantiles[1:-1])
    return np.unique(np.concatenate(([-np.inf], interior, [np.inf])))


def _numeric_psi_components(
    reference: np.ndarray,
    production: np.ndarray,
) -> tuple[float, float | None, float]:
    """Return full PSI, finite-value PSI, and binary missingness PSI.

    NaN and either infinity share a missingness bin. Numeric value PSI uses
    reference-derived quantiles. If reference has no finite values but
    production does, full PSI falls back to finite-vs-missing proportions
    because no value bins can be learned from the reference.
    """
    ref_finite = reference[np.isfinite(reference)]
    prod_finite = production[np.isfinite(production)]
    ref_missing = len(reference) - len(ref_finite)
    prod_missing = len(production) - len(prod_finite)
    missing_psi = _psi_from_counts(
        np.array([ref_missing, len(ref_finite)]),
        np.array([prod_missing, len(prod_finite)]),
    )
    if ref_finite.size == 0:
        full_psi = _psi_from_counts(
            np.array([len(ref_finite), ref_missing]),
            np.array([len(prod_finite), prod_missing]),
        )
        return full_psi, None, missing_psi

    edges = _numeric_bin_edges(ref_finite)
    ref_counts = np.histogram(ref_finite, bins=edges)[0]
    prod_counts = np.histogram(prod_finite, bins=edges)[0]
    value_psi = (_psi_from_counts(ref_counts, prod_counts)
                 if prod_finite.size else None)
    full_psi = _psi_from_counts(
        np.append(ref_counts, ref_missing), np.append(prod_counts, prod_missing))
    return full_psi, value_psi, missing_psi


class _MissingCategory:
    """Unique hashable marker for missing categorical values."""


_MISSING_CATEGORY = _MissingCategory()


def _categorical_counts(series: pd.Series) -> Counter:
    """Count categories with missing values represented as one level."""
    counts: Counter = Counter()
    for value in series.to_numpy(dtype=object):
        key = _MISSING_CATEGORY if pd.isna(value) else value
        try:
            counts[key] += 1
        except TypeError as error:
            raise ValueError("Categorical feature values must be hashable") from error
    return counts


def _pearson_statistic(contingency: np.ndarray) -> tuple[float, np.ndarray]:
    """Calculate Pearson chi-square statistic and expected cell frequencies."""
    row_totals = contingency.sum(axis=1, keepdims=True)
    column_totals = contingency.sum(axis=0, keepdims=True)
    expected = row_totals @ column_totals / contingency.sum()
    statistic = float(np.sum((contingency - expected) ** 2 / expected))
    return statistic, expected


def _permutation_contingency_p_value(
    pooled_codes: np.ndarray,
    reference_size: int,
    observed_statistic: float,
    feature_name: str,
) -> float:
    """Calculate conditional Monte Carlo p-value for a 2-by-K table."""
    pooled_counts = np.bincount(pooled_codes)
    total_rows = len(pooled_codes)
    expected = np.outer(
        np.array([reference_size, total_rows - reference_size]), pooled_counts
    ) / total_rows
    rng = np.random.default_rng(_stable_seed(feature_name, "categorical"))
    exceedances = 0
    for _ in range(_PERMUTATION_COUNT):
        selected = rng.permutation(total_rows)[:reference_size]
        ref_counts = np.bincount(pooled_codes[selected], minlength=len(pooled_counts))
        table = np.vstack((ref_counts, pooled_counts - ref_counts))
        statistic = float(np.sum((table - expected) ** 2 / expected))
        exceedances += statistic >= observed_statistic - 1e-12
    return (exceedances + 1) / (_PERMUTATION_COUNT + 1)


def _categorical_test_and_psi(
    reference: pd.Series,
    production: pd.Series,
    feature_name: str,
) -> tuple[float, float, float, str]:
    """Test unioned category levels; permute when chi-square cells are sparse.

    Unseen categories remain in the union. Sparse levels are not discarded:
    their counts remain in the Pearson statistic, whose p-value is estimated
    by label permutation when expected frequencies are below five. The
    asymptotic branch uses SciPy only when every expected count is at least 5.
    """
    ref_counts = _categorical_counts(reference)
    prod_counts = _categorical_counts(production)
    categories = list(ref_counts)
    categories.extend(category for category in prod_counts if category not in ref_counts)
    category_index = {category: index for index, category in enumerate(categories)}

    def encode(series: pd.Series) -> np.ndarray:
        codes = []
        for value in series.to_numpy(dtype=object):
            key = _MISSING_CATEGORY if pd.isna(value) else value
            try:
                codes.append(category_index[key])
            except TypeError as error:
                raise ValueError("Categorical feature values must be hashable") from error
        return np.asarray(codes, dtype=np.int64)

    ref_codes = encode(reference)
    prod_codes = encode(production)
    pooled_codes = np.concatenate((ref_codes, prod_codes))
    ref_vector = np.bincount(ref_codes, minlength=len(categories))
    prod_vector = np.bincount(prod_codes, minlength=len(categories))
    table = np.vstack((ref_vector, prod_vector))
    psi = _psi_from_counts(ref_vector, prod_vector)
    if len(categories) == 1:
        return 0.0, 1.0, psi, "chi_square_degenerate"
    statistic, expected = _pearson_statistic(table)
    if np.min(expected) < _MIN_EXPECTED_CHI2_COUNT:
        p_value = _permutation_contingency_p_value(
            pooled_codes, len(reference), statistic, feature_name)
        method = "chi_square_permutation"
    else:
        p_value = float(chi2_contingency(table, correction=False).pvalue)
        method = "chi_square_asymptotic"
    return statistic, p_value, psi, method


def _validate_thresholds(config: PipelineConfig) -> None:
    """Reject non-finite or out-of-range drift configuration values."""
    drift = config.drift
    try:
        alpha_finite = np.isfinite(drift.significance_level)
        psi_finite = np.isfinite(drift.psi_threshold)
    except TypeError as error:
        raise ValueError("Drift thresholds must be numeric and finite") from error
    if not alpha_finite or not 0 < drift.significance_level < 1:
        raise ValueError("Drift significance_level must be finite and between 0 and 1")
    if not psi_finite or drift.psi_threshold < 0:
        raise ValueError("Drift psi_threshold must be finite and nonnegative")
    minimum = drift.min_samples_per_split
    if (isinstance(minimum, bool) or not isinstance(minimum, (int, np.integer))
            or minimum < 2):
        raise ValueError("Drift min_samples_per_split must be a finite integer of at least 2")


def detect_data_drift(
    reference_data: pd.DataFrame,
    production_data: pd.DataFrame,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> DriftReport:
    """Compare configured reference and production feature distributions.

    Numeric KS tests omit non-finite values; missingness uses two-sided Fisher
    exact tests on missing/observed counts. Categorical missing values form a
    category. Tied numeric and sparse categorical tests use fixed-seed
    permutation p-values (499 draws; resolution 1/500) and assume independent,
    exchangeable observations. All valid p-values share one BH correction
    family. A feature entirely missing in both datasets is not evaluable for
    either type. Results concern input drift only, not model performance.
    """
    _validate_thresholds(config)
    if not isinstance(reference_data, pd.DataFrame) or not isinstance(production_data, pd.DataFrame):
        raise TypeError("Reference and production inputs must be Pandas DataFrames")
    if reference_data.empty or production_data.empty:
        raise ValueError("Reference and production datasets must not be empty")
    minimum = config.drift.min_samples_per_split
    for name, frame in (("reference", reference_data), ("production", production_data)):
        if len(frame) < minimum:
            raise ValueError(f"{name} data has {len(frame)} rows; at least {minimum} are required")

    feature_columns = get_model_feature_columns(config)
    numeric_features = set(config.features.numerical_features)
    categorical_features = set(config.features.categorical_features)
    for name, frame in (("reference", reference_data), ("production", production_data)):
        missing = [column for column in feature_columns if column not in frame.columns]
        if missing:
            raise ValueError(f"{name} data is missing required feature columns: {missing}")

    records: list[dict[str, object]] = []
    p_value_refs: list[tuple[int, str, float]] = []
    for feature_name in feature_columns:
        if feature_name in numeric_features:
            ref = _numeric_values(reference_data[feature_name], feature_name)
            prod = _numeric_values(production_data[feature_name], feature_name)
            ref_finite, prod_finite = ref[np.isfinite(ref)], prod[np.isfinite(prod)]
            ref_missing, prod_missing = len(ref) - len(ref_finite), len(prod) - len(prod_finite)
            both_missing = ref_finite.size == 0 and prod_finite.size == 0
            record: dict[str, object] = {
                "feature_name": feature_name, "feature_type": "numerical",
                "test_method": None, "test_statistic": None, "raw_p_value": None,
                "adjusted_p_value": None, "psi": None, "value_psi": None,
                "missingness_test_method": None, "missingness_test_statistic": None,
                "missingness_raw_p_value": None, "missingness_adjusted_p_value": None,
                "missingness_psi": None, "value_drift_detected": False,
                "missingness_drift_detected": False, "drift_detected": False,
                "evaluable": not both_missing,
                "not_evaluable_reason": (
                    "Feature is entirely missing/non-finite in both datasets"
                    if both_missing else None
                ),
            }
            if not both_missing:
                full_psi, value_psi, missing_psi = _numeric_psi_components(ref, prod)
                missing_stat = prod_missing / len(prod) - ref_missing / len(ref)
                table = np.asarray([
                    [ref_missing, len(ref) - ref_missing],
                    [prod_missing, len(prod) - prod_missing],
                ], dtype=np.int64)
                missing_test = fisher_exact(table, alternative="two-sided")
                record.update({
                    "psi": full_psi, "value_psi": value_psi,
                    "missingness_psi": missing_psi,
                    "missingness_test_method": "fisher_exact_two_sided",
                    "missingness_test_statistic": float(missing_stat),
                    "missingness_raw_p_value": float(missing_test.pvalue),
                })
                p_value_refs.append((len(records), "missingness_adjusted_p_value",
                                     float(missing_test.pvalue)))
                if ref_finite.size and prod_finite.size:
                    statistic, p_value, method = _two_sample_ks_test(
                        ref_finite, prod_finite, feature_name)
                    record.update({
                        "test_method": method, "test_statistic": statistic,
                        "raw_p_value": p_value,
                    })
                    p_value_refs.append((len(records), "adjusted_p_value", p_value))
            records.append(record)

        elif feature_name in categorical_features:
            ref_series, prod_series = reference_data[feature_name], production_data[feature_name]
            both_missing = ref_series.isna().all() and prod_series.isna().all()
            record = {
                "feature_name": feature_name, "feature_type": "categorical",
                "test_method": None, "test_statistic": None, "raw_p_value": None,
                "adjusted_p_value": None, "psi": None, "value_psi": None,
                "missingness_test_method": None, "missingness_test_statistic": None,
                "missingness_raw_p_value": None, "missingness_adjusted_p_value": None,
                "missingness_psi": None, "value_drift_detected": False,
                "missingness_drift_detected": False, "drift_detected": False,
                "evaluable": not both_missing,
                "not_evaluable_reason": (
                    "Feature is entirely missing in both datasets" if both_missing else None
                ),
            }
            if not both_missing:
                statistic, p_value, psi, method = _categorical_test_and_psi(
                    ref_series, prod_series, feature_name)
                record.update({
                    "test_method": method, "test_statistic": statistic,
                    "raw_p_value": p_value, "psi": psi, "value_psi": psi,
                })
                p_value_refs.append((len(records), "adjusted_p_value", p_value))
            records.append(record)
        else:
            raise ValueError(f"Feature {feature_name!r} has no configured feature type")

    adjusted_values = _benjamini_hochberg([entry[2] for entry in p_value_refs])
    for (record_index, result_key, _), adjusted in zip(p_value_refs, adjusted_values):
        records[record_index][result_key] = adjusted

    alpha, threshold = config.drift.significance_level, config.drift.psi_threshold
    results: list[FeatureDriftResult] = []
    for record in records:
        value_psi = record["value_psi"]
        missing_psi = record["missingness_psi"]
        value_p = record["adjusted_p_value"]
        missing_p = record["missingness_adjusted_p_value"]
        value_drift = bool(value_p is not None and value_psi is not None
                           and value_p < alpha and value_psi >= threshold)
        missing_drift = bool(missing_p is not None and missing_psi is not None
                             and missing_p < alpha and missing_psi >= threshold)
        results.append(FeatureDriftResult(
            feature_name=record["feature_name"],
            feature_type=record["feature_type"],
            test_method=record["test_method"],
            test_statistic=record["test_statistic"],
            raw_p_value=record["raw_p_value"],
            adjusted_p_value=record["adjusted_p_value"],
            psi=record["psi"],
            drift_detected=value_drift or missing_drift,
            evaluable=record["evaluable"],
            not_evaluable_reason=record["not_evaluable_reason"],
            value_psi=value_psi,
            missingness_test_method=record["missingness_test_method"],
            missingness_test_statistic=record["missingness_test_statistic"],
            missingness_raw_p_value=record["missingness_raw_p_value"],
            missingness_adjusted_p_value=record["missingness_adjusted_p_value"],
            missingness_psi=missing_psi,
            value_drift_detected=value_drift,
            missingness_drift_detected=missing_drift,
        ))

    drifted = sum(item.drift_detected for item in results)
    not_evaluable = sum(not item.evaluable for item in results)
    evaluable = len(results) - not_evaluable
    if evaluable == 0:
        summary = "No evaluable features; feature drift could not be assessed."
    elif drifted:
        summary = (f"Feature drift detected in {drifted} of {evaluable} evaluable features; "
                   f"{not_evaluable} not evaluable.")
    else:
        summary = (f"No feature drift detected across {evaluable} evaluable features; "
                   f"{not_evaluable} not evaluable.")
    return DriftReport(
        feature_results=tuple(results),
        overall_drift_detected=drifted > 0,
        drifted_feature_count=drifted,
        total_features=len(results),
        evaluable_feature_count=evaluable,
        not_evaluable_feature_count=not_evaluable,
        statistical_test_count=len(p_value_refs),
        reference_rows=len(reference_data),
        production_rows=len(production_data),
        summary=summary,
    )
