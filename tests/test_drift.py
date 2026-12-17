"""Tests for statistical feature drift detection and edge cases."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.config import DriftConfig, FeatureConfig, PipelineConfig
from src.data_generation import generate_datasets
from src.drift import (
    DriftReport,
    _benjamini_hochberg,
    _two_sample_ks_test,
    detect_data_drift,
)


@pytest.fixture(scope="module")
def data_splits():
    return generate_datasets()


def _feature_result(report: DriftReport, feature_name: str):
    return next(item for item in report.feature_results
                if item.feature_name == feature_name)


def _small_frames(amount_reference, amount_production):
    """Create valid inputs for threshold-policy tests."""
    reference = pd.DataFrame({
        "amount": amount_reference,
        "transaction_hour": [1] * len(amount_reference),
        "account_age_days": [30] * len(amount_reference),
        "transactions_24h": [2] * len(amount_reference),
        "channel": ["online"] * len(amount_reference),
        "merchant_category": ["grocery"] * len(amount_reference),
        "region": ["north"] * len(amount_reference),
    })
    production = pd.DataFrame({
        "amount": amount_production,
        "transaction_hour": [1] * len(amount_production),
        "account_age_days": [30] * len(amount_production),
        "transactions_24h": [2] * len(amount_production),
        "channel": ["online"] * len(amount_production),
        "merchant_category": ["grocery"] * len(amount_production),
        "region": ["north"] * len(amount_production),
    })
    return reference, production


def test_numerical_drift_uses_ks_and_detects_shift(data_splits) -> None:
    reference = data_splits.reference_train.copy()
    production = data_splits.recent_production_evaluation.copy()
    production.loc[:, "amount"] *= 8.0
    result = _feature_result(detect_data_drift(reference, production), "amount")
    assert result.feature_type == "numerical"
    assert result.test_statistic > 0.5
    assert result.raw_p_value < 0.05
    assert result.adjusted_p_value <= 0.05
    assert result.psi >= 0.20
    assert result.drift_detected


def test_categorical_drift_supports_unseen_categories(data_splits) -> None:
    reference = data_splits.reference_train.copy()
    production = data_splits.recent_production_evaluation.copy()
    production.loc[:, "channel"] = "new_channel"
    result = _feature_result(detect_data_drift(reference, production), "channel")
    assert result.feature_type == "categorical"
    assert result.test_statistic > 0
    assert result.raw_p_value < 0.05
    assert result.psi > 0.20
    assert result.drift_detected


def test_benjamini_hochberg_adjustment_is_monotone_and_ordered() -> None:
    raw = [0.01, 0.04, 0.03, 1.0]
    adjusted = _benjamini_hochberg(raw)
    assert adjusted == pytest.approx([0.04, 0.0533333333, 0.0533333333, 1.0])
    assert all(value >= original for value, original in zip(adjusted, raw))


def test_psi_is_zero_for_identical_distributions(data_splits) -> None:
    reference = data_splits.reference_train.copy()
    report = detect_data_drift(reference, reference.copy())
    assert all(result.psi == pytest.approx(0.0) for result in report.feature_results)


def test_no_drift_for_identical_datasets(data_splits) -> None:
    reference = data_splits.reference_train.copy()
    report = detect_data_drift(reference, reference.copy())
    assert not report.overall_drift_detected
    assert report.drifted_feature_count == 0
    assert report.total_features == 7
    assert all(not result.drift_detected for result in report.feature_results)


def test_missing_values_are_handled(data_splits) -> None:
    reference = data_splits.reference_train.copy()
    production = reference.copy()
    reference.loc[reference.index[:10], "amount"] = np.nan
    production.loc[production.index[:30], "amount"] = np.nan
    reference.loc[reference.index[:10], "channel"] = np.nan
    production.loc[production.index[:30], "channel"] = np.nan
    report = detect_data_drift(reference, production)
    assert all(np.isfinite(result.psi) for result in report.feature_results
               if result.psi is not None)
    assert _feature_result(report, "amount").psi > 0
    assert _feature_result(report, "channel").psi > 0


def test_target_and_model_outputs_do_not_affect_drift(data_splits) -> None:
    reference = data_splits.reference_train.copy()
    production = data_splits.recent_production_evaluation.copy()
    first = detect_data_drift(reference, production)
    reference["is_fraud"] = 1 - reference["is_fraud"]
    production["is_fraud"] = 1 - production["is_fraud"]
    reference["model_prediction"] = 1
    production["model_prediction"] = 0
    second = detect_data_drift(reference, production)
    assert first.feature_results == second.feature_results
    assert "performance" in second.interpretation.lower()
    assert "not assessed" in second.interpretation.lower()
    assert not hasattr(second, "model_performance_degraded")


def test_insufficient_data_and_missing_columns_are_rejected(data_splits) -> None:
    reference = data_splits.reference_train
    production = data_splits.recent_production_evaluation
    config = PipelineConfig(drift=DriftConfig(min_samples_per_split=100))
    with pytest.raises(ValueError, match="at least 100"):
        detect_data_drift(reference.iloc[:50], production, config)
    with pytest.raises(ValueError, match="missing required feature columns"):
        detect_data_drift(reference.drop(columns=["amount"]), production)


def test_nonnumeric_values_in_numerical_feature_are_rejected(data_splits) -> None:
    production = data_splits.recent_production_evaluation.copy()
    production["amount"] = production["amount"].astype(object)
    production.loc[production.index[0], "amount"] = "not-a-number"
    with pytest.raises(ValueError, match="nonnumeric values"):
        detect_data_drift(data_splits.reference_train, production)


def test_numeric_missingness_only_drift_is_detected_with_same_finite_values(data_splits) -> None:
    reference = data_splits.reference_train.copy()
    added = reference.iloc[:2_000].copy()
    added["amount"] = np.nan
    production = pd.concat([reference, added], ignore_index=True)
    result = _feature_result(detect_data_drift(reference, production), "amount")
    assert result.test_statistic == pytest.approx(0.0)
    assert result.raw_p_value == pytest.approx(1.0)
    assert result.value_psi == pytest.approx(0.0)
    assert result.missingness_raw_p_value < 0.05
    assert result.missingness_psi >= 0.20
    assert result.missingness_drift_detected
    assert result.drift_detected


def test_equal_missingness_rates_do_not_flag_missingness_drift(data_splits) -> None:
    reference = data_splits.reference_train.copy()
    production = reference.copy()
    reference.loc[reference.index[:100], "amount"] = np.nan
    production.loc[production.index[:100], "amount"] = np.nan
    result = _feature_result(detect_data_drift(reference, production), "amount")
    assert result.missingness_test_statistic == pytest.approx(0.0)
    assert result.missingness_raw_p_value == pytest.approx(1.0)
    assert result.missingness_psi == pytest.approx(0.0)
    assert not result.missingness_drift_detected


def test_constant_numerical_feature_is_stable(data_splits) -> None:
    reference = data_splits.reference_train.copy()
    production = data_splits.recent_production_evaluation.copy()
    reference["amount"] = 7.0
    production["amount"] = 7.0
    result = _feature_result(detect_data_drift(reference, production), "amount")
    assert result.value_psi == pytest.approx(0.0)
    assert not result.value_drift_detected


def test_all_missing_numeric_and_categorical_features_are_not_evaluable(data_splits) -> None:
    reference = data_splits.reference_train.copy()
    production = data_splits.recent_production_evaluation.copy()
    for frame in (reference, production):
        frame["amount"] = np.nan
        frame["channel"] = np.nan
    report = detect_data_drift(reference, production)
    for feature_name in ("amount", "channel"):
        result = _feature_result(report, feature_name)
        assert not result.evaluable
        assert result.not_evaluable_reason
        assert result.raw_p_value is None
        assert result.psi is None
        assert not result.drift_detected
    assert report.not_evaluable_feature_count == 2


def test_positive_and_negative_infinity_count_as_missing(data_splits) -> None:
    reference = data_splits.reference_train.copy()
    production = data_splits.recent_production_evaluation.copy()
    production.loc[production.index[:250], "amount"] = np.inf
    production.loc[production.index[250:500], "amount"] = -np.inf
    result = _feature_result(detect_data_drift(reference, production), "amount")
    assert result.missingness_raw_p_value < 0.05
    assert result.missingness_psi > 0.20
    assert np.isfinite(result.psi)
    assert result.missingness_drift_detected


def test_sparse_singleton_categories_use_permutation_test(data_splits) -> None:
    reference = data_splits.reference_train.copy()
    production = data_splits.recent_production_evaluation.copy()
    reference["channel"] = "common"
    production["channel"] = "common"
    reference.loc[reference.index[0], "channel"] = "singleton_reference"
    production.loc[production.index[0], "channel"] = "singleton_production"
    result = _feature_result(detect_data_drift(reference, production), "channel")
    assert result.test_method == "chi_square_permutation"
    assert np.isfinite(result.raw_p_value)
    assert 0 <= result.raw_p_value <= 1


def test_tied_numerical_features_use_reproducible_permutation_test() -> None:
    reference = np.tile([0.0, 1.0, 2.0, 3.0], 25)
    production = np.tile([0.0, 1.0, 2.0, 4.0], 25)
    first = _two_sample_ks_test(reference, production, "transaction_count")
    second = _two_sample_ks_test(reference, production, "transaction_count")
    assert first == second
    assert first[2] == "ks_permutation"
    assert 0 <= first[1] <= 1


def test_invalid_nan_and_infinite_thresholds_are_rejected(data_splits) -> None:
    reference, production = (data_splits.reference_train,
                             data_splits.recent_production_evaluation)
    for value in (np.nan, np.inf, -np.inf):
        config = PipelineConfig(drift=DriftConfig(psi_threshold=value))
        with pytest.raises(ValueError, match="psi_threshold must be finite"):
            detect_data_drift(reference, production, config)
        config = PipelineConfig(drift=DriftConfig(significance_level=value))
        with pytest.raises(ValueError, match="significance_level must be finite"):
            detect_data_drift(reference, production, config)
    for value in (0, 1, 1.5, np.nan, np.inf):
        config = PipelineConfig(drift=DriftConfig(min_samples_per_split=value))
        with pytest.raises(ValueError, match="min_samples_per_split"):
            detect_data_drift(reference, production, config)


def test_statistical_significance_alone_does_not_flag_drift() -> None:
    values = np.arange(5_000, dtype=float)
    reference, production = _small_frames(values, values + 500.0)
    config = PipelineConfig(drift=DriftConfig(
        significance_level=0.05, psi_threshold=10.0, min_samples_per_split=100))
    result = _feature_result(detect_data_drift(reference, production, config), "amount")
    assert result.adjusted_p_value < 0.05
    assert result.value_psi < 10.0
    assert not result.value_drift_detected


def test_psi_alone_does_not_flag_drift() -> None:
    reference, production = _small_frames([0.0, 0.0], [100.0, 100.0])
    config = PipelineConfig(drift=DriftConfig(
        significance_level=0.05, psi_threshold=0.20, min_samples_per_split=2))
    result = _feature_result(detect_data_drift(reference, production, config), "amount")
    assert result.value_psi >= 0.20
    assert result.adjusted_p_value >= 0.05
    assert not result.value_drift_detected


def test_custom_id_and_target_columns_are_excluded(data_splits) -> None:
    config = PipelineConfig(features=replace(
        FeatureConfig(), id_column="row_key", target_column="fraud_label"))
    reference = data_splits.reference_train.rename(
        columns={"record_id": "row_key", "is_fraud": "fraud_label"})
    production = data_splits.recent_production_evaluation.rename(
        columns={"record_id": "row_key", "is_fraud": "fraud_label"})
    first = detect_data_drift(reference, production, config)
    reference["fraud_label"] = 1 - reference["fraud_label"]
    production["fraud_label"] = 1 - production["fraud_label"]
    reference["record_id"] = np.arange(len(reference))
    production["model_prediction"] = 1
    second = detect_data_drift(reference, production, config)
    assert first.feature_results == second.feature_results


def test_bh_correction_scope_includes_missingness_tests(data_splits) -> None:
    reference = data_splits.reference_train.copy()
    production = data_splits.recent_production_evaluation.copy()
    production.loc[production.index[:300], "amount"] = np.nan
    report = detect_data_drift(reference, production)
    collected = []
    for result in report.feature_results:
        if result.raw_p_value is not None:
            collected.append((result.raw_p_value, result.adjusted_p_value))
        if result.missingness_raw_p_value is not None:
            collected.append((result.missingness_raw_p_value,
                              result.missingness_adjusted_p_value))
    expected = _benjamini_hochberg([entry[0] for entry in collected])
    assert report.statistical_test_count == len(collected) == 11
    assert [entry[1] for entry in collected] == pytest.approx(expected)


def test_permutation_test_p_value_has_documented_resolution(data_splits) -> None:
    result = _feature_result(detect_data_drift(
        data_splits.reference_train,
        data_splits.recent_production_evaluation,
    ), "transaction_hour")
    assert result.test_method == "ks_permutation"
    assert result.raw_p_value * 500 == pytest.approx(round(result.raw_p_value * 500))
