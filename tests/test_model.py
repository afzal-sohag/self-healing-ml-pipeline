"""Tests for split-specific model training, preprocessing, and evaluation."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

import src.model as model_module
from src.config import FeatureConfig, PipelineConfig, RandomForestConfig
from src.data_generation import generate_datasets
from src.evaluation import EvaluationResult, evaluate_model
from src.model import train_candidate_model, train_reference_model


def _splits():
    return generate_datasets()


def _small_forest_config():
    return PipelineConfig(random_forest=RandomForestConfig(
        n_estimators=20,
        max_depth=8,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=17,
        n_jobs=1,
    ))


def test_model_training_fits_reference_rows_only() -> None:
    splits = _splits()
    model = train_reference_model(splits, _small_forest_config())
    assert isinstance(model, Pipeline)
    assert isinstance(model.named_steps["classifier"], RandomForestClassifier)
    assert model.named_steps["preprocessor"].n_features_in_ == 7
    assert model.named_steps["classifier"].n_features_in_ > 7
    assert model.named_steps["classifier"].random_state == 17


def test_candidate_model_training_uses_candidate_split_only(monkeypatch) -> None:
    splits = _splits()
    captured = []
    sentinel = object()

    def capture_training_data(training_data, config):
        captured.append(training_data)
        return sentinel

    monkeypatch.setattr(model_module, "_fit_training_data", capture_training_data)
    result = train_candidate_model(splits.candidate_train, _small_forest_config())
    assert result is sentinel
    assert captured == [splits.candidate_train]


def test_reference_model_training_uses_reference_split_only(monkeypatch) -> None:
    splits = _splits()
    captured = []
    sentinel = object()

    def capture_training_data(training_data, config):
        captured.append(training_data)
        return sentinel

    monkeypatch.setattr(model_module, "_fit_training_data", capture_training_data)
    result = train_reference_model(splits, _small_forest_config())
    assert result is sentinel
    assert captured == [splits.reference_train]


@pytest.mark.parametrize("reserved_feature", ["record_id", "is_fraud"])
def test_reserved_columns_rejected_in_custom_feature_config(reserved_feature: str) -> None:
    features = replace(
        FeatureConfig(),
        numerical_features=FeatureConfig().numerical_features + (reserved_feature,),
    )
    config = PipelineConfig(features=features)
    with pytest.raises(ValueError, match="cannot be model features"):
        train_reference_model(_splits(), config)


def test_record_id_and_target_are_excluded_from_model_features() -> None:
    model = train_reference_model(_splits(), _small_forest_config())
    assert model.feature_names_in_.tolist() == [
        "amount", "transaction_hour", "account_age_days", "transactions_24h",
        "channel", "merchant_category", "region",
    ]
    assert "record_id" not in model.feature_names_in_
    assert "is_fraud" not in model.feature_names_in_


def test_preprocessing_ignores_unseen_categorical_values() -> None:
    splits = _splits()
    model = train_reference_model(splits, _small_forest_config())
    unseen = splits.fixed_validation.iloc[:3].copy()
    unseen.loc[:, "channel"] = "previously_unseen_channel"
    features = unseen.loc[:, model.feature_names_in_]
    transformed = model.named_steps["preprocessor"].transform(features)
    assert transformed.shape[0] == len(unseen)
    assert model.predict(features).shape == (len(unseen),)


def test_missing_values_use_training_median_and_mode_and_predict() -> None:
    splits = _splits()
    training_data = splits.reference_train.copy()
    training_data.loc[training_data.index[:12], "amount"] = np.nan
    training_data.loc[training_data.index[:12], "channel"] = np.nan

    expected_median = training_data["amount"].median()
    expected_mode = training_data["channel"].mode().iloc[0]
    model = train_reference_model(splits.__class__(
        reference_train=training_data,
        fixed_validation=splits.fixed_validation,
        candidate_train=splits.candidate_train,
        recent_production_evaluation=splits.recent_production_evaluation,
        id_column=splits.id_column,
    ), _small_forest_config())

    preprocess = model.named_steps["preprocessor"]
    numeric_imputer = preprocess.named_transformers_["numeric"].named_steps["imputer"]
    categorical_imputer = preprocess.named_transformers_["categorical"].named_steps["imputer"]
    assert numeric_imputer.statistics_[0] == pytest.approx(expected_median)
    assert categorical_imputer.statistics_[0] == expected_mode

    prediction_rows = splits.fixed_validation.iloc[:8].copy()
    prediction_rows.loc[prediction_rows.index[:2], "amount"] = np.nan
    prediction_rows.loc[prediction_rows.index[:2], "channel"] = np.nan
    features = prediction_rows.loc[:, model.feature_names_in_]
    predictions = model.predict(features)
    assert predictions.shape == (len(prediction_rows),)


def test_evaluation_metrics_and_confusion_matrix() -> None:
    class FixedEstimator:
        classes_ = np.array([0, 1])

        def predict(self, features):
            return np.array([0, 1, 0, 1])

        def predict_proba(self, features):
            return np.array([[0.9, 0.1], [0.2, 0.8], [0.6, 0.4], [0.3, 0.7]])

    data = pd.DataFrame({
        "amount": [1.0, 2.0, 3.0, 4.0],
        "transaction_hour": [1, 2, 3, 4],
        "account_age_days": [10, 20, 30, 40],
        "transactions_24h": [0, 1, 0, 2],
        "channel": ["online", "mobile", "in_store", "online"],
        "merchant_category": ["grocery", "travel", "other", "electronics"],
        "region": ["north", "south", "east", "west"],
        "record_id": [100, 101, 102, 103],
        "is_fraud": [0, 1, 1, 0],
    })
    result = evaluate_model(FixedEstimator(), data)
    assert isinstance(result, EvaluationResult)
    assert result.precision == pytest.approx(0.5)
    assert result.recall == pytest.approx(0.5)
    assert result.f1_score == pytest.approx(0.5)
    assert result.roc_auc == pytest.approx(0.75)
    assert result.confusion_matrix == ((1, 1), (1, 1))
    assert result.evaluated_rows == 4


def test_roc_auc_is_none_when_evaluation_has_one_class() -> None:
    splits = _splits()
    model = train_reference_model(splits, _small_forest_config())
    one_class = splits.fixed_validation.copy()
    one_class.loc[:, "is_fraud"] = 0
    result = evaluate_model(model, one_class)
    assert result.roc_auc is None
    assert sum(map(sum, result.confusion_matrix)) == len(one_class)


def test_fixed_validation_and_recent_production_are_evaluable() -> None:
    splits = _splits()
    model = train_reference_model(splits, _small_forest_config())
    validation_result = evaluate_model(model, splits.fixed_validation)
    production_result = evaluate_model(model, splits.recent_production_evaluation)
    assert validation_result.evaluated_rows == len(splits.fixed_validation)
    assert production_result.evaluated_rows == len(splits.recent_production_evaluation)
    assert validation_result.roc_auc is not None
    assert production_result.roc_auc is not None
