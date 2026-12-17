"""Tests for reproducible generation, schema, shifts, and split isolation."""

from dataclasses import replace

import pandas as pd
import pytest

from src.config import DatasetConfig, FeatureConfig, PipelineConfig
from src.data_generation import DatasetSplits, assert_split_isolation, generate_datasets


EXPECTED_COLUMNS = [
    "record_id", "amount", "transaction_hour", "account_age_days",
    "transactions_24h", "channel", "merchant_category", "region", "is_fraud",
]


def _small_config() -> PipelineConfig:
    return PipelineConfig(datasets=DatasetConfig(
        reference_train_size=80,
        fixed_validation_size=40,
        candidate_train_size=60,
        recent_production_evaluation_size=40,
    ))


def test_generation_is_reproducible() -> None:
    first = generate_datasets(_small_config())
    second = generate_datasets(_small_config())
    for name, frame in first.as_dict().items():
        pd.testing.assert_frame_equal(frame, second.as_dict()[name])


def test_splits_have_disjoint_unique_record_ids() -> None:
    splits = generate_datasets(_small_config())
    assert_split_isolation(splits)
    frames = list(splits.as_dict().values())
    id_sets = [set(frame["record_id"]) for frame in frames]
    for frame, ids in zip(frames, id_sets):
        assert len(ids) == len(frame)
    for index, ids in enumerate(id_sets):
        assert all(ids.isdisjoint(other) for other in id_sets[index + 1:])


def test_split_isolation_rejects_overlap() -> None:
    splits = generate_datasets(_small_config())
    duplicated = splits.candidate_train.copy()
    duplicated.loc[duplicated.index[0], "record_id"] = splits.reference_train.loc[0, "record_id"]
    with pytest.raises(ValueError, match="overlap"):
        DatasetSplits(
            reference_train=splits.reference_train,
            fixed_validation=splits.fixed_validation,
            candidate_train=duplicated,
            recent_production_evaluation=splits.recent_production_evaluation,
        )


def test_custom_id_column_is_used_for_generation_and_isolation() -> None:
    features = replace(FeatureConfig(), id_column="transaction_key")
    config = PipelineConfig(features=features, datasets=_small_config().datasets)
    splits = generate_datasets(config)
    assert splits.id_column == "transaction_key"
    assert all("transaction_key" in frame for frame in splits.as_dict().values())
    assert_split_isolation(splits)


def test_split_seeds_must_be_distinct() -> None:
    with pytest.raises(ValueError, match="must be distinct"):
        DatasetConfig(reference_seed=7, validation_seed=7)


def test_dataset_schema_is_consistent() -> None:
    splits = generate_datasets(_small_config())
    for frame in splits.as_dict().values():
        assert frame.columns.tolist() == EXPECTED_COLUMNS
        assert set(frame["is_fraud"].unique()).issubset({0, 1})


def test_production_features_show_configured_shift() -> None:
    splits = generate_datasets()
    reference = splits.reference_train
    production = splits.recent_production_evaluation

    assert production["amount"].median() > reference["amount"].median()
    assert production["transactions_24h"].mean() > reference["transactions_24h"].mean()
    assert (production["channel"] == "online").mean() > (
        reference["channel"] == "online").mean()
    shifted_merchants = {"travel", "electronics"}
    assert production["merchant_category"].isin(shifted_merchants).mean() > (
        reference["merchant_category"].isin(shifted_merchants).mean())


def test_target_is_binary_and_imbalanced() -> None:
    splits = generate_datasets()
    for frame in splits.as_dict().values():
        fraud_rate = frame["is_fraud"].mean()
        assert 0 < fraud_rate < 0.20
