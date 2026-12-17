"""Training helpers for reference and candidate Random Forest models."""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from src.config import DEFAULT_CONFIG, PipelineConfig
from src.data_generation import DatasetSplits
from src.preprocessing import build_preprocessor, get_model_feature_columns


def build_model_pipeline(config: PipelineConfig = DEFAULT_CONFIG) -> Pipeline:
    """Create an unfitted preprocessing and Random Forest pipeline."""
    rf = config.random_forest
    classifier = RandomForestClassifier(
        n_estimators=rf.n_estimators,
        max_depth=rf.max_depth,
        min_samples_leaf=rf.min_samples_leaf,
        class_weight=rf.class_weight,
        random_state=rf.random_state,
        n_jobs=rf.n_jobs,
    )
    return Pipeline(steps=[
        ("preprocessor", build_preprocessor(config)),
        ("classifier", classifier),
    ])


def _fit_training_data(
    training_data: pd.DataFrame,
    config: PipelineConfig,
) -> Pipeline:
    """Fit a pipeline on exactly one explicitly selected training frame."""
    if training_data.empty:
        raise ValueError("Training data must contain at least one row")
    target_column = config.features.target_column
    feature_columns = get_model_feature_columns(config)
    required = [*feature_columns, target_column]
    missing = [column for column in required if column not in training_data.columns]
    if missing:
        raise ValueError(f"Training data is missing required columns: {missing}")
    if training_data[target_column].isna().any():
        raise ValueError("Training target must not contain missing values")

    target = training_data[target_column]
    if not target.isin([0, 1]).all():
        raise ValueError("Fraud target must contain only binary labels 0 and 1")
    if target.nunique() != 2:
        raise ValueError("Training data must contain both target classes 0 and 1")

    features = training_data.loc[:, feature_columns]
    model = build_model_pipeline(config)
    model.fit(features, target)
    return model


def train_reference_model(
    splits: DatasetSplits,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> Pipeline:
    """Train the reference model using only ``splits.reference_train``.

    The validation and recent production evaluation frames are not passed to
    the fitting implementation and cannot affect preprocessing or fitting.
    """
    return _fit_training_data(splits.reference_train, config)


def train_candidate_model(
    candidate_training_data: pd.DataFrame,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> Pipeline:
    """Train a candidate using only the supplied sanitized training frame.

    This narrow interface deliberately accepts no split bundle, so reference,
    fixed validation, and recent production evaluation frames are unavailable
    to fitting.
    """
    return _fit_training_data(candidate_training_data, config)
