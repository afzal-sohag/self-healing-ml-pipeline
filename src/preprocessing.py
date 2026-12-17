"""Leakage-safe preprocessing for synthetic transaction classification."""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.config import DEFAULT_CONFIG, PipelineConfig


_RESERVED_FEATURE_NAMES = {"record_id", "is_fraud"}


def get_model_feature_columns(config: PipelineConfig = DEFAULT_CONFIG) -> list[str]:
    """Validate feature configuration and return safe model input columns.

    Configured identifier and target columns, including the canonical project
    names ``record_id`` and ``is_fraud``, are reserved and may never be model
    inputs. Duplicate columns or columns assigned to both type groups are
    rejected with a clear error.
    """
    features = config.features
    feature_columns = list(features.feature_columns)
    reserved = _RESERVED_FEATURE_NAMES | {features.id_column, features.target_column}
    forbidden = sorted(set(feature_columns).intersection(reserved))
    if forbidden:
        raise ValueError(
            "Invalid feature configuration: identifier/target columns cannot "
            f"be model features: {forbidden}"
        )
    if len(feature_columns) != len(set(feature_columns)):
        raise ValueError("Invalid feature configuration: duplicate feature columns")
    if not feature_columns:
        raise ValueError("Invalid feature configuration: at least one model feature is required")
    if not features.id_column or not features.target_column:
        raise ValueError("Invalid feature configuration: ID and target columns must be named")
    if features.id_column == features.target_column:
        raise ValueError("Invalid feature configuration: ID and target columns must differ")
    return feature_columns


def build_preprocessor(config: PipelineConfig = DEFAULT_CONFIG) -> ColumnTransformer:
    """Build feature transforms for the configured numerical and categorical
    columns.

    Numeric missing values are replaced with training-set medians. Categorical
    missing values are replaced with the training-set most frequent value and
    one-hot encoded. Unknown categories at transform time are safely ignored.
    The preprocessors are returned unfitted and should be fitted only as part
    of a model pipeline on its training rows.
    """
    get_model_feature_columns(config)
    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
    ])
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("one_hot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, list(config.features.numerical_features)),
            ("categorical", categorical_pipeline,
             list(config.features.categorical_features)),
        ],
        remainder="drop",
    )
