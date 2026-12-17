"""Central configuration for the self-healing fraud detection pipeline."""

from dataclasses import dataclass, field
import math
from pathlib import Path


@dataclass(frozen=True)
class FeatureConfig:
    """Names and types for synthetic transaction columns."""

    id_column: str = "record_id"
    target_column: str = "is_fraud"
    numerical_features: tuple[str, ...] = (
        "amount", "transaction_hour", "account_age_days", "transactions_24h",
    )
    categorical_features: tuple[str, ...] = (
        "channel", "merchant_category", "region",
    )

    @property
    def feature_columns(self) -> tuple[str, ...]:
        """Return model input columns in a stable order."""
        return self.numerical_features + self.categorical_features


@dataclass(frozen=True)
class DatasetConfig:
    """Split sizes and deterministic, split-specific seed values."""

    reference_train_size: int = 5_000
    fixed_validation_size: int = 1_500
    candidate_train_size: int = 3_000
    recent_production_evaluation_size: int = 1_500
    reference_seed: int = 101
    validation_seed: int = 202
    candidate_seed: int = 303
    production_evaluation_seed: int = 404

    def __post_init__(self) -> None:
        """Require separate random streams for each generated split."""
        seeds = (
            self.reference_seed,
            self.validation_seed,
            self.candidate_seed,
            self.production_evaluation_seed,
        )
        if len(set(seeds)) != len(seeds):
            raise ValueError("Split-specific random seeds must be distinct")


@dataclass(frozen=True)
class DriftConfig:
    """Configurable thresholds for statistical drift monitoring."""

    significance_level: float = 0.05
    psi_threshold: float = 0.20
    min_samples_per_split: int = 100


@dataclass(frozen=True)
class RandomForestConfig:
    """Reproducible baseline and candidate Random Forest settings."""

    n_estimators: int = 200
    max_depth: int | None = 12
    min_samples_leaf: int = 2
    class_weight: str = "balanced"
    random_state: int = 42
    n_jobs: int = -1


@dataclass(frozen=True)
class PromotionConfig:
    """Configurable promotion gates and local persistence locations.

    Defaults are project policy values for this synthetic portfolio project;
    they are not statistically guaranteed performance levels. The ROC-AUC
    regression limit is applied independently to each evaluation dataset.
    """

    min_fraud_recall: float = 0.70
    min_f1_score: float = 0.30
    max_roc_auc_regression: float = 0.02
    min_recent_production_fraud_recall: float = 0.60
    min_recent_production_f1_score: float = 0.25
    registry_path: Path | str = Path("artifacts/model_registry.json")
    artifact_directory: Path | str = Path("artifacts/models")
    decision_history_path: Path | str = Path("reports/promotion_events.jsonl")

    def __post_init__(self) -> None:
        """Validate metric thresholds and non-empty local storage paths."""
        bounded_thresholds = (
            ("min_fraud_recall", self.min_fraud_recall),
            ("min_f1_score", self.min_f1_score),
            ("min_recent_production_fraud_recall",
             self.min_recent_production_fraud_recall),
            ("min_recent_production_f1_score", self.min_recent_production_f1_score),
            ("max_roc_auc_regression", self.max_roc_auc_regression),
        )
        for name, value in bounded_thresholds:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a finite number between 0 and 1")
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be a finite number between 0 and 1")
        for name, value in (
            ("registry_path", self.registry_path),
            ("artifact_directory", self.artifact_directory),
            ("decision_history_path", self.decision_history_path),
        ):
            if not str(value).strip():
                raise ValueError(f"{name} must not be empty")


@dataclass(frozen=True)
class RetrainingConfig:
    """Eligibility thresholds and append-only decision history location.

    Defaults are practical experimental values for this synthetic portfolio
    project, not universal sample-size or statistical requirements.
    """

    min_labeled_samples: int = 500
    min_samples_per_class: int = 20
    decision_history_path: Path | str = Path("reports/retraining_events.jsonl")

    def __post_init__(self) -> None:
        """Reject nonpositive or noninteger sample thresholds and empty paths."""
        for name, value in (
            ("min_labeled_samples", self.min_labeled_samples),
            ("min_samples_per_class", self.min_samples_per_class),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not str(self.decision_history_path).strip():
            raise ValueError("decision_history_path must not be empty")


@dataclass(frozen=True)
class DashboardConfig:
    """Local dashboard run snapshots and single-writer operation lock paths."""

    run_directory: Path | str = Path("artifacts/runs")
    operation_lock_path: Path | str = Path("reports/pipeline_operation.lock")

    def __post_init__(self) -> None:
        """Reject empty paths used for local dashboard state."""
        for name, value in (
            ("run_directory", self.run_directory),
            ("operation_lock_path", self.operation_lock_path),
        ):
            if not str(value).strip():
                raise ValueError(f"{name} must not be empty")


@dataclass(frozen=True)
class PipelineConfig:
    """Aggregate configuration with sensible local defaults."""

    features: FeatureConfig = field(default_factory=FeatureConfig)
    datasets: DatasetConfig = field(default_factory=DatasetConfig)
    drift: DriftConfig = field(default_factory=DriftConfig)
    random_forest: RandomForestConfig = field(default_factory=RandomForestConfig)
    promotion: PromotionConfig = field(default_factory=PromotionConfig)
    retraining: RetrainingConfig = field(default_factory=RetrainingConfig)
    dashboard: DashboardConfig = field(default_factory=DashboardConfig)


DEFAULT_CONFIG = PipelineConfig()
