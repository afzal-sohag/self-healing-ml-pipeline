"""Isolated, deterministic fixtures shared by Step 7 integration tests."""

from dataclasses import replace
from pathlib import Path

import pytest

from src.config import (
    DashboardConfig,
    DatasetConfig,
    DEFAULT_CONFIG,
    DriftConfig,
    PromotionConfig,
    RandomForestConfig,
    RetrainingConfig,
)
from src.data_generation import DatasetSplits
from src.drift import DriftReport, FeatureDriftResult
from src.pipeline_orchestrator import PipelineOrchestrator


def build_pipeline_config(
    root: Path,
    *,
    promotion_overrides: dict[str, float] | None = None,
    min_labeled_samples: int = 300,
    min_samples_per_class: int = 1,
):
    """Build a small local config while keeping all persistent state in ``root``."""
    promotion_values = {
        "min_fraud_recall": 0.0,
        "min_f1_score": 0.0,
        "max_roc_auc_regression": 1.0,
        "min_recent_production_fraud_recall": 0.0,
        "min_recent_production_f1_score": 0.0,
        "registry_path": root / "artifacts" / "registry.json",
        "artifact_directory": root / "artifacts" / "models",
        "decision_history_path": root / "reports" / "promotion.jsonl",
    }
    if promotion_overrides:
        promotion_values.update(promotion_overrides)

    return replace(
        DEFAULT_CONFIG,
        datasets=DatasetConfig(
            reference_train_size=1_200,
            fixed_validation_size=900,
            candidate_train_size=1_800,
            recent_production_evaluation_size=900,
        ),
        drift=DriftConfig(
            significance_level=0.05,
            psi_threshold=0.20,
            min_samples_per_split=100,
        ),
        random_forest=RandomForestConfig(
            n_estimators=10,
            max_depth=6,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=1,
        ),
        promotion=PromotionConfig(**promotion_values),
        retraining=RetrainingConfig(
            min_labeled_samples=min_labeled_samples,
            min_samples_per_class=min_samples_per_class,
            decision_history_path=root / "reports" / "retraining.jsonl",
        ),
        dashboard=DashboardConfig(
            run_directory=root / "artifacts" / "runs",
            operation_lock_path=root / "reports" / "pipeline.lock",
        ),
    )


@pytest.fixture
def config_factory():
    """Return a per-test isolated configuration factory."""
    return build_pipeline_config


@pytest.fixture
def orchestrator_factory(config_factory):
    """Construct a fresh orchestrator sharing only its test's disk state."""
    def create(root: Path, **kwargs) -> PipelineOrchestrator:
        return PipelineOrchestrator(config_factory(root, **kwargs))

    return create


@pytest.fixture
def drift_report_factory():
    """Return a small deterministic feature-drift report for trigger tests."""
    def create(*, drifted: bool = True, evaluable: bool = True) -> DriftReport:
        feature = FeatureDriftResult(
            feature_name="amount",
            feature_type="numerical",
            test_method="ks_permutation",
            test_statistic=0.8 if drifted else 0.0,
            raw_p_value=0.001 if drifted else 1.0,
            adjusted_p_value=0.01 if drifted else 1.0,
            psi=0.8 if drifted else 0.0,
            drift_detected=drifted,
            evaluable=evaluable,
            not_evaluable_reason=None if evaluable else "no finite observations",
        )
        return DriftReport(
            feature_results=(feature,),
            overall_drift_detected=drifted,
            drifted_feature_count=int(drifted),
            total_features=1,
            evaluable_feature_count=int(evaluable),
            not_evaluable_feature_count=int(not evaluable),
            statistical_test_count=1,
            reference_rows=1_200,
            production_rows=900,
            summary="Feature drift detected" if drifted else "No feature drift detected",
        )

    return create


@pytest.fixture
def assert_four_splits_isolated():
    """Assert unique IDs within each split and disjointness across all four."""
    def check(splits: DatasetSplits) -> None:
        frames = splits.as_dict()
        all_ids: set[int] = set()
        for name, frame in frames.items():
            ids = frame[splits.id_column]
            assert ids.notna().all(), f"{name} has a missing record ID"
            assert ids.is_unique, f"{name} has duplicate record IDs"
            current = set(ids.tolist())
            assert not all_ids.intersection(current), f"{name} overlaps an earlier split"
            all_ids.update(current)

    return check


@pytest.fixture
def prepare_batch(orchestrator_factory, drift_report_factory, monkeypatch):
    """Create a baseline and a fresh run whose drift trigger is deterministic."""
    def prepare(root: Path, *, promotion_overrides=None):
        import src.pipeline_orchestrator as orchestration

        orchestrator = orchestrator_factory(
            root, promotion_overrides=promotion_overrides)
        baseline = orchestrator.initialize_baseline()
        batch = orchestrator.create_production_batch()
        assert baseline.success and baseline.run_id
        assert batch.success and batch.run_id
        monkeypatch.setattr(
            orchestration, "detect_data_drift",
            lambda *args: drift_report_factory(drifted=True),
        )
        return orchestrator, baseline, batch

    return prepare


@pytest.fixture
def prepare_candidate(prepare_batch):
    """Create a persisted run with a Step 4 eligible, registered candidate."""
    def prepare(root: Path, *, promotion_overrides=None):
        orchestrator, baseline, batch = prepare_batch(
            root, promotion_overrides=promotion_overrides)
        training = orchestrator.run_retraining(batch.run_id)
        assert training.success and training.candidate_version
        return orchestrator, baseline, batch, training

    return prepare
