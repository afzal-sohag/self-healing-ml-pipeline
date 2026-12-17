"""Deterministic synthetic transaction data and leakage-safe split metadata.

The data is wholly synthetic and must not be interpreted as real financial
records. Candidate training rows, fixed validation rows, and recent production
evaluation rows are independently generated and have globally unique IDs.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import DEFAULT_CONFIG, PipelineConfig


@dataclass(frozen=True)
class DatasetSplits:
    """Named datasets and their intended role in the training lifecycle.

    ``reference_train`` establishes the reference distribution and initial
    baseline training population. ``fixed_validation`` is a stable benchmark.
    ``candidate_train`` supplies newly shifted, labeled data for retraining.
    ``recent_production_evaluation`` is a separate labeled holdout from the
    shifted distribution. Evaluation splits must remain held out from fitting.

    The dataclass is frozen, but its Pandas DataFrames are mutable. Callers
    must treat the frames as read-only after construction; mutating IDs later
    can invalidate the isolation check performed when this object is created.
    """

    reference_train: pd.DataFrame
    fixed_validation: pd.DataFrame
    candidate_train: pd.DataFrame
    recent_production_evaluation: pd.DataFrame
    id_column: str = DEFAULT_CONFIG.features.id_column

    def __post_init__(self) -> None:
        """Reject overlapping IDs at construction time using configured ID."""
        assert_split_isolation(self, self.id_column)

    def as_dict(self) -> dict[str, pd.DataFrame]:
        """Return a new mapping to the original, mutable split DataFrames."""
        return {
            "reference_train": self.reference_train,
            "fixed_validation": self.fixed_validation,
            "candidate_train": self.candidate_train,
            "recent_production_evaluation": self.recent_production_evaluation,
        }


def _generate_transactions(
    size: int,
    seed: int,
    id_start: int,
    shifted: bool,
    config: PipelineConfig,
) -> pd.DataFrame:
    """Generate one synthetic split with a controlled fraud mechanism."""
    rng = np.random.default_rng(seed)
    amount = rng.lognormal(mean=3.5, sigma=0.9, size=size)
    hour = rng.integers(0, 24, size=size)
    account_age = rng.integers(1, 3_650, size=size)
    txn_count = rng.poisson(lam=2.0, size=size)
    channel = rng.choice(["online", "in_store", "mobile"], size=size,
                         p=[0.43, 0.32, 0.25])
    merchant = rng.choice(["grocery", "travel", "electronics", "other"],
                          size=size, p=[0.38, 0.14, 0.20, 0.28])
    region = rng.choice(["north", "south", "east", "west"], size=size)

    if shifted:
        # Simulated covariate shift: higher amounts/activity, more online
        # traffic, and a changed merchant mix. This is not itself a failure.
        amount *= 1.35
        txn_count += rng.poisson(lam=1.5, size=size)
        channel = rng.choice(["online", "in_store", "mobile"], size=size,
                             p=[0.65, 0.15, 0.20])
        merchant = rng.choice(["grocery", "travel", "electronics", "other"],
                              size=size, p=[0.20, 0.25, 0.35, 0.20])

    logit = (
        -5.0
        + 0.0018 * np.minimum(amount, 1_000)
        + 0.045 * (hour < 5)
        + 0.00045 * (3_650 - account_age)
        + 0.16 * txn_count
        + 0.55 * (channel == "online")
        + 0.60 * np.isin(merchant, ["travel", "electronics"])
    )
    if shifted:
        # A modest changed relationship produces a realistic evaluation
        # challenge while remaining clearly a synthetic scenario.
        logit += 0.25 * (channel == "online")
    probability = 1.0 / (1.0 + np.exp(-logit))
    target = rng.binomial(1, probability, size=size)

    features = {
        "amount": amount.astype(float),
        "transaction_hour": hour.astype(np.int64),
        "account_age_days": account_age.astype(np.int64),
        "transactions_24h": txn_count.astype(np.int64),
        "channel": channel,
        "merchant_category": merchant,
        "region": region,
    }
    frame = pd.DataFrame({
        config.features.id_column: np.arange(
            id_start, id_start + size, dtype=np.int64),
        **features,
        config.features.target_column: target.astype(np.int8),
    })
    # Keep the schema tied to the centralized feature definition.
    expected = (config.features.id_column, *config.features.feature_columns,
                config.features.target_column)
    return frame.loc[:, list(expected)]


def assert_split_isolation(
    splits: DatasetSplits,
    id_column: str | None = None,
) -> None:
    """Raise ``ValueError`` if IDs are absent, duplicated, or overlap splits."""
    key = id_column or splits.id_column
    seen: set[int] = set()
    for split_name, frame in splits.as_dict().items():
        if key not in frame.columns:
            raise ValueError(f"{split_name} is missing ID column {key!r}")
        ids = frame[key]
        if ids.isna().any() or ids.duplicated().any():
            raise ValueError(f"{split_name} contains missing or duplicate IDs")
        overlap = seen.intersection(ids.tolist())
        if overlap:
            raise ValueError(f"Record IDs overlap in {split_name}: {sorted(overlap)[:5]}")
        seen.update(ids.tolist())


def generate_datasets(
    config: PipelineConfig = DEFAULT_CONFIG,
    *,
    id_start_offset: int = 0,
) -> DatasetSplits:
    """Create deterministic reference, validation, candidate, and production
    evaluation splits with mutually disjoint record IDs.

    Fixed validation is generated from the reference distribution. Candidate
    training and recent production evaluation both represent a simulated
    shifted distribution, but use distinct random seeds and ID ranges. All
    splits are labeled synthetic data; evaluation splits must remain held out.
    ``id_start_offset`` allows local run orchestration to allocate fresh IDs
    without changing the default deterministic output for existing callers.
    """
    if isinstance(id_start_offset, bool) or not isinstance(id_start_offset, int):
        raise ValueError("id_start_offset must be a nonnegative integer")
    if id_start_offset < 0:
        raise ValueError("id_start_offset must be a nonnegative integer")
    sizes = config.datasets
    if min(
        sizes.reference_train_size,
        sizes.fixed_validation_size,
        sizes.candidate_train_size,
        sizes.recent_production_evaluation_size,
    ) <= 0:
        raise ValueError("All dataset split sizes must be positive")
    starts = {
        "reference": id_start_offset,
        "validation": id_start_offset + sizes.reference_train_size,
        "candidate": id_start_offset + sizes.reference_train_size + sizes.fixed_validation_size,
        "production": id_start_offset + sizes.reference_train_size + sizes.fixed_validation_size
        + sizes.candidate_train_size,
    }
    return DatasetSplits(
        reference_train=_generate_transactions(
            sizes.reference_train_size, sizes.reference_seed,
            starts["reference"], False, config),
        fixed_validation=_generate_transactions(
            sizes.fixed_validation_size, sizes.validation_seed,
            starts["validation"], False, config),
        candidate_train=_generate_transactions(
            sizes.candidate_train_size, sizes.candidate_seed,
            starts["candidate"], True, config),
        recent_production_evaluation=_generate_transactions(
            sizes.recent_production_evaluation_size,
            sizes.production_evaluation_seed, starts["production"], True,
            config),
        id_column=config.features.id_column,
    )
