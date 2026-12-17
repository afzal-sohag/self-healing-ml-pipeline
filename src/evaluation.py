"""Classification evaluation for fixed and recent labeled holdout data."""

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import DEFAULT_CONFIG, PipelineConfig
from src.preprocessing import get_model_feature_columns


@dataclass(frozen=True)
class EvaluationResult:
    """Metrics for the fraud class (label 1) on one labeled dataset.

    Precision measures how many flagged transactions are fraudulent. Recall
    measures how many actual fraud cases are found. F1 is their harmonic mean.
    ROC-AUC measures ranking quality across score thresholds and is ``None``
    when the evaluation labels contain only one class. Confusion matrix rows
    are actual labels [0, 1] and columns are predicted labels [0, 1].
    """

    precision: float
    recall: float
    f1_score: float
    roc_auc: float | None
    confusion_matrix: tuple[tuple[int, int], tuple[int, int]]
    evaluated_rows: int

    def to_dict(self) -> dict[str, object]:
        """Return a plain dictionary suitable for reporting or serialization."""
        return asdict(self)


def evaluate_model(
    model: object,
    labeled_data: pd.DataFrame,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> EvaluationResult:
    """Evaluate a fitted estimator on a labeled holdout without fitting it.

    Only configured feature columns are passed to prediction; record IDs and
    labels are excluded. This function works for both fixed validation and
    recent production evaluation frames. ROC-AUC is omitted when it is
    undefined because the dataset contains a single target class or the
    estimator cannot provide positive-class scores.
    """
    if labeled_data.empty:
        raise ValueError("Evaluation data must contain at least one row")
    feature_columns = get_model_feature_columns(config)
    target_column = config.features.target_column
    required = [*feature_columns, target_column]
    missing = [column for column in required if column not in labeled_data.columns]
    if missing:
        raise ValueError(f"Evaluation data is missing required columns: {missing}")
    target = labeled_data[target_column]
    if target.isna().any() or not target.isin([0, 1]).all():
        raise ValueError("Evaluation target must contain non-missing binary labels 0 and 1")

    features = labeled_data.loc[:, feature_columns]
    predictions = np.asarray(model.predict(features))
    if predictions.shape[0] != len(target):
        raise ValueError("Model predictions do not match the evaluation row count")
    precision = precision_score(target, predictions, pos_label=1, zero_division=0)
    recall = recall_score(target, predictions, pos_label=1, zero_division=0)
    f1 = f1_score(target, predictions, pos_label=1, zero_division=0)

    matrix = confusion_matrix(target, predictions, labels=[0, 1])
    auc: float | None = None
    if target.nunique() == 2:
        classes = np.asarray(getattr(model, "classes_", []))
        positive_positions = np.flatnonzero(classes == 1)
        if hasattr(model, "predict_proba") and positive_positions.size:
            probabilities = np.asarray(model.predict_proba(features))
            if probabilities.ndim == 2 and probabilities.shape[1] > positive_positions[0]:
                auc = float(roc_auc_score(target, probabilities[:, positive_positions[0]]))
        elif hasattr(model, "decision_function") and classes.size == 2:
            scores = np.asarray(model.decision_function(features))
            if positive_positions.size and positive_positions[0] == 0:
                scores = -scores
            auc = float(roc_auc_score(target, scores))

    return EvaluationResult(
        precision=float(precision),
        recall=float(recall),
        f1_score=float(f1),
        roc_auc=auc,
        confusion_matrix=tuple(tuple(int(value) for value in row) for row in matrix),
        evaluated_rows=len(target),
    )
