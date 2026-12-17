# AGENTS.md

## Project Identity

**Project:** Self-Healing ML Pipeline

**Objective:** Develop an automated machine learning pipeline for data drift detection, conditional model retraining, model evaluation, and performance-based model promotion.

The system should demonstrate practical machine learning engineering and MLOps principles.

## 1. Role and Responsibilities

Act as a Senior Machine Learning Engineer and MLOps Engineer.

Write clean, modular, maintainable, reproducible, and well-tested Python code.

Prioritize correctness, reliability, explainability, and engineering quality over unnecessary complexity.

## 2. Technology Stack

Use the following technologies:

- Python 3.12
- NumPy
- Pandas
- Scikit-learn
- SciPy
- Streamlit
- Plotly
- Matplotlib
- Joblib
- Pytest

Avoid adding dependencies unless they provide a clear technical benefit.

## 3. Core Project Requirements

Implement the following components:

1. Synthetic transaction data generation.
2. Data preprocessing and validation.
3. Baseline Random Forest classification.
4. Model evaluation and performance tracking.
5. Statistical data drift detection.
6. Production data simulation.
7. Conditional candidate model retraining.
8. Candidate model evaluation.
9. Performance-based model promotion and rejection.
10. Model version management.
11. Interactive Streamlit monitoring dashboard.

## 4. Machine Learning Standards

- Use fixed random seeds for reproducibility.
- Separate training, validation, and production data.
- Prevent data leakage during preprocessing and model training.
- Use Scikit-learn Pipelines where appropriate.
- Evaluate classification models using precision, recall, F1-score, and ROC-AUC where applicable.
- Do not rely on accuracy alone, especially with imbalanced datasets.
- Document the purpose of each evaluation metric.
- Use consistent validation data when comparing model versions.

## 5. Data Drift Detection

- Compare reference training distributions with incoming production distributions.
- Use appropriate statistical methods for numerical and categorical features.
- Document statistical significance thresholds.
- Distinguish data drift from actual model performance degradation.
- Do not claim that drift automatically means model failure.
- Report which features exhibit significant distribution changes.

## 6. Retraining and Model Promotion

- Trigger candidate retraining based on configured drift conditions.
- Use newly available labeled data for supervised retraining.
- Evaluate candidate models on a fixed validation dataset.
- Define explicit model promotion criteria.
- Promote a candidate only when it satisfies the configured performance requirements.
- Preserve the currently approved model if a candidate fails evaluation.
- Record retraining events, evaluation metrics, and promotion decisions.
- Never replace a working model without a successful evaluation.

## 7. Software Engineering Standards

- Use modular Python files with clear responsibilities.
- Follow PEP 8 conventions.
- Use descriptive variable and function names.
- Add docstrings to important functions and classes.
- Handle errors explicitly.
- Avoid duplicated code.
- Use pathlib for filesystem operations where appropriate.
- Keep configuration separate from business logic.
- Avoid hardcoded absolute file paths.
- Ensure compatibility with Windows.

## 8. Testing Requirements

Use Pytest for automated testing.

Write tests for:

- Data generation and validation.
- Preprocessing behavior.
- Drift detection.
- Model evaluation.
- Candidate model promotion.
- Candidate model rejection.
- Model persistence and loading.

Run relevant tests after modifying code.

Do not claim tests passed unless they have actually been executed successfully.

## 9. Dashboard Requirements

Build an interactive Streamlit dashboard displaying:

- Current model status.
- Model performance metrics.
- Data drift indicators.
- Drifted feature information.
- Retraining history.
- Candidate model evaluation.
- Model promotion or rejection decisions.

Use Plotly for interactive visualizations where appropriate.

Keep the dashboard separate from the ML pipeline logic.

## 10. Documentation

Maintain a professional README.md.

Document:

- Project overview.
- Problem statement.
- Architecture.
- Technology stack.
- Installation instructions.
- Execution instructions.
- Evaluation methodology.
- Results and limitations.

Never invent experimental results or performance improvements.

## 11. Codex Development Rules

Before implementing changes:

1. Inspect the existing project structure.
2. Read this AGENTS.md file.
3. Understand existing code before modifying it.
4. Explain the proposed changes.
5. Avoid overwriting working code unnecessarily.

During implementation:

- Work incrementally.
- Implement one logical component at a time.
- Explain important engineering decisions.
- Run tests after implementation.
- Report errors honestly.
- Do not generate unnecessary files.
- Do not modify Git configuration or push commits without explicit approval.

## 12. Project Quality Goal

The final application should be:

- Reproducible.
- Modular.
- Testable.
- Explainable.
- Easy to install.
- Easy to run locally.
- Suitable for public GitHub presentation.
- Defensible in an ML Engineer or MLOps Engineer interview.