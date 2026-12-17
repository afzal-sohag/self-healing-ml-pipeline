# Self-Healing ML Pipeline

An automated machine learning pipeline for data drift detection, model retraining, model evaluation, and performance-based model promotion.

## Project Overview

Machine learning models can experience performance degradation when incoming production data differs from the training distribution.

This project implements a self-healing ML pipeline that monitors data distributions, detects drift, triggers candidate model retraining, and promotes a new model only when it satisfies predefined performance requirements.

## Key Features

- Reproducible synthetic transaction data generation
- Baseline machine learning model training
- Statistical data drift detection
- Conditional model retraining
- Candidate model evaluation
- Performance-based model promotion
- Model version management
- Interactive monitoring dashboard

## Technology Stack

- Python 3.12
- Scikit-learn
- Pandas
- NumPy
- SciPy
- Streamlit
- Plotly
- Joblib
- Pytest

## Project Architecture

Implementation is organized into modular components:

- Data generation and preprocessing
- Model training and evaluation
- Drift detection
- Automated retraining
- Model registry
- Monitoring dashboard

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/afzal-sohag/self-healing-ml-pipeline.git
cd self-healing-ml-pipeline
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the virtual environment

**Windows PowerShell:**

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
streamlit run app/dashboard.py
```

## Project Status

Currently under development.

## License

This project is licensed under the MIT License.