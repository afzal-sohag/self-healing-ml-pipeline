# Architecture and Methodology

## Scope

This document describes the implemented local pipeline. It is an educational demonstration using deterministic synthetic transaction data; it is not a production deployment or evidence of real-world fraud performance.

## System architecture

```mermaid
flowchart LR
    UI[Streamlit dashboard<br/>app/dashboard.py] --> ORCH[Pipeline orchestrator<br/>src/pipeline_orchestrator.py]
    ORCH --> DATA[Data generation<br/>src/data_generation.py]
    ORCH --> DRIFT[Feature drift<br/>src/drift.py]
    ORCH --> RETRAIN[Eligibility and candidate training<br/>src/retraining.py + src/model.py]
    ORCH --> PROMO[Evaluation and promotion<br/>src/promotion.py + src/evaluation.py]
    MODEL[src/preprocessing.py + src/model.py] --> TRAIN[(Fitted sklearn Pipeline)]
    RETRAIN --> MODEL
    PROMO --> REG[Local model registry\nsrc/model_registry.py]
    ORCH --> STORE[Run snapshots and manifests\nsrc/run_store.py]
    REG --> FILES[(Local model artifacts\nand registry metadata)]
    STORE --> FILES
    RETRAIN --> LOGS[(Local JSONL histories)]
    PROMO --> LOGS
```

### Module responsibilities

| Module | Responsibility |
| --- | --- |
| `src/config.py` | Central feature names, dataset sizes and seeds, model settings, drift thresholds, retraining limits, promotion policy thresholds, and local storage paths. |
| `src/data_generation.py` | Build deterministic, labeled synthetic splits; validate schemas and record ID isolation. |
| `src/preprocessing.py` | Construct a training-fitted `ColumnTransformer` for numerical and categorical model inputs. |
| `src/model.py` | Build the preprocessing/classifier `Pipeline` and expose separate reference and candidate training functions. |
| `src/evaluation.py` | Calculate fraud-class precision, recall, F1, ROC-AUC when defined, and a confusion matrix without fitting. |
| `src/drift.py` | Compare configured feature distributions and return feature-level and overall drift results. It does not evaluate model performance. |
| `src/retraining.py` | Validate the drift report and candidate labels, decide eligibility, train only eligible candidate rows, and record the decision. |
| `src/promotion.py` | Evaluate approved and candidate models on the same two holdouts, calculate six promotion gates, and coordinate a registry transition. |
| `src/model_registry.py` | Persist versioned Joblib artifacts and registry metadata; maintain the approved-version pointer. |
| `src/run_store.py` | Persist and load four dataset snapshots with manifests; allocate run IDs and record ID offsets; provide the local operation lock and JSONL reader. |
| `src/pipeline_orchestrator.py` | Coordinate baseline initialization, batch creation, drift, retraining, promotion, comparisons, and recovery across Steps 1–5. |
| `app/dashboard.py` | Render monitoring views and dispatch operations only from explicit user actions. It contains no fitting or promotion policy. |

## End-to-end lifecycle

1. **Initialize baseline.** The orchestrator generates and persists the initial split bundle. `train_reference_model` fits using only `reference_train`; the fixed validation and recent production evaluation datasets are held out. The initial model becomes approved only if no approved model already exists. Baseline metrics are calculated on the holdouts without fitting on them.
2. **Create a production batch.** The run store allocates a new run ID and record ID offset. Each batch reuses copies of the persisted baseline reference and fixed validation frames; candidate training and recent production evaluation frames are newly generated with run-specific seeds and fresh ID ranges.
3. **Detect drift.** `detect_data_drift` compares the run's reference training frame with its recent production evaluation frame. The result is a feature-distribution report, not a performance assessment.
4. **Assess eligibility.** Step 4 requires an evaluable drift report with detected drift, valid isolated splits, and enough newly labeled candidate rows. Missing labels are excluded; invalid labels, malformed features, bad IDs, insufficient sample counts, and insufficient examples of either class prevent training.
5. **Train and persist candidate.** Only the sanitized labeled `candidate_train` frame is passed into the candidate trainer. The candidate artifact and run/version metadata are saved before the dashboard can evaluate it.
6. **Evaluate and decide.** Approved and candidate versions are evaluated on identical persisted records from `fixed_validation` and `recent_production_evaluation`. Each dataset is evaluated independently for its required recall, F1, and ROC-AUC regression gates.
7. **Transition registry and reconcile.** If evaluation is valid and every gate passes, the registry atomically marks the candidate approved and advances the pointer. Otherwise it records rejection or failure and retains the existing pointer. If a registry transition succeeds but manifest persistence fails, reconciliation treats registry state as authoritative and repairs the run metadata without repeating the transition.

The dashboard can execute the complete lifecycle with an explicit button or expose the stages individually. Rendering and historical comparisons are passive; a historical comparison evaluates persisted model versions on stored holdouts and does not fit models or alter registry state.

## Dataset boundaries and isolation

Each stored run contains four labeled, synthetic DataFrames. Configured default sizes are 5,000 reference training rows, 1,500 fixed validation rows, 3,000 candidate training rows, and 1,500 recent production evaluation rows; tests use smaller sizes.

The default numerical feature columns are `amount`, `transaction_hour`, `account_age_days`, and `transactions_24h`. The categorical columns are `channel`, `merchant_category`, and `region`; `record_id` and `is_fraud` are the identifier and target columns.

| Dataset | Distribution and intended use | Fitting allowed? |
| --- | --- | --- |
| `reference_train` | Reference distribution; trains the initial approved model and serves as the baseline for drift comparisons. | Yes, for the reference model only. |
| `fixed_validation` | Reference-distribution holdout reused consistently across runs. | No. |
| `candidate_train` | Newly generated shifted-distribution data; labeled rows are eligible for candidate training after Step 4 checks. | Yes, for the candidate only. |
| `recent_production_evaluation` | Newly generated shifted-distribution labeled holdout used for feature drift and recent-distribution performance evaluation. | No. |

The synthetic shift increases transaction amounts and activity, changes channel and merchant category proportions, and modifies part of the label-generating relationship. Fraud labels are generated from a synthetic probability model; no real transactions or personal information are used.

`assert_split_isolation` checks each split's configured ID column for missing or duplicate IDs and checks pairwise overlap across all four splits before training or persistence. Within a run, the four datasets have disjoint IDs. New candidate and production records use offsets beyond IDs previously allocated by the run store. The reference and fixed validation snapshots are intentionally reused across batches, so those baseline records recur in each run snapshot by design.

## Leakage prevention and model design

`record_id` and `is_fraud` are excluded from the configured model feature set. Numerical and categorical columns are validated as disjoint configured feature groups. The scikit-learn pipeline contains a `ColumnTransformer` and a configured `RandomForestClassifier`. Defaults are 200 trees, maximum depth 12, minimum leaf size 2, balanced class weights, fixed random state 42, and all available CPU workers; these values are centralized in configuration:

- Numerical missing values are imputed with the median learned from the supplied training data.
- Categorical missing values are imputed with the most frequent training value and one-hot encoded.
- Unknown categories at inference time are ignored safely by the encoder.
- Preprocessing and classifier fitting happen together through `Pipeline.fit` on the designated training split only.

The reference trainer accepts the split bundle but selects only `reference_train`. The candidate trainer accepts only its sanitized candidate DataFrame and configuration; it cannot receive validation, recent production evaluation, or reference data through its training interface. Evaluation selects configured feature columns and never calls `fit`.

Random seeds are configured separately for the four base splits and for the Random Forest. Production batches derive distinct deterministic seeds from the run sequence. Drift permutation tests derive stable per-feature seeds.

## Drift detection methodology

Drift compares configured features only. IDs, target labels, and model predictions are not used. The default project policy uses significance level `0.05`, PSI threshold `0.20`, and minimum sample size `100` per dataset; all are configurable in `src/config.py`.

- **Numerical values:** a two-sided two-sample Kolmogorov–Smirnov statistic. When pooled values contain ties, the p-value uses a fixed-seed label permutation test (499 permutations). Untied samples use SciPy's asymptotic KS p-value.
- **Numerical missingness:** NaN and positive or negative infinity are treated as missing/non-finite and compared against finite counts using Fisher's exact test. Missingness has its own PSI and decision condition, separate from the finite-value KS test.
- **Categorical values:** Pearson's chi-square statistic over the union of reference and production categories. Missing values are represented as a category; unseen production categories and rare levels are retained. If any expected cell count is below five, a fixed-seed permutation p-value replaces the asymptotic p-value.
- **Multiple testing:** Benjamini–Hochberg correction is applied together to all evaluable numerical KS, numerical missingness, and categorical p-values in one family. Non-evaluable tests are excluded.
- **Population Stability Index:** numerical PSI uses bins derived from reference quantiles, plus a missingness bin. Categorical PSI uses the unioned category levels. A small pseudocount smooths proportions so zero-count bins remain finite.

A feature is flagged by a distribution test only when its adjusted p-value is below the configured significance threshold **and** its PSI meets the threshold. Numerical missingness is assessed separately under the same two-part rule, so missingness-only drift can be reported even when finite numerical values are unchanged. All-missing features are marked not evaluable. These statistical tests indicate input distribution change; they do not establish model degradation.

Permutation tests use finite Monte Carlo samples and therefore have limited p-value resolution. The tests assume independent, exchangeable rows. Statistical significance and PSI cutoffs are monitoring policy choices, not universal definitions of material drift.

## Conditional retraining eligibility

Drift initiates an eligibility assessment; it does not directly authorize training or promotion. Training requires a valid, evaluable drift report with detected feature drift and training-eligible labeled data. The default configuration requires at least **500 labeled rows** and at least **20 examples of each class**. These values are configurable project defaults, not universal sample-size guarantees.

The eligibility path verifies the configured ID column and all four splits' uniqueness/isolation, checks required columns and binary ground-truth labels, excludes unlabeled rows, and rejects nonnumeric or infinite numerical inputs. Candidate training never consumes evaluation rows. The approved model remains unchanged during candidate training. Eligibility and training outcomes are returned as structured results and appended to a local best-effort JSONL history; that history is not transactional.

## Candidate evaluation and six promotion gates

Both models are evaluated on the exact same fixed validation records and on the exact same recent production evaluation records. The stored evaluation frames are copied before each evaluation. Evaluation reports fraud-class precision, recall, F1, ROC-AUC when calculable, and the confusion matrix. Precision is reported but is not one of the configured promotion thresholds.

All six gates must pass:

| Gate | Default policy threshold |
| --- | ---: |
| Candidate fraud recall on fixed validation | At least `0.70` |
| Candidate F1 on fixed validation | At least `0.30` |
| Candidate fraud recall on recent production evaluation | At least `0.60` |
| Candidate F1 on recent production evaluation | At least `0.25` |
| Maximum approved-to-candidate ROC-AUC regression on fixed validation | At most `0.02` |
| Maximum approved-to-candidate ROC-AUC regression on recent production evaluation | At most `0.02` |

Each ROC-AUC gate compares candidate with approved on the same dataset. An unavailable or invalid required metric causes safe rejection. These are configurable project-policy defaults for a synthetic demonstration; they are not statistically guaranteed performance levels and are not validated on real production data. Drift alone cannot satisfy or bypass any gate.

## Registry, artifacts, manifests, and recovery

`LocalModelRegistry` stores versioned Joblib artifacts and JSON metadata under the configured local artifact directory. The registry's approved-version pointer is authoritative. A successful transition updates metadata using temporary files and atomic replacement where supported by the local filesystem. Previous approved artifacts and versions remain available; a rejected candidate does not replace the approved pointer.

`RunStore` persists CSV snapshots for the four datasets and a JSON run manifest. New run snapshots are assembled in a temporary directory and published by a same-volume rename; manifest updates use temporary files and replacement. The manifest tracks run identity, data-generation seeds and sizes, workflow status, candidate version, drift results, and promotion evidence.

If a candidate artifact is registered but its manifest update fails, reconciliation verifies registry metadata and loads/checks the artifact before marking the run candidate-ready. A missing or corrupted candidate is reported as invalid and cannot be promoted. After registry promotion, a stale manifest is reconciled from verified registry state; an already completed transition is not repeated. JSONL retraining and promotion histories are local, best-effort audit logs, not transactional state stores.

Pipeline-changing operations use a local single-writer process/OS lock to prevent overlapping operations against this local state. This design is for one local machine and does not provide distributed locking or multi-host consistency.

## Dashboard

`app/dashboard.py` provides overview, drift, performance, retraining history, and promotion history views. It delegates pipeline actions to `PipelineOrchestrator`. Training, batch generation, reconciliation, and promotion are dispatched only by explicit user actions. Session state stores lightweight operation results, not fitted estimators. Historical version comparisons are read-only and use persisted evaluation records.

## Testing strategy

The test suite is organized into:

- **Unit and component tests** in `tests/`: data generation and isolation, preprocessing/model fitting and evaluation, drift statistics, retraining eligibility, promotion gates, registry persistence, run-store recovery and locking, orchestration, and dashboard behavior.
- **Integration tests** in `tests/integration/`: complete lifecycle success and rejection, four-way split isolation, successive ID allocation, persisted candidate recovery after restart, evaluation record/model pairing, independently failing promotion gates, manifest/registry reconciliation, dashboard dispatch, and corrupted/missing artifact handling.

The latest reported full-suite result is 141 passing tests. No test execution is claimed for a documentation-only change.

## Known limitations and assumptions

- Data and labels are synthetic; fraud mechanisms and drift patterns do not represent real financial activity.
- The recent production evaluation data is synthetically labeled and immediately available. A real system would need a label-arrival and delayed-outcome process.
- Statistical tests rely on row independence/exchangeability assumptions. Monte Carlo permutation p-values have finite resolution; PSI and significance thresholds are policy choices.
- Local files, atomic replacement, and a single-writer lock are not a cloud registry, transactional database, or distributed orchestration platform.
- JSONL audit persistence is best-effort. A successful pipeline action and audit append are not one atomic transaction.
- No deployment, external monitoring service, real transaction ingestion, or real-world model validation is implemented.
