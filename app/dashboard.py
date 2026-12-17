"""Streamlit interface for the local self-healing ML pipeline.

All data generation, fitting, drift analysis, evaluation, registry transitions,
and persistence are delegated to ``PipelineOrchestrator`` and existing modules.
"""

from __future__ import annotations

from dataclasses import asdict

import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import DEFAULT_CONFIG
from src.pipeline_orchestrator import PipelineOrchestrator
from src.run_store import read_jsonl_history


@st.cache_resource
def _orchestrator() -> PipelineOrchestrator:
    """Reuse orchestration services, never fitted model objects, per process."""
    return PipelineOrchestrator(DEFAULT_CONFIG)


def _metric_cards(metrics: dict, prefix: str) -> None:
    columns = st.columns(4)
    for column, name in zip(columns, ("precision", "recall", "f1_score", "roc_auc")):
        value = metrics.get(name)
        column.metric(f"{prefix} {name.replace('_', ' ').title()}".strip(),
                      "Unavailable" if value is None else f"{value:.3f}")


def _show_result(result) -> None:
    if (result["status"] == "rejected"
            or result["status"].startswith("registry_promotion_complete")
            or result["status"].startswith("registry_rejection_complete")):
        st.warning(f"{result['status']}: {result['message']}")
    elif result["success"]:
        st.success(f"{result['status']}: {result['message']}")
    else:
        st.error(f"{result['status']}: {result['message']}")
    if result.get("details"):
        with st.expander("Operation details"):
            st.json(result["details"])


def main() -> None:
    """Render monitoring sections and explicit, gated pipeline controls."""
    st.set_page_config(page_title="Self-Healing ML Monitor", layout="wide")
    st.title("Self-Healing ML Pipeline")
    st.caption("Synthetic fraud monitoring | local artifacts | performance-gated promotion")
    orchestrator = _orchestrator()
    if st.session_state.get("last_operation"):
        _show_result(st.session_state["last_operation"])
    registry = orchestrator.registry
    registry_error = None
    try:
        approved_version = registry.current_approved_version()
    except Exception as error:
        approved_version = None
        registry_error = f"Model registry could not be read: {error}"
    if registry_error:
        st.error(registry_error)
    manifests, manifest_warnings = orchestrator.run_store.list_runs_with_warnings()
    run_ids = [entry["run_id"] for entry in manifests]
    for warning in manifest_warnings:
        st.warning(warning)

    with st.sidebar:
        st.subheader("Pipeline controls")
        if st.button("Refresh dashboard", use_container_width=True):
            st.rerun()
        if st.button("Initialize reference baseline", use_container_width=True):
            st.session_state["last_operation"] = asdict(orchestrator.initialize_baseline())
            st.rerun()
        if st.button("Run complete pipeline", type="primary", use_container_width=True):
            progress_bar = st.progress(0, text="Starting pipeline...")
            stages = {"Baseline": .1, "batch": .25, "drift": .45,
                      "eligibility": .60, "Persisting": .72, "both holdouts": .85}
            def progress(message: str) -> None:
                fraction = next((value for key, value in stages.items()
                                 if key.lower() in message.lower()), .95)
                progress_bar.progress(fraction, text=message)
            result = orchestrator.run_full_pipeline(progress=progress)
            progress_bar.progress(1.0, text=result.status)
            st.session_state["last_operation"] = asdict(result)
            st.rerun()
        if st.button("Generate production batch", use_container_width=True):
            st.session_state["last_operation"] = asdict(orchestrator.create_production_batch())
            st.rerun()
        selected_run = st.selectbox("Persisted run", run_ids,
                                    index=len(run_ids) - 1 if run_ids else None,
                                    placeholder="No persisted runs")
        if selected_run:
            try:
                linked_records = tuple(
                    record for record in registry.list_records()
                    if record.run_id == selected_run
                )
            except Exception as error:
                linked_records = ()
                st.warning(f"Run-linked model state is unavailable: {error}")
            if len(linked_records) > 1:
                st.error("Multiple model versions are linked to this run; recovery is required before further actions.")
            elif linked_records and linked_records[0].status in {
                "approved", "superseded", "rejected",
            }:
                status = linked_records[0].status
                if status in {"approved", "superseded"}:
                    st.warning("Registry confirms this candidate was promoted. Run-manifest reconciliation may be pending.")
                else:
                    st.warning("Registry confirms this candidate was rejected. Run-manifest reconciliation may be pending.")
            if st.button("Reconcile saved run state", use_container_width=True):
                st.session_state["last_operation"] = asdict(
                    orchestrator.reconcile_run(selected_run))
                st.rerun()
            if not linked_records and st.button("Detect drift", use_container_width=True):
                st.session_state["last_operation"] = asdict(
                    orchestrator.run_drift_detection(selected_run))
                st.rerun()
            if not linked_records and st.button(
                "Check eligibility and train candidate", use_container_width=True,
            ):
                st.session_state["last_operation"] = asdict(
                    orchestrator.run_retraining(selected_run))
                st.rerun()
            if (len(linked_records) == 1
                    and linked_records[0].status == "candidate"
                    and st.button("Evaluate and attempt promotion", use_container_width=True)):
                st.session_state["last_operation"] = asdict(
                    orchestrator.promote_candidate(selected_run))
                st.rerun()

    st.caption(f"Registry approved version: **{approved_version or 'Not initialized'}**")
    overview, drift_tab, performance_tab, retraining_tab, promotion_tab = st.tabs([
        "Overview", "Data drift", "Model performance", "Retraining history",
        "Promotion history",
    ])

    manifest = None
    if selected_run:
        try:
            stored = orchestrator.run_store.load_run(selected_run)
            manifest = stored.manifest
        except Exception as error:
            st.error(f"Could not load persisted run {selected_run}: {error}")

    with overview:
        left, middle, right = st.columns(3)
        left.metric("Approved model", approved_version or "Not initialized")
        right.metric("Persisted runs", len(manifests))
        middle.metric("Selected run status", manifest.get("status", "Unavailable") if manifest else "Unavailable")
        if manifest:
            st.write("**Latest drift:**", manifest.get("drift_report", {}).get("summary", "Not run"))
            st.write("**Latest retraining:**", manifest.get("retraining_event", {}).get("status", "Not run"))
            model_version = manifest.get("candidate_version")
            run_model = registry.get_record(str(model_version)) if model_version else None
            if (run_model is not None and run_model.status in {"approved", "superseded"}
                    and manifest.get("promotion_final_decision") != "promoted"):
                promotion_status = "Registry promotion completed; manifest reconciliation pending"
                st.warning(promotion_status)
            elif (run_model is not None and run_model.status == "rejected"
                  and manifest.get("promotion_final_decision") != "rejected"):
                promotion_status = "Registry rejection completed; manifest reconciliation pending"
                st.warning(promotion_status)
            else:
                promotion_status = manifest.get("promotion_final_decision", "Not attempted")
            st.write("**Latest promotion:**", promotion_status)
            baseline_metrics = manifest.get("baseline_metrics", {})
            if approved_version:
                st.subheader("Current approved model performance on selected run")
                try:
                    current_metrics = orchestrator.evaluate_approved_model_on_run(selected_run)
                    for dataset_name, result in current_metrics.items():
                        st.markdown(f"**{dataset_name.replace('_', ' ').title()}**")
                        _metric_cards(result.to_dict(), "")
                        st.caption(f"Confusion matrix (actual rows 0/1, predicted columns 0/1): {result.confusion_matrix}")
                except Exception as error:
                    st.warning(f"Current model evaluation unavailable: {error}")
            elif baseline_metrics:
                st.subheader("Reference model baseline")
                _metric_cards(baseline_metrics.get("fixed_validation", {}), "Fixed validation")

    with drift_tab:
        st.subheader("Reference versus recent production")
        if manifest and manifest.get("drift_report"):
            report = manifest["drift_report"]
            st.info(report.get("summary", "Feature drift report"))
            rows = report.get("feature_results", [])
            if rows:
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            try:
                reference = stored.splits.reference_train
                production = stored.splits.recent_production_evaluation
                feature = st.selectbox("Compare feature", list(DEFAULT_CONFIG.features.feature_columns))
                combined = pd.concat([
                    reference[[feature]].assign(Dataset="Reference"),
                    production[[feature]].assign(Dataset="Recent production"),
                ], ignore_index=True)
                if feature in DEFAULT_CONFIG.features.numerical_features:
                    fig = px.histogram(combined, x=feature, color="Dataset", barmode="overlay",
                                       histnorm="probability density", opacity=.65)
                else:
                    fig = px.histogram(combined, x=feature, color="Dataset", barmode="group",
                                       histnorm="probability")
                st.plotly_chart(fig, use_container_width=True)
            except Exception as error:
                st.warning(f"Feature comparison is unavailable: {error}")
        else:
            st.info("Select a run and detect drift to view the report. Drift is a feature-distribution signal, not proof of model degradation.")

    with performance_tab:
        st.subheader("Approved versus candidate on persisted holdouts")
        try:
            records = registry.list_records()
        except Exception as error:
            records = ()
            st.warning(f"Model version history is unavailable: {error}")
        versions = [record.version for record in records]
        candidates = [version for version in versions if version != approved_version]
        if selected_run and approved_version and candidates:
            candidate_version = st.selectbox("Candidate version", candidates)
            if st.button("Compare selected versions (read only)"):
                try:
                    comparison = orchestrator.compare_model_versions(
                        selected_run, approved_version, candidate_version)
                    for dataset_name, dataset_metrics in comparison.items():
                        st.markdown(f"**{dataset_name.replace('_', ' ').title()}**")
                        st.dataframe(pd.DataFrame([
                            {"model_version": version, **result.to_dict()}
                            for version, result in dataset_metrics.items()
                        ]).drop(columns="confusion_matrix"), use_container_width=True, hide_index=True)
                        for version, result in dataset_metrics.items():
                            st.caption(f"{version} confusion matrix: {result.confusion_matrix}")
                except Exception as error:
                    st.error(f"Comparison failed without changing registry status: {error}")
        elif manifest and manifest.get("promotion_event"):
            event = manifest["promotion_event"]
            for dataset_name in ("fixed_validation", "recent_production_evaluation"):
                st.markdown(f"**{dataset_name.replace('_', ' ').title()}**")
                st.dataframe(pd.DataFrame([
                    {"model": label, **(event.get(key, {}).get(dataset_name) or {})}
                    for label, key in (("Approved", "approved_metrics"),
                                       ("Candidate", "candidate_metrics"))
                ]).drop(columns="confusion_matrix", errors="ignore"),
                    use_container_width=True, hide_index=True)
        else:
            st.info("Performance comparisons require persisted model versions and evaluation records.")

    with retraining_tab:
        st.subheader("Retraining decisions")
        history, warnings = read_jsonl_history(orchestrator.config.retraining.decision_history_path)
        if history:
            st.dataframe(pd.DataFrame(history), use_container_width=True, hide_index=True)
        else:
            st.info("No retraining events recorded yet.")
        for warning in warnings:
            st.warning(warning)

    with promotion_tab:
        st.subheader("Promotion decisions")
        history, warnings = read_jsonl_history(orchestrator.config.promotion.decision_history_path)
        if history:
            st.dataframe(pd.DataFrame(history), use_container_width=True, hide_index=True)
        else:
            st.info("No promotion events recorded yet.")
        for warning in warnings:
            st.warning(warning)


if __name__ == "__main__":
    main()
