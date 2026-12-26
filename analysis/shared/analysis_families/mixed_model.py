from __future__ import annotations

from itertools import combinations
import warnings
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

from scipy import stats
from analysis.shared.roi_split import annotate_rows_with_split_group
from analysis.shared.analysis_families.common_helpers import row_compartments
from analysis.shared.state_utils import canonical_state_label

MIXED_MODEL_PREFLIGHT_SCHEMA_VERSION = 1
MIXED_MODEL_CONDITION_WARNING = 1.0e10
MIXED_MODEL_BASELINE_POLICY_VERSION = 1
MIXED_MODEL_BASELINE_PRIORITY = ("quiet_awake_blank", "quiet_awake_movies", "quiet_awake")


def order_mixed_model_states(states: Sequence[str]) -> List[str]:
    """Return states with the preferred quiet-awake reference first."""
    ordered = list(dict.fromkeys(str(state) for state in states if str(state).strip()))
    for preferred in MIXED_MODEL_BASELINE_PRIORITY:
        if preferred in ordered:
            return [preferred] + [state for state in ordered if state != preferred]
    return ordered


def _mixed_model_preflight(frame, formula, contrast_specs, state_levels, vc_formula, *, group_key="animal_key", group_label="animal"):
    result = {
        "schema_version": MIXED_MODEL_PREFLIGHT_SCHEMA_VERSION,
        "status": "eligible",
        "formula": str(formula),
        "n_rows": int(len(frame)),
        "n_fixed_effects": 0,
        "design_rank": 0,
        "condition_number": float("nan"),
        "n_animals": int(frame["animal_key"].nunique()) if len(frame) else 0,
        "n_days": int(frame["day_key"].nunique()) if len(frame) else 0,
        "n_units": int(frame["unit_key"].nunique()) if len(frame) else 0,
        "random_intercept_group": group_label,
        "observations_per_animal": {},
        "observations_per_random_intercept_group": {},
        "state_levels": list(state_levels),
        "contrast_status": [],
        "variance_components": list(vc_formula),
        "reasons": [],
    }
    if frame.empty or frame["response"].isna().all():
        result["status"] = "all_missing"
        result["reasons"].append("no finite response observations")
        return result
    counts = frame.groupby(group_key, dropna=False).size().to_dict()
    animal_counts = frame.groupby("animal_key", dropna=False).size().to_dict()
    result["observations_per_animal"] = {str(key): int(value) for key, value in animal_counts.items()}
    result["observations_per_random_intercept_group"] = {str(key): int(value) for key, value in counts.items()}
    if len(frame) < 4:
        result["status"] = "insufficient_data"
        result["reasons"].append("fewer than four finite observations")
    elif len(counts) < 2 or all(int(value) < 2 for value in counts.values()):
        result["status"] = "insufficient_groups"
        result["reasons"].append(f"{group_label} random-intercept groups lack replicated observations")
    elif len(state_levels) < 2:
        result["status"] = "single_level_factor"
        result["reasons"].append("state has fewer than two observed levels")
    try:
        import patsy
        design = patsy.dmatrix(formula.split("~", 1)[1], frame, return_type="dataframe")
        matrix = design.to_numpy(dtype=float)
        rank = int(np.linalg.matrix_rank(matrix))
        result["n_fixed_effects"] = int(matrix.shape[1])
        result["design_rank"] = rank
        if matrix.size and rank < matrix.shape[1]:
            result["status"] = "rank_deficient"
            result["reasons"].append("fixed-effect design matrix is rank deficient")
        elif matrix.size:
            condition = float(np.linalg.cond(matrix))
            result["condition_number"] = condition
            if np.isfinite(condition) and condition > MIXED_MODEL_CONDITION_WARNING and result["status"] == "eligible":
                result["status"] = "near_singular_warning"
                result["reasons"].append("fixed-effect condition number is high")
    except Exception as exc:
        result["status"] = "rank_deficient"
        result["reasons"].append(f"design construction failed: {exc}")
    observed_states = set(str(value) for value in frame["state"].unique())
    for spec in contrast_specs or []:
        if str(spec.get("kind")) != "state_pair":
            continue
        a, b = str(spec.get("state_a")), str(spec.get("state_b"))
        result["contrast_status"].append({
            "contrast": f"{a} vs {b}",
            "status": "estimable" if a in observed_states and b in observed_states else "non_estimable_contrast",
        })
    return result


def run_mixed_model_family(
    rows, response, scope, contrast_specs, shuffle_n, *, alerts=None, vc_level_keys=None, state_order=None, p_value_source="classical"
):
    """Fit the canonical animal-clustered mixed model for one response."""
    del vc_level_keys
    alerts = alerts if alerts is not None else []
    requested_source = str(p_value_source or "classical").strip().lower()
    effective_source = requested_source if requested_source == "classical" else "classical"
    if requested_source != "classical":
        alerts.append(f"[ALERT] Mixed-model shuffle p-values are not implemented for {response} ({scope}); using classical model p-values.")
    try:
        import pandas as pd
        from patsy import build_design_matrices
        from scipy import stats
        from statsmodels.regression.mixed_linear_model import MixedLM
    except Exception as exc:
        alerts.append(f"[ALERT] Mixed-model dependencies unavailable for {response} ({scope}): {exc}")
        return {"summary_rows": [], "state_summary_rows": [], "contrast_rows": [], "design": {}, "equation": None, "tested_terms": [], "tested_contrasts": [], "validation_rows": [], "p_value_source": effective_source, "p_value_source_requested": requested_source, "fit": {"converged": False, "fit_method": "unavailable", "error": str(exc)}}

    records = []
    for row in rows:
        try:
            value = float(row.get(response))
        except (TypeError, ValueError):
            continue
        if not np.isfinite(value):
            continue
        item = dict(row)
        item["response"] = value
        item["state"] = str(item.get("state") or "missing")
        item["animal_key"] = str(item.get("animal_id") or item.get("day_id") or "missing_animal")
        item["day_key"] = str(item.get("day_id") or item.get("expid") or "missing_day")
        item["unit_key"] = str(item.get("unit_id") or item.get("subject_id") or item.get("global_soma_id") or item.get("global_bouton_id") or item.get("global_dendrite_id") or item.get("global_spine_id") or item.get("roi_key") or item["day_key"])
        item["visual_response_cohort"] = str(item.get("visual_response_cohort") or "nonresponsive")
        item["split_group"] = str(item.get("split_group") or "missing")
        item["compartment"] = str(item.get("compartment") or "all")
        records.append(item)
    if not records:
        return {"summary_rows": [], "state_summary_rows": [], "contrast_rows": [], "design": {"preflight": {"schema_version": MIXED_MODEL_PREFLIGHT_SCHEMA_VERSION, "status": "all_missing", "formula": None, "n_rows": 0, "reasons": ["no finite response observations"]}}, "equation": None, "tested_terms": [], "tested_contrasts": [], "validation_rows": [], "p_value_source": effective_source, "p_value_source_requested": requested_source, "fit": {"converged": False, "fit_method": "preflight_skipped", "preflight_status": "all_missing", "error": "no finite response observations"}}

    frame = pd.DataFrame(records)
    state_levels = [str(state) for state in (state_order or []) if str(state) in set(frame["state"])]
    state_levels += [state for state in sorted(frame["state"].unique()) if state not in state_levels]
    state_levels = order_mixed_model_states(state_levels)
    state_reference = state_levels[0] if state_levels else None
    if state_reference is not None:
        frame["state"] = pd.Categorical(frame["state"], categories=state_levels, ordered=True)
    formula_terms = ["C(state)"]
    if frame["visual_response_cohort"].nunique() > 1:
        formula_terms.append("C(visual_response_cohort)")
        formula_terms.append("C(state):C(visual_response_cohort)")
    if frame["split_group"].nunique() > 1:
        formula_terms.append("C(split_group)")
        formula_terms.append("C(state):C(split_group)")
    if frame["compartment"].nunique() > 1:
        formula_terms.append("C(compartment)")
        formula_terms.append("C(state):C(compartment)")
    formula = "response ~ " + " + ".join(formula_terms)
    if frame["animal_key"].nunique() >= 2:
        group_key = "animal_key"
        group_label = "animal"
        vc_formula = {"day": "0 + C(day_key)", "unit": "0 + C(unit_key)"}
    else:
        group_key = "day_key"
        group_label = "experiment_day"
        vc_formula = {"unit": "0 + C(unit_key)"}
    frame["model_group_key"] = frame[group_key]
    preflight = _mixed_model_preflight(frame, formula, contrast_specs, state_levels, vc_formula, group_key="model_group_key", group_label=group_label)
    if preflight["status"] in {"insufficient_data", "insufficient_groups", "single_level_factor", "rank_deficient", "all_missing"}:
        return {"summary_rows": [], "state_summary_rows": [], "contrast_rows": [], "design": {"preflight": preflight}, "equation": formula, "tested_terms": [], "tested_contrasts": [], "validation_rows": [], "p_value_source": effective_source, "p_value_source_requested": requested_source, "fit": {"converged": False, "fit_method": "preflight_skipped", "preflight_status": preflight["status"], "error": "; ".join(preflight["reasons"])}}
    fit = None
    fit_method = "lbfgs"
    fit_error = None
    warning_messages = []
    try:
        model = MixedLM.from_formula(formula, groups="model_group_key", re_formula="1", vc_formula=vc_formula, data=frame)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fit = model.fit(reml=False, method="lbfgs", maxiter=300, disp=False)
            warning_messages.extend(str(item.message) for item in caught)
        if not bool(getattr(fit, "converged", False)):
            fit_method = "powell"
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                fit = model.fit(reml=False, method="powell", maxiter=300, disp=False)
                warning_messages.extend(str(item.message) for item in caught)
    except Exception as exc:
        fit_error = str(exc)
        # Small or perfectly balanced synthetic/cohort subsets can make a
        # variance component unidentifiable.  Retain the animal random
        # intercept and the identifiable ROI component rather than silently
        # reverting to an independent test.
        try:
            fit_method = "lbfgs_unit_fallback"
            model = MixedLM.from_formula(formula, groups="model_group_key", re_formula="1", vc_formula={"unit": "0 + C(unit_key)"}, data=frame)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                fit = model.fit(reml=False, method="lbfgs", maxiter=300, disp=False)
                warning_messages.extend(str(item.message) for item in caught)
            if not bool(getattr(fit, "converged", False)):
                fit_method = "powell_unit_fallback"
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    fit = model.fit(reml=False, method="powell", maxiter=300, disp=False)
                    warning_messages.extend(str(item.message) for item in caught)
        except Exception as fallback_exc:
            fit_error = f"{exc}; fallback: {fallback_exc}"
            alerts.append(f"[ALERT] Mixed-model fit failed for {response} ({scope}): {fit_error}")

    singular_or_non_pd = any(any(token in message.lower() for token in ("not positive definite", "boundary", "singular")) for message in warning_messages)
    inferential_fit_ok = bool(fit is not None and getattr(fit, "converged", False) and not singular_or_non_pd)
    if singular_or_non_pd:
        alerts.append(f"[ALERT] Mixed-model fit for {response} ({scope}) emitted singular/boundary diagnostics; inferential contrasts are suppressed.")

    state_summary_rows = []
    for state in state_levels:
        subset = frame.loc[frame["state"] == state, "response"]
        if len(subset):
            state_summary_rows.append({"response": response, "scope": scope, "state": state, "mean": float(subset.mean()), "estimate": float(subset.mean()), "n": int(len(subset)), "n_animals": int(frame.loc[frame["state"] == state, "animal_key"].nunique()), "n_days": int(frame.loc[frame["state"] == state, "day_key"].nunique())})

    def prediction_row(state, *, cohort=None, split_group=None, compartment=None):
        row = {column: frame.iloc[0][column] for column in frame.columns}
        row["state"] = str(state)
        if cohort is not None:
            row["visual_response_cohort"] = str(cohort)
        if split_group is not None:
            row["split_group"] = str(split_group)
        if compartment is not None:
            row["compartment"] = str(compartment)
        return pd.DataFrame([row])

    def contrast(label, left_row, right_row, spec):
        if not inferential_fit_ok:
            return {"response": response, "scope": scope, "contrast_name": label, "estimate": float("nan"), "p_value": float("nan"), "p_value_source": effective_source, "status": "fit_failed_or_diagnostic_warning", **spec}
        try:
            left = build_design_matrices([fit.model.data.design_info], left_row, return_type="dataframe")[0].to_numpy(dtype=float)[0]
            right = build_design_matrices([fit.model.data.design_info], right_row, return_type="dataframe")[0].to_numpy(dtype=float)[0]
            vector = left - right
            estimate = float(vector @ fit.fe_params.to_numpy())
            covariance = np.asarray(fit.cov_params(), dtype=float)
            covariance = covariance[: len(vector), : len(vector)]
            se = float(np.sqrt(max(0.0, vector @ covariance @ vector)))
            z_value = estimate / se if se > 0 else float("nan")
            p_value = float(2.0 * stats.norm.sf(abs(z_value))) if np.isfinite(z_value) else float("nan")
            ci = 1.96 * se if np.isfinite(se) else float("nan")
            return {"response": response, "scope": scope, "contrast_name": label, "estimate": estimate, "standard_error": se, "lower_ci": estimate - ci if np.isfinite(ci) else float("nan"), "upper_ci": estimate + ci if np.isfinite(ci) else float("nan"), "p_value": p_value, "classical_p": p_value, "p_value_source": effective_source, "status": "ok", **spec}
        except Exception as exc:
            alerts.append(f"[ALERT] Mixed-model contrast failed for {response} ({label}): {exc}")
            return {"response": response, "scope": scope, "contrast_name": label, "estimate": float("nan"), "p_value": float("nan"), "p_value_source": effective_source, "status": "contrast_failed", **spec}

    contrast_rows = []
    reference_cohort = sorted(frame["visual_response_cohort"].unique())[0]
    reference_split = sorted(frame["split_group"].unique())[0]
    reference_compartment = sorted(frame["compartment"].unique())[0]
    for spec in contrast_specs or []:
        kind = spec.get("kind")
        if kind == "state_pair":
            a, b = str(spec.get("state_a")), str(spec.get("state_b"))
            if a in state_levels and b in state_levels:
                contrast_rows.append(contrast(f"{a} vs {b}", prediction_row(a), prediction_row(b), {"contrast_type": kind, "state_a": a, "state_b": b}))
        elif kind == "visual_response_cohort" and frame["visual_response_cohort"].nunique() > 1:
            levels = sorted(frame["visual_response_cohort"].unique())
            contrast_rows.append(contrast(f"{levels[1]} vs {levels[0]}", prediction_row(state_levels[0], cohort=levels[1]), prediction_row(state_levels[0], cohort=levels[0]), {"contrast_type": kind, "cohort_a": levels[1], "cohort_b": levels[0]}))
        elif kind == "split_group_pair" and frame["split_group"].nunique() > 1:
            contrast_rows.append(contrast(f"{spec.get('group_a')} vs {spec.get('group_b')}", prediction_row(spec.get("state"), split_group=spec.get("group_a")), prediction_row(spec.get("state"), split_group=spec.get("group_b")), {"contrast_type": kind, **spec}))
        elif kind == "basal_apical" and {"basal", "apical"}.issubset(set(frame["compartment"])):
            contrast_rows.append(contrast("apical vs basal", prediction_row(spec.get("state"), compartment="apical"), prediction_row(spec.get("state"), compartment="basal"), {"contrast_type": kind, **spec}))

    fixed_effect_names = []
    if fit is not None:
        fixed_effect_names = [str(name) for name in getattr(fit, "fe_params", {}).index] if hasattr(getattr(fit, "fe_params", None), "index") else [str(name) for name in getattr(getattr(fit, "model", None), "exog_names", [])]
    summary_rows = []
    if fit is not None:
        beta = np.asarray(getattr(fit, "fe_params", []), dtype=float).ravel()
        covariance = np.asarray(fit.cov_params(), dtype=float)
        covariance = covariance[: len(beta), : len(beta)]
        pvalues = getattr(fit, "pvalues", {})
        params = getattr(fit, "params", {})
        for index, term in enumerate(fixed_effect_names):
            estimate = float(beta[index]) if index < len(beta) else float("nan")
            variance = float(covariance[index, index]) if index < covariance.shape[0] else float("nan")
            se = float(np.sqrt(variance)) if np.isfinite(variance) and variance > 0 else float("nan")
            p_value = pvalues.get(term, float("nan")) if hasattr(pvalues, "get") else float("nan")
            summary_rows.append({
                "response": response,
                "scope": scope,
                "model_name": f"{scope}_{response}",
                "term": term,
                "estimate": estimate,
                "se": se,
                "z": estimate / se if np.isfinite(se) and se > 0 else float("nan"),
                "p_value": float(p_value) if np.isfinite(p_value) else float("nan"),
                "random_structure": fit_method,
                "fit_method": fit_method,
                "converged": bool(inferential_fit_ok),
                "n_obs": int(len(frame)),
                "n_animals": int(frame["animal_key"].nunique()),
                "n_sessions": int(frame["day_key"].nunique()),
                "n_dendrites": int(frame["unit_key"].nunique()),
            })
    tested_terms = list(summary_rows)
    design = {
        "state_levels": state_levels,
        "state_reference": state_reference,
        "baseline_policy_version": MIXED_MODEL_BASELINE_POLICY_VERSION,
        "formula": formula,
        "fixed_effect_names": fixed_effect_names,
        "inferential_status": "valid" if inferential_fit_ok else "invalid_fit",
        "random_effect_group": "animal_key",
        "preflight": preflight,
        "variance_components": list(vc_formula),
        "n_rows": int(len(frame)),
        "n_obs": int(len(frame)),
        "n_animals": int(frame["animal_key"].nunique()),
        "n_days": int(frame["day_key"].nunique()),
        "n_units": int(frame["unit_key"].nunique()),
        "include_compartment": bool(frame["compartment"].nunique() > 1),
        "compartment_levels": sorted(str(value) for value in frame["compartment"].unique()),
        "compartment_reference": reference_compartment,
        "interaction_compartments": [str(value) for value in sorted(frame["compartment"].unique()) if str(value) != reference_compartment],
        "include_split_group": bool(frame["split_group"].nunique() > 1),
        "split_group_levels": sorted(str(value) for value in frame["split_group"].unique()),
        "split_group_reference": reference_split,
        "include_visual_response": bool(frame["visual_response_cohort"].nunique() > 1),
        "visual_response_levels": sorted(str(value) for value in frame["visual_response_cohort"].unique()),
        "visual_response_reference": reference_cohort,
        "baseline_policy_version": MIXED_MODEL_BASELINE_POLICY_VERSION,
    }
    fit_payload = {"converged": bool(inferential_fit_ok), "preflight_status": preflight.get("status", "eligible"), "fit_method": fit_method if fit is not None else "failed", "fallback_used": bool(fit is not None and "fallback" in fit_method), "singular_or_non_pd": bool(singular_or_non_pd), "warning_messages": warning_messages, "error": fit_error, "aic": float(fit.aic) if fit is not None and np.isfinite(fit.aic) else float("nan"), "bic": float(fit.bic) if fit is not None and np.isfinite(fit.bic) else float("nan")}
    return {"summary_rows": summary_rows, "state_summary_rows": state_summary_rows, "contrast_rows": contrast_rows, "design": design, "equation": formula, "tested_terms": tested_terms, "tested_contrasts": contrast_rows, "validation_rows": [], "p_value_source": effective_source, "p_value_source_requested": requested_source, "fit": fit_payload}

def _mixed_model_table_from_rows(rows: Sequence[Mapping[str, Any]], compartment: Optional[str] = None) -> List[Dict[str, Any]]:
    table_rows: List[Dict[str, Any]] = []
    compartment_filter = str(compartment or "").strip().lower() or None
    for row in rows:
        row_compartment = str(row.get("compartment") or "").strip().lower()
        if compartment_filter is not None and row_compartment != compartment_filter:
            continue
        roi_id = row.get("roi_id")
        if roi_id is None or str(roi_id).strip() == "":
            roi_id = row.get(f"{row_compartment}_id")
        if roi_id is None or str(roi_id).strip() == "":
            roi_id = row.get("roi_index")
        unit_id = ""
        for unit_column in ("unit_id", "global_soma_id", "global_bouton_id", "global_dendrite_id", "global_spine_id"):
            candidate = str(row.get(unit_column) or "").strip()
            if candidate:
                unit_id = candidate
                break
        if not unit_id:
            continue
        table_rows.append({
            "animal_id": row.get("animal_id"),
            "day_id": row.get("day_id"),
            "expid": row.get("expid"),
            "mode": row.get("mode"),
            "state": row.get("state"),
            "compartment": row_compartment,
            "channel": row.get("channel"),
            "roi_id": roi_id,
            "unit_id": unit_id,
            "subject_id": unit_id,
            "soma_id": row.get("soma_id"),
            "bouton_id": row.get("bouton_id"),
            "soma_unit_id": row.get("soma_unit_id"),
            "bouton_unit_id": row.get("bouton_unit_id"),
            "global_soma_id": row.get("global_soma_id"),
            "global_bouton_id": row.get("global_bouton_id"),
            "roi_key": row.get("roi_key") or unit_id,
            "roi_index": row.get("roi_index"),
            "visual_response_cohort": str(row.get("visual_response_cohort") or row.get("cohort") or "nonresponsive"),
            "mean_activity": float(row.get("mean", float("nan"))),
            "event_frequency_per_min": float(row.get("event_frequency_per_min", float("nan"))),
        })
    return table_rows



def assess_mixed_model_branch(branch: Mapping[str, Any] | None) -> Dict[str, Any]:
    """Assess whether a mixed-model branch contains renderable fitted results."""
    branch = branch if isinstance(branch, Mapping) else {}
    designs = branch.get("designs", {})
    summary_rows = branch.get("summary_rows", {})
    designs = designs if isinstance(designs, Mapping) else {}
    summary_rows = summary_rows if isinstance(summary_rows, Mapping) else {}
    responses = sorted(set(str(key) for key in designs) | set(str(key) for key in summary_rows))
    response_diagnostics: Dict[str, Dict[str, Any]] = {}
    valid_responses: List[str] = []
    for response in responses:
        design = designs.get(response, {})
        rows = summary_rows.get(response, [])
        rows = rows if isinstance(rows, list) else []
        terms = [str(term) for term in (design.get("fixed_effect_names", []) if isinstance(design, Mapping) else []) if str(term)]
        row_by_term = {str(row.get("term")): row for row in rows if isinstance(row, Mapping)}
        missing_terms = [term for term in terms if term not in row_by_term]
        nonfinite_terms = []
        for term in terms:
            if term not in row_by_term:
                continue
            try:
                estimate = float(row_by_term[term].get("estimate"))
            except (TypeError, ValueError):
                estimate = float("nan")
            if not np.isfinite(estimate):
                nonfinite_terms.append(term)
        preflight = design.get("preflight", {}) if isinstance(design, Mapping) else {}
        response_status = "available"
        if not rows:
            response_status = "no_input_rows" if int(preflight.get("n_rows", 0) or 0) == 0 else "invalid_model_rows"
        elif not terms or missing_terms or nonfinite_terms:
            response_status = "invalid_model_rows"
        if response_status == "available":
            valid_responses.append(response)
        response_diagnostics[response] = {
            "status": response_status,
            "summary_row_count": len(rows),
            "fixed_effect_count": len(terms),
            "missing_fixed_effects": missing_terms,
            "nonfinite_estimates": nonfinite_terms,
            "preflight_status": preflight.get("status") if isinstance(preflight, Mapping) else None,
            "preflight_rows": int(preflight.get("n_rows", 0) or 0) if isinstance(preflight, Mapping) else 0,
        }
    if valid_responses:
        status, reason = "available", "at least one response has complete finite fitted-model rows"
    elif not responses:
        status, reason = "no_input_rows", "branch has no model responses"
    elif all(item["status"] == "no_input_rows" for item in response_diagnostics.values()):
        status, reason = "no_input_rows", "all model responses have no finite input rows"
    else:
        status, reason = "invalid_model_rows", "no response has complete finite fitted-model rows"
    return {"status": status, "reason": reason, "valid_responses": valid_responses, "response_diagnostics": response_diagnostics}


def finalize_mixed_model_branch(branch: Dict[str, Any], *, has_input_rows: bool) -> Dict[str, Any]:
    """Attach authoritative availability/status diagnostics to a model branch."""
    diagnostic = assess_mixed_model_branch(branch)
    if not has_input_rows and diagnostic["status"] == "invalid_model_rows":
        diagnostic["status"] = "no_input_rows"
        diagnostic["reason"] = "branch has no rows after state/cohort filtering"
    branch["available"] = diagnostic["status"] == "available"
    branch["availability_status"] = diagnostic["status"]
    branch["availability_reason"] = diagnostic["reason"]
    branch["response_diagnostics"] = diagnostic["response_diagnostics"]
    return branch

def _contrast_specs(state_comparison_states: Sequence[str], include_visual_response: bool) -> List[Dict[str, Any]]:
    state_pairs = [
        {"kind": "state_pair", "state_a": state_a, "state_b": state_b}
        for state_a, state_b in combinations([state for state in state_comparison_states if state], 2)
    ]
    visual_response_pairs = [{"kind": "visual_response_cohort"}] if include_visual_response else []
    return state_pairs + visual_response_pairs


def _run_branch(
    table_rows: Sequence[Mapping[str, Any]],
    *,
    compartment: str,
    scope: str,
    state_order: Sequence[str],
    state_comparison_states: Sequence[str],
    shuffle_n: int,
    p_value_source: str,
    state_filter: Sequence[str] | None = None,
    vc_level_keys: Sequence[str] | None = ("unit_id",),
) -> Dict[str, Any]:
    responses = ["mean_activity", "event_frequency_per_min"]
    include_visual_response = any(str(row.get("visual_response_cohort") or "nonresponsive") == "responsive" for row in table_rows) and any(str(row.get("visual_response_cohort") or "nonresponsive") == "nonresponsive" for row in table_rows)
    contrast_specs = _contrast_specs(state_comparison_states, include_visual_response)
    branch: Dict[str, Any] = {
        "available": bool(table_rows),
        "compartment": compartment,
        "p_value_source": p_value_source,
        "p_value_source_requested": p_value_source,
        "summary_rows": {},
        "state_summary_rows": {},
        "contrast_rows": [],
        "designs": {},
        "model_equations": {},
        "tested_terms": {},
        "tested_contrasts": {},
        "selection": {
            "compartment": compartment,
            "state_comparison_states": list(state_comparison_states),
            "state_reference": order_mixed_model_states(state_comparison_states)[0] if order_mixed_model_states(state_comparison_states) else None,
            "visual_response_cohort": None,
        },
        "validation_rows": [],
        "alerts": [],
    }
    alerts: List[str] = branch["alerts"]
    working_rows = list(table_rows)
    if state_filter is not None:
        state_filter_set = {str(state).strip() for state in state_filter if state is not None and str(state).strip()}
        working_rows = [row for row in working_rows if str(row.get("state")) in state_filter_set]
    if not working_rows:
        return finalize_mixed_model_branch(branch, has_input_rows=False)
    if not state_order:
        state_order = sorted({str(row.get("state") or "") for row in working_rows if row.get("state")})
    valid_state_order = [state for state in state_order if any(str(row.get("state")) == state for row in working_rows)]
    branch_state_order = valid_state_order or list(state_order)
    for response in responses:
        result = run_mixed_model_family(
            list(working_rows),
            response,
            scope,
            contrast_specs,
            shuffle_n,
            alerts=alerts,
            vc_level_keys=vc_level_keys,
            state_order=branch_state_order,
            p_value_source=p_value_source,
        )
        branch["summary_rows"][response] = list(result.get("summary_rows", []))
        branch["state_summary_rows"][response] = list(result.get("state_summary_rows", []))
        branch["contrast_rows"].extend(result.get("contrast_rows", []))
        if result.get("design") is not None:
            branch["designs"][response] = result.get("design")
        branch["model_equations"][response] = result.get("equation")
        branch["tested_terms"][response] = list(result.get("tested_terms", []))
        branch["tested_contrasts"][response] = list(result.get("tested_contrasts", []))
        branch["p_value_source"] = result.get("p_value_source", p_value_source)
        branch["p_value_source_requested"] = result.get("p_value_source_requested", p_value_source)
        branch["validation_rows"].extend(result.get("validation_rows", []))
    return finalize_mixed_model_branch(branch, has_input_rows=bool(working_rows))


def run_family(
    activity_rows: Sequence[Mapping[str, Any]],
    *,
    state_comparison_states: Sequence[str],
    basal_apical_states: Sequence[str] | None = None,
    shuffle_n: int,
    mixed_model_contrast_p_source: str = "classical",
    vc_level_keys: Sequence[str] | None = ("unit_id",),
) -> Dict[str, Any]:
    del basal_apical_states
    compartments = row_compartments(activity_rows, include_all=False) or ["all"]
    state_order = order_mixed_model_states([state for state in state_comparison_states if state])
    if not state_order:
        state_order = sorted({str(row.get("state") or "") for row in activity_rows if row.get("state")})
    state_order = order_mixed_model_states(state_order)
    results: Dict[str, Any] = {}
    for compartment in compartments:
        compartment_rows = _mixed_model_table_from_rows(activity_rows, None if compartment == "all" else compartment)
        if not compartment_rows:
            continue
        results[compartment] = {
            "selected_state": _run_branch(
                compartment_rows,
                compartment=compartment,
                scope="selected_state",
                state_order=state_order,
                state_comparison_states=state_comparison_states,
                shuffle_n=shuffle_n,
                p_value_source=mixed_model_contrast_p_source,
                state_filter=state_comparison_states,
                vc_level_keys=vc_level_keys,
            ),
        }
    return results


def run_split_family(
    table_rows: Sequence[Mapping[str, Any]],
    membership_rows: Sequence[Mapping[str, Any]],
    *,
    response_columns: Sequence[str],
    state_comparison_states: Sequence[str],
    shuffle_n: int,
    mixed_model_contrast_p_source: str = "classical",
    scope: str = "selected_state",
    state_filter: Sequence[str] | None = None,
    vc_level_keys: Sequence[str] | None = ("unit_id",),
    split_group_column: str = "split_group",
    visual_response_cohort: str | None = None,
) -> Dict[str, Any]:
    annotated_rows = annotate_rows_with_split_group(table_rows, membership_rows, group_column=split_group_column)
    working_rows = [row for row in annotated_rows if str(row.get(split_group_column) or "").strip()]
    if state_filter is not None:
        state_filter_set = {str(state).strip() for state in state_filter if state is not None and str(state).strip()}
        working_rows = [row for row in working_rows if str(row.get("state")) in state_filter_set]
    cohort_key = str(visual_response_cohort or "").strip().lower()
    if cohort_key in {"responsive", "nonresponsive"}:
        working_rows = [row for row in working_rows if str(row.get("visual_response_cohort") or "nonresponsive").strip().lower() == cohort_key]
    response_names = [str(column).strip() for column in response_columns if str(column).strip()]
    p_value_source = str(mixed_model_contrast_p_source or "classical").strip().lower()
    if p_value_source not in {"classical", "shuffle"}:
        p_value_source = "classical"
    branch: Dict[str, Any] = {
        "available": bool(working_rows) and bool(response_names),
        "p_value_source": p_value_source,
        "p_value_source_requested": p_value_source,
        "summary_rows": {},
        "contrast_rows": [],
        "designs": {},
        "model_equations": {},
        "tested_terms": {},
        "tested_contrasts": {},
        "selection": {
            "state_comparison_states": [canonical_state_label(state) for state in state_comparison_states if canonical_state_label(state)],
            "split_group_column": split_group_column,
            "split_group_levels": [],
            "split_group_reference": None,
            "visual_response_cohort": cohort_key or "all",
        },
        "validation_rows": [],
        "alerts": [],
        "table_rows": working_rows,
    }
    alerts: List[str] = branch["alerts"]
    if not working_rows or not response_names:
        return finalize_mixed_model_branch(branch, has_input_rows=False)
    state_order = order_mixed_model_states([canonical_state_label(state) for state in state_comparison_states if canonical_state_label(state)])
    if not state_order:
        state_order = [canonical_state_label(row.get("state")) for row in working_rows if canonical_state_label(row.get("state"))]
    state_order = order_mixed_model_states(list(dict.fromkeys(state_order)))
    if not state_order:
        state_order = sorted({str(row.get("state") or "") for row in working_rows if row.get("state")})
    valid_state_order = [state for state in state_order if any(str(row.get("state")) == state for row in working_rows)]
    branch_state_order = valid_state_order or list(state_order)
    branch["selection"]["state_reference"] = branch_state_order[0] if branch_state_order else None

    split_group_rank: Dict[str, float] = {}
    split_group_levels: List[str] = []
    for row in working_rows:
        group = str(row.get(split_group_column) or "").strip()
        if not group:
            continue
        if group not in split_group_levels:
            split_group_levels.append(group)
        rank_value = row.get(f"{split_group_column}_rank")
        try:
            rank_float = float(rank_value)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(rank_float):
            continue
        current = split_group_rank.get(group)
        if current is None or rank_float < current:
            split_group_rank[group] = rank_float
    if split_group_rank:
        split_group_levels = sorted(split_group_levels, key=lambda group: (split_group_rank.get(group, float("inf")), group))
    branch["selection"]["split_group_levels"] = list(split_group_levels)
    branch["selection"]["split_group_reference"] = split_group_levels[0] if split_group_levels else None

    include_visual_response = any(str(row.get("visual_response_cohort") or "nonresponsive") == "responsive" for row in working_rows) and any(str(row.get("visual_response_cohort") or "nonresponsive") == "nonresponsive" for row in working_rows)
    contrast_specs = _contrast_specs(branch_state_order, include_visual_response)
    if len(split_group_levels) == 2:
        reference_group = split_group_levels[0]
        comparison_group = split_group_levels[1]
        for state in branch_state_order:
            contrast_specs.append({
                "kind": "split_group_pair",
                "state": state,
                "group_a": comparison_group,
                "group_b": reference_group,
            })
    compartment_levels = {
        str(row.get("compartment") or "").strip().lower()
        for row in working_rows
        if str(row.get("compartment") or "").strip()
    }
    if {"basal", "apical"}.issubset(compartment_levels):
        for state in branch_state_order:
            contrast_specs.append({
                "kind": "basal_apical",
                "state": state,
            })

    for response in response_names:
        result = run_mixed_model_family(
            list(working_rows),
            response,
            scope,
            contrast_specs,
            shuffle_n,
            alerts=alerts,
            vc_level_keys=vc_level_keys,
            state_order=branch_state_order,
            p_value_source=p_value_source,
        )
        branch["summary_rows"][response] = list(result.get("summary_rows", []))
        branch["contrast_rows"].extend(result.get("contrast_rows", []))
        if result.get("design") is not None:
            branch["designs"][response] = result.get("design")
        branch["model_equations"][response] = result.get("equation")
        branch["tested_terms"][response] = list(result.get("tested_terms", []))
        branch["tested_contrasts"][response] = list(result.get("tested_contrasts", []))
        branch["p_value_source"] = result.get("p_value_source", p_value_source)
        branch["p_value_source_requested"] = result.get("p_value_source_requested", p_value_source)
        branch["validation_rows"].extend(result.get("validation_rows", []))
    return finalize_mixed_model_branch(branch, has_input_rows=bool(working_rows))


__all__ = [
    "run_family",
    "run_split_family",
    "assess_mixed_model_branch",
    "finalize_mixed_model_branch",
    "order_mixed_model_states",
]
