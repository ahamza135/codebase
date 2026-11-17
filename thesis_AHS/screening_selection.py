"""Auditable Morris evidence and a reviewed, fresh reduced Sobol design.

This reporting layer does not estimate sensitivity indices or execute models.
There is deliberately no numerical influence cutoff or automatic exclusion.
"""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pandas as pd

from thesis_AHS.configuration import _validate_sensitivity, validate_configuration
from thesis_AHS.parameter_registry import REGISTRY, scalar_problem
from thesis_AHS.parameters import PARAMETERS, build_salib_problem, resolve_parameters
from thesis_AHS.responses import RESPONSES
from thesis_AHS.storage import atomic_write, csv_bytes, json_bytes, read_json, sha256


CONDITIONAL_NOTICE = "Reduced-factor Sobol results are conditional on the fixed values chosen for excluded factors."
STATISTICS = ("mu", "mu_star", "morris_sigma", "mu_star_conf")
STATUSES = {"RETAIN", "REVIEW", "EXCLUDE"}


def content_hash(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode())


def _text(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty string.")
    return value


def _records(frame):
    return frame.astype(object).where(pd.notna(frame), None).to_dict("records")


def _factors(config):
    if config["schema_version"] == 2:
        return deepcopy(config["factors"])
    return [{"name": p["name"], "bounds": p["bounds"]} for p in config["parameters"] if p["active"]]


def _metadata(config, name):
    if config.get("purpose") == "expanded_morris_design":
        from thesis_AHS.morris_campaign_parameters import factor_metadata
        return factor_metadata(name)
    if config["schema_version"] == 2:
        p = REGISTRY[name]
        return dict(scientific_category=p.role, factor_type=p.kind,
                    transformation="uniform_discrete_inverse_cdf" if p.kind == "integer" else p.transform,
                    units=p.units, method_applicability=list(p.methods) or ["shared across methods"],
                    scientific_relevance_note=p.interpretation or "Scientific relevance requires review.")
    p = PARAMETERS[name]
    return dict(scientific_category="interpolation" if p.interpolation_methods else "sampling",
                factor_type=p.parameter_type, transformation=p.transform,
                units={"delta": "horizontal model units", "sampling_sigma": "dimensionless",
                       "log10_smoothing": "log10 of physical smoothing"}[name],
                method_applicability=list(p.interpolation_methods) or ["shared across methods"],
                scientific_relevance_note=p.description)


def _context(config):
    v2 = config["schema_version"] == 2
    geometry = ({**config["geometry"], "fixed_geometry_values": {
        k: v for k, v in config["fixed"].items() if REGISTRY[k].role == "geometry"}}
        if "geometry" in config else config.get("conditions", {"scenario": config.get("scenario")}))
    replicate = config["replication"] if v2 else {"sampling_seed": config["sampling"]["seed"]}
    return dict(method=config.get("interpolation", {}).get("method", "not specified"),
                method_condition=config.get("interpolation", {}), geometry_condition=geometry,
                realization=replicate)


def _comparison(config, sensitivity, responses):
    """Match domains/settings before comparing ranks; geometry is stratified later."""
    v2 = config["schema_version"] == 2
    fixed = ({k: v for k, v in config["fixed"].items() if REGISTRY[k].role != "geometry"} if v2 else
             {p["name"]: p["value"] for p in config["parameters"] if not p["active"]})
    comparison = dict(schema_version=config["schema_version"], factors=_factors(config), fixed=fixed,
                interpolation=config.get("interpolation"), sampling={k: v for k, v in config["sampling"].items() if k != "seed"},
                grid=config.get("grid"), evaluation=config.get("evaluation"), responses=responses,
                morris_levels=sensitivity["levels"], trajectories=sensitivity["trajectories"],
                design_seed=sensitivity["design_seed"],
                scaled=sensitivity["analysis"]["scaled"], confidence_level=sensitivity["analysis"]["conf_level"])
    if config.get("purpose") == "expanded_morris_design":
        comparison.update(integer_mapping=config["integer_mapping"],
                          optimal_trajectories=sensitivity["optimal_trajectories"],
                          local_optimization=sensitivity["local_optimization"])
    return comparison


def screening_source(configuration, rankings, *, sensitivity=None, responses=None,
                     provenance=None, factor_notes=None):
    """Validate complete response x factor statistics; accept v1 or v2 metadata.

    V2 Morris settings are separate because its current model schema is still a
    validation schema. A source does not enable production preparation.
    """
    config = validate_configuration(configuration)
    settings = deepcopy(sensitivity if sensitivity is not None else config.get("sensitivity"))
    if config.get("purpose") == "expanded_morris_design":
        from thesis_AHS.morris_campaign import validate_sensitivity
        validate_sensitivity(settings)
        if settings != config["sensitivity"]:
            raise ValueError("Morris settings differ from the frozen expanded configuration.")
    else:
        _validate_sensitivity(settings)
    if settings["method"] != "morris":
        raise ValueError("Screening evidence requires completed Morris analysis.")
    if config["schema_version"] == 1 and settings != config["sensitivity"]:
        raise ValueError("Morris settings differ from the parent configuration.")
    responses = list(responses if responses is not None else config.get("evaluation", {}).get("responses", []))
    if not responses or len(set(responses)) != len(responses) or any(r not in RESPONSES for r in responses):
        raise ValueError("Declare unique supported responses.")
    if config["schema_version"] == 1 and responses != config["evaluation"]["responses"]:
        raise ValueError("Responses differ from the parent configuration.")
    factors = _factors(config)
    names = [p["name"] for p in factors]
    if not names:
        raise ValueError("A screening source needs active scalar factors.")
    frame = pd.DataFrame(rankings).copy()
    required = {"response", "parameter", *STATISTICS}
    if not required <= set(frame):
        raise ValueError(f"Missing Morris columns: {sorted(required-set(frame))}")
    expected = {(r, name) for r in responses for name in names}
    if frame.duplicated(["response", "parameter"]).any() or set(zip(frame.response, frame.parameter)) != expected:
        raise ValueError("Morris evidence must contain exactly one row per configured response/factor.")
    stats = frame[list(STATISTICS)].to_numpy(dtype=float)
    if not np.isfinite(stats).all() or (frame[["mu_star", "morris_sigma", "mu_star_conf"]].to_numpy(dtype=float) < 0).any():
        raise ValueError("Morris statistics must be finite; absolute effects, sigma and half-widths cannot be negative.")
    # Only a roundoff allowance, never an influence/selection threshold.
    if np.any(np.abs(stats[:, 0]) > stats[:, 1]+1e-12*np.maximum(1., stats[:, 1])):
        raise ValueError("Morris |mu| cannot exceed mu_star.")
    frame[list(STATISTICS)] = stats
    frame["computed_rank"] = frame.groupby("response", sort=False).mu_star.rank(method="min", ascending=False).astype(int)
    if "rank" in frame and not np.array_equal(frame["rank"].to_numpy(dtype=float), frame.computed_rank.to_numpy()):
        raise ValueError("Saved Morris ranks disagree with mu_star (ties use minimum rank).")
    notes = deepcopy(factor_notes or {})
    if not isinstance(notes, dict) or set(notes)-set(names):
        raise ValueError("Factor notes must refer to screened factors.")
    for note in notes.values():
        if not isinstance(note, dict) or set(note)-{"validity_notes", "identifiability_notes", "scientific_relevance_note"}:
            raise ValueError("Unsupported scientific note fields.")
        for key, value in note.items():
            _text(value, key)
    frame = frame.set_index(["response", "parameter"])
    rows = []
    for r in responses:
        for name in names:
            s = frame.loc[(r, name)]
            rows.append(dict(response=r, parameter=name, **{k: float(s[k]) for k in STATISTICS}))
    return dict(artifact_type="morris_screening_source", model_configuration=config,
                sensitivity=settings, responses=responses, rankings=rows,
                provenance=deepcopy(provenance or {"origin": "caller_supplied_completed_statistics"}), factor_notes=notes)


def read_screening_source(path):
    raw = read_json(path)
    if raw.get("artifact_type") != "morris_screening_source":
        raise ValueError("Expected a Morris screening-source artifact.")
    return screening_source(raw["model_configuration"], raw["rankings"], sensitivity=raw["sensitivity"],
                            responses=raw["responses"], provenance=raw["provenance"], factor_notes=raw["factor_notes"])


def source_from_experiment(directory):
    """Read-only reanalysis through the existing SALib wrapper and data validator."""
    from thesis_AHS.sensitivity import analyze_morris, load_analysis_inputs
    inputs = load_analysis_inputs(directory)
    if inputs.experiment.configuration["sensitivity"]["method"] != "morris":
        raise ValueError("Parent experiment must be Morris.")
    result = analyze_morris(inputs)
    path = inputs.experiment.directory / "analysis/morris_rankings.csv"
    provenance = {"origin": "read_only_saved_experiment_reanalysis", "experiment_directory": str(inputs.experiment.directory),
                  "experiment_fingerprint": inputs.experiment.manifest["experiment_fingerprint"],
                  "configuration_sha256": inputs.experiment.manifest["configuration_sha256"],
                  "design_sha256": inputs.experiment.manifest["design_sha256"], "merged_sha256": inputs.merged_sha256,
                  "model_evaluations_executed": 0}
    if path.exists():
        saved = pd.read_csv(path).set_index(["response", "parameter"])
        actual = result.rankings.set_index(["response", "parameter"])
        if saved.index.has_duplicates or set(saved.index) != set(actual.index):
            raise ValueError("Saved Morris rankings have inconsistent factor/response rows.")
        differences = np.abs(saved.loc[actual.index, list(STATISTICS)].to_numpy()-actual[list(STATISTICS)].to_numpy())
        if not np.isfinite(differences).all() or np.any(differences > 1e-12):
            raise ValueError("Saved Morris statistics differ from read-only reanalysis beyond atol=1e-12, rtol=0.")
        provenance.update(rankings_sha256=sha256(path.read_bytes()), maximum_reanalysis_difference=float(differences.max()))
    return screening_source(inputs.experiment.configuration, result.rankings, provenance=provenance)


def screening_evidence(sources):
    """Construct unit-preserving rows, never average effects across responses."""
    if not sources:
        raise ValueError("At least one screening source is required.")
    rows, comparisons, identities = [], [], set()
    for raw in sources:
        s = screening_source(raw["model_configuration"], raw["rankings"], sensitivity=raw["sensitivity"],
                             responses=raw["responses"], provenance=raw["provenance"], factor_notes=raw["factor_notes"])
        c = s["model_configuration"]; context = _context(c)
        comparisons.append(_comparison(c, s["sensitivity"], s["responses"]))
        identity = content_hash(context)
        if identity in identities:
            raise ValueError("Duplicate method/geometry/realization source; do not count one realization twice.")
        identities.add(identity)
        bounds = {f["name"]: f["bounds"] for f in _factors(c)}
        frame = pd.DataFrame(s["rankings"])
        rank = frame.groupby("response", sort=False).mu_star.rank(method="min", ascending=False).astype(int)
        maxima = frame.groupby("response", sort=False).mu_star.transform("max")
        for i, r in enumerate(s["rankings"]):
            star = r["mu_star"]; name = r["parameter"]
            metadata = _metadata(c, name)
            metadata.update(validity_notes="No independent validity conclusion supplied.",
                            identifiability_notes="Identifiability requires scientific review.")
            metadata.update(s["factor_notes"].get(name, {}))
            metadata["method_applicability"] = json.dumps(metadata["method_applicability"])
            rows.append(dict(experiment_id=c["experiment_id"], method=context["method"],
                geometry_condition=json.dumps(context["geometry_condition"], sort_keys=True),
                realization=json.dumps(context["realization"], sort_keys=True),
                response=r["response"], primary_response=r["response"] == "interface_match", factor=name,
                **metadata, lower_bound=bounds[name][0], upper_bound=bounds[name][1],
                distribution="uniform in design space; discrete-uniform physical integer mapping where applicable",
                mu=r["mu"], mu_star=star, sigma=r["morris_sigma"], mu_star_conf=r["mu_star_conf"],
                rank=int(rank.iloc[i]), relative_mu_star=star/float(maxima.iloc[i]) if maxima.iloc[i] else 0.,
                sigma_over_mu_star=r["morris_sigma"]/star if star else None,
                abs_mu_over_mu_star=abs(r["mu"])/star if star else None,
                confidence_half_width_over_mu_star=r["mu_star_conf"]/star if star else None,
                confidence_level=s["sensitivity"]["analysis"]["conf_level"]))
    if any(content_hash(c) != content_hash(comparisons[0]) for c in comparisons[1:]):
        raise ValueError("Unmatched factor bounds/order, methods/conditions, fixed settings, responses or Morris settings; report these studies separately.")
    return pd.DataFrame(rows)


def _factor_summary(frame):
    rows = _records(frame)
    across_response = []
    for response, subset in frame.groupby("response", sort=False):
        across_response.append(dict(response=response, best_rank=int(subset["rank"].min()),
            worst_rank=int(subset["rank"].max()), mu_star_min=float(subset.mu_star.min()),
            mu_star_max=float(subset.mu_star.max()), confidence_half_width_min=float(subset.mu_star_conf.min()),
            confidence_half_width_max=float(subset.mu_star_conf.max()),
            signed_mu_values=[float(v) for v in subset.mu],
            relative_mu_star_values=[float(v) for v in subset.relative_mu_star]))
    realization = []
    for (geometry, response), subset in frame.groupby(["geometry_condition", "response"], sort=False):
        signs = sorted(set(int(np.sign(v)) for v in subset.mu))
        n = len(subset)
        variation = subset["rank"].nunique() > 1 or len(signs) > 1
        realization.append(dict(geometry_condition=json.loads(geometry), response=response, realizations=n,
            rank_min=int(subset["rank"].min()), rank_max=int(subset["rank"].max()),
            mu_star_min=float(subset.mu_star.min()), mu_star_max=float(subset.mu_star.max()),
            mu_star_sample_std=float(subset.mu_star.std(ddof=1)) if n > 1 else None,
            signed_mu_signs=signs, sign_variation=len(signs) > 1,
            rank_or_sign_variation=bool(variation),
            stability="not assessed: one realization" if n == 1 else
                      ("observed rank/sign instability" if variation else "observed rank/sign stable; not proof of convergence")))
    response_ranks = [set(group["rank"]) for _, group in frame.groupby("response", sort=False)]
    condition_variation = False
    for _, subset in frame.groupby("response", sort=False):
        profiles = [set(g["rank"]) for _, g in subset.groupby("geometry_condition", sort=False)]
        condition_variation |= any(profile != profiles[0] for profile in profiles[1:])
    return dict(best_rank=int(frame["rank"].min()), worst_rank=int(frame["rank"].max()),
                median_rank=float(frame["rank"].median()),
                response_disagreement=bool(any(g["rank"].nunique() > 1 for _, g in
                    frame.groupby(["geometry_condition", "realization"], sort=False))),
                response_rank_profiles=[sorted(r) for r in response_ranks],
                responses_with_top_rank=int(frame.loc[frame["rank"] == 1, "response"].nunique()),
                number_of_responses_influential=None,
                influential_definition="Not defined: no scientific influence threshold approved. Top rank is reported separately.",
                exact_zero_statistics_all_rows=bool((frame[["mu", "mu_star", "sigma", "mu_star_conf"]] == 0).all().all()),
                by_response=across_response, realization_evidence=realization,
                condition_rank_variation=bool(condition_variation),
                evidence_rows=rows)


def build_selection(sources, decision_manifest=None):
    evidence = screening_evidence(sources)
    source_hashes = [content_hash(s) for s in sources]
    parents = [dict(experiment_id=s["model_configuration"]["experiment_id"],
                    model_configuration_sha256=content_hash(s["model_configuration"]),
                    source_sha256=h, context=_context(s["model_configuration"]), provenance=s["provenance"])
               for s, h in zip(sources, source_hashes)]
    report = dict(artifact_type="morris_to_sobol_selection", policy="explicit_review_v1",
                  evidence_sha256=content_hash(_records(evidence)), sources_sha256=content_hash(source_hashes),
                  parents=parents, primary_response="interface_match", conditional_interpretation=CONDITIONAL_NOTICE,
                  confidence_note="mu_star_conf is a bootstrap confidence half-width, not a p-value; it does not capture realization uncertainty.",
                  relative_importance_note="Normalized within each response (maximum=1); NOT variance explained.",
                  approved=False, factors=[], not_screened=[])
    for name, subset in evidence.groupby("factor", sort=False):
        summary = _factor_summary(subset)
        reason = "No universal cutoff: numerical evidence and scientific relevance require an explicit decision."
        if summary["exact_zero_statistics_all_rows"]:
            reason += " All supplied statistics are exactly zero; a possible null factor, not proof outside these designs."
        report["factors"].append(dict(factor=name, provisional_status="REVIEW", provisional_reason=reason,
                                      final_status="REVIEW", reason="Awaiting scientific review.", overridden=False, summary=summary))
    for s in sources:
        c = s["model_configuration"]
        fixed = c["fixed"] if c["schema_version"] == 2 else {p["name"]: p["value"] for p in c["parameters"] if not p["active"]}
        report["not_screened"].append(dict(experiment_id=c["experiment_id"], final_status="NOT SCREENED / CONDITION",
            experimental_conditions=_context(c), fixed_parameters=fixed,
            reason="Conditions, replication controls and fixed inputs are not screened scalar factors; no sensitivity conclusion is available."))
    if decision_manifest is not None:
        required = {"evidence_sha256", "sources_sha256", "approved_by", "reason", "decisions"}
        if not isinstance(decision_manifest, dict) or set(decision_manifest) != required:
            raise ValueError(f"Decision manifest requires exactly {sorted(required)}.")
        for field in ("evidence_sha256", "sources_sha256"):
            if decision_manifest[field] != report[field]:
                raise ValueError("Decision manifest is stale or belongs to different evidence/sources.")
        _text(decision_manifest["approved_by"], "approved_by"); _text(decision_manifest["reason"], "reason")
        decisions = decision_manifest["decisions"]
        if not isinstance(decisions, dict) or set(decisions) != {r["factor"] for r in report["factors"]}:
            raise ValueError("Provide exactly one decision for every screened factor.")
        factors = {f["name"]: f for f in _factors(sources[0]["model_configuration"])}
        for row in report["factors"]:
            d = decisions[row["factor"]]
            if not isinstance(d, dict) or d.get("final_status") not in STATUSES:
                raise ValueError("Supported factor decisions are RETAIN, REVIEW and EXCLUDE.")
            required = {"final_status", "reason"} | ({"fixed_value"} if d["final_status"] == "EXCLUDE" else set())
            if set(d) != required:
                raise ValueError("EXCLUDE requires an explicit fixed_value; other statuses must not supply one.")
            _text(d["reason"], "factor decision reason")
            if d["final_status"] == "EXCLUDE":
                _validate_fixed(sources[0]["model_configuration"], factors[row["factor"]], d["fixed_value"])
            row.update(deepcopy(d), overridden=d["final_status"] != row["provisional_status"])
        report.update(approved=True, decision_manifest=deepcopy(decision_manifest), decision_manifest_sha256=content_hash(decision_manifest))
    report["ready_for_reduced_sobol"] = bool(report["approved"] and any(r["final_status"] == "RETAIN" for r in report["factors"])
                                             and not any(r["final_status"] == "REVIEW" for r in report["factors"]))
    return report


def _validate_fixed(config, factor, value):
    name = factor["name"]
    if config.get("purpose") == "expanded_morris_design":
        from thesis_AHS.morris_campaign_parameters import PARAMETERS as CAMPAIGN_PARAMETERS, LOCATION_MAPPING
        CAMPAIGN_PARAMETERS[name].definition.validate(value)
        if name == "n_locations" and value not in LOCATION_MAPPING["physical_levels"]:
            raise ValueError("An excluded ordinal location count must be a declared physical state.")
    elif config["schema_version"] == 2:
        REGISTRY[name].validate(value)
    else:
        PARAMETERS[name].validate_value(value)
    if not factor["bounds"][0] <= value <= factor["bounds"][1]:
        raise ValueError(f"Excluded factor {name} fixed value must remain within the screened physical/input bounds.")


def selection_markdown(report):
    lines = ["# Morris-to-Sobol factor review", "", CONDITIONAL_NOTICE, "",
             "Interface match is primary; the other geological responses remain visible separately.",
             report["confidence_note"], report["relative_importance_note"], "",
             "No universal numerical cutoff or combined response score is used.",
             "All screened factors start in REVIEW. Exact zeros, low rank, small signed mu or wide uncertainty do not automatically exclude factors.", "",
             f"Approved: {report['approved']}; ready for reduced Sobol: {report['ready_for_reduced_sobol']}",
             f"Evidence SHA256: `{report['evidence_sha256']}`", f"Sources SHA256: `{report['sources_sha256']}`", "",
             "| Factor | Provisional | Final | Override | Reason | Rank best/median/worst |", "|---|---|---|---|---|---|"]
    for r in report["factors"]:
        s = r["summary"]
        reason = r["reason"].replace("|", "/").replace("\n", " ")
        if "fixed_value" in r:
            reason += f" Fixed input/physical parameter value: {r['fixed_value']}."
        lines.append(f"| {r['factor']} | {r['provisional_status']} | {r['final_status']} | {r['overridden']} | {reason} | {s['best_rank']}/{s['median_rank']}/{s['worst_rank']} |")
    for r in report["factors"]:
        lines += ["", f"## {r['factor']}", "", r["provisional_reason"],
                  f"Response disagreement: {r['summary']['response_disagreement']}; responses with rank 1: {r['summary']['responses_with_top_rank']}."]
        for s in r["summary"]["by_response"]:
            lines.append(f"- {s['response']}: rank {s['best_rank']}..{s['worst_rank']}; mu_star {s['mu_star_min']}..{s['mu_star_max']}; bootstrap half-width {s['confidence_half_width_min']}..{s['confidence_half_width_max']}.")
        lines.append("Realization evidence (stratified by geometry and response; separate from bootstrap uncertainty):")
        for s in r["summary"]["realization_evidence"]:
            lines.append(f"- {s['response']} / {json.dumps(s['geometry_condition'], sort_keys=True)}: n={s['realizations']}; rank {s['rank_min']}..{s['rank_max']}; mu_star {s['mu_star_min']}..{s['mu_star_max']}; signs={s['signed_mu_signs']}; {s['stability']}.")
    lines += ["", "## Not screened / conditions", ""]
    for r in report["not_screened"]:
        lines += [f"- {r['experiment_id']}: {json.dumps(r, sort_keys=True)}"]
    if report["approved"]:
        lines += ["", "## Explicit review provenance", "", json.dumps(report["decision_manifest"], indent=2)]
    return "\n".join(lines)+"\n"


def write_selection(sources, output_directory, decision_manifest=None):
    """Write new output only. Never use an historical experiment as a destination."""
    report = build_selection(sources, decision_manifest)
    directory = Path(output_directory)
    directory.mkdir(parents=True, exist_ok=False)
    analysis = directory / "analysis"
    atomic_write(analysis / "screening_evidence.csv", csv_bytes(_records(screening_evidence(sources))))
    atomic_write(analysis / "sobol_selection.json", json_bytes(report))
    atomic_write(analysis / "sobol_selection.md", selection_markdown(report).encode())
    return report


def reduced_sobol_configuration(parent_source, selection, *, experiment_id, settings):
    """Return a portable configuration envelope, not a prepared experiment.

    Schema-v1 model_configuration is a normal validated Sobol configuration;
    schema-v2 retains its validated model definition with separate SA metadata.
    Its production runner intentionally remains disabled until integration.
    """
    if parent_source["model_configuration"].get("purpose") == "expanded_morris_design":
        raise ValueError("Expanded campaign evidence/decisions are supported; a reduced Sobol campaign requires a separately approved design-space/ordinal distribution. Do not project or silently reuse the Morris lattice.")
    _text(experiment_id, "new experiment_id")
    _validate_sensitivity(settings)
    if settings["method"] != "sobol":
        raise ValueError("Reduced design settings must be Sobol.")
    # Bind the approved decisions to the selected parent and evidence provenance.
    if not selection.get("ready_for_reduced_sobol"):
        raise ValueError("Approved, resolved factor decisions are required; REVIEW cannot be silently fixed or omitted.")
    parent = next((p for p in selection["parents"] if p["source_sha256"] == content_hash(parent_source)), None)
    if parent is None:
        raise ValueError("Parent source is not included in the approved selection.")
    if (content_hash([p["source_sha256"] for p in selection["parents"]]) != selection["sources_sha256"]
            or parent["model_configuration_sha256"] != content_hash(parent_source["model_configuration"])):
        raise ValueError("Parent source provenance is inconsistent.")
    c = deepcopy(parent_source["model_configuration"])
    if experiment_id in {p["experiment_id"] for p in selection["parents"]}:
        raise ValueError("Reduced Sobol experiment needs a distinct new identity.")
    decisions = {r["factor"]: r for r in selection["factors"]}
    if set(decisions) != {f["name"] for f in _factors(c)}:
        raise ValueError("Selection factor set differs from parent.")
    manifest = selection.get("decision_manifest", {})
    if not selection.get("approved") or selection.get("decision_manifest_sha256") != content_hash(manifest):
        raise ValueError("Selection approval provenance is inconsistent.")
    if manifest.get("evidence_sha256") != selection["evidence_sha256"] or manifest.get("sources_sha256") != selection["sources_sha256"]:
        raise ValueError("Selection evidence provenance is inconsistent.")
    for name, r in decisions.items():
        expected = {key: r[key] for key in ("final_status", "reason", "fixed_value") if key in r}
        if manifest.get("decisions", {}).get(name) != expected or r["final_status"] not in {"RETAIN", "EXCLUDE"}:
            raise ValueError("Selection final decisions differ from its approved manifest.")
    c["experiment_id"] = experiment_id
    excluded = {name: r["fixed_value"] for name, r in decisions.items() if r["final_status"] == "EXCLUDE"}
    for f in _factors(parent_source["model_configuration"]):
        if f["name"] in excluded:
            _validate_fixed(c, f, excluded[f["name"]])
    if c["schema_version"] == 2:
        c["factors"] = [f for f in c["factors"] if decisions[f["name"]]["final_status"] == "RETAIN"]
        c["fixed"].update(excluded)
        problem = scalar_problem(c["factors"])
    else:
        # Rebuild in original order, including historically fixed settings.
        c["parameters"] = [({"name": p["name"], "active": False, "value": excluded[p["name"]]} if p["name"] in excluded else deepcopy(p))
                           for p in parent_source["model_configuration"]["parameters"]]
        c["sensitivity"] = deepcopy(settings)
        c["output"] = {**c["output"], "directory": f"../results/pipeline/{experiment_id}", "case_plot_run_ids": []}
        problem = build_salib_problem(c["parameters"])
    c = validate_configuration(c)
    if not problem["num_vars"]:
        raise ValueError("At least one retained factor is needed.")
    return dict(artifact_type="reduced_sobol_configuration", artifact_schema_version=1,
                experiment_id=experiment_id, model_configuration=c, sensitivity=deepcopy(settings), problem=problem,
                parent_screening_source=deepcopy(parent_source),
                distributions={name: "uniform in design space" for name in problem["names"]},
                excluded_fixed_values=excluded, conditional_interpretation=CONDITIONAL_NOTICE,
                production_prepared=False, schema_v2_execution_enabled=False,
                lineage={"parent_morris": parent, "selection_sha256": content_hash(selection),
                         "decision_manifest_sha256": selection["decision_manifest_sha256"]})


def generate_reduced_design(configuration):
    """Fresh SALib design; never project/delete columns from a Morris/Sobol design."""
    from thesis_AHS.sobol_design import generate_sobol_samples
    c = validate_configuration(configuration["model_configuration"])
    problem = scalar_problem(c["factors"]) if c["schema_version"] == 2 else build_salib_problem(c["parameters"])
    if problem != configuration["problem"]:
        raise ValueError("Reduced problem disagrees with its model configuration.")
    settings = configuration["sensitivity"]
    _validate_sensitivity(settings)
    if settings["method"] != "sobol" or configuration["conditional_interpretation"] != CONDITIONAL_NOTICE:
        raise ValueError("Invalid reduced Sobol configuration.")
    if c["experiment_id"] != configuration["experiment_id"] or (c["schema_version"] == 1 and c["sensitivity"] != settings):
        raise ValueError("Reduced configuration identity or settings are inconsistent.")
    X = generate_sobol_samples(problem, settings)
    rows, resolved = [], []
    for run_id, sample in enumerate(X, 1):
        values = dict(zip(problem["names"], map(float, sample)))
        rows.append({"run": run_id, **values})
        if c["schema_version"] == 2:
            # Validate each physical integer mapping, retaining repeated rows.
            from thesis_AHS.configuration_v2 import resolve_sampling_configuration
            physical = resolve_sampling_configuration(c, values)["physical_values"]
        else:
            physical = resolve_parameters(c["parameters"], values)
        resolved.append({"run": run_id, "design_values": values, "physical_values": physical})
    return rows, resolved


def write_reduced_design(configuration, selection, output_directory):
    if configuration["lineage"]["selection_sha256"] != content_hash(selection):
        raise ValueError("Selection artifact hash does not match the reduced configuration.")
    expected = reduced_sobol_configuration(configuration["parent_screening_source"], selection,
        experiment_id=configuration["experiment_id"], settings=configuration["sensitivity"])
    if expected != configuration:
        raise ValueError("Reduced configuration differs from the approved parent/selection mapping.")
    rows, resolved = generate_reduced_design(configuration)
    path = Path(output_directory)
    path.mkdir(parents=True, exist_ok=False)
    atomic_write(path / "configuration.json", json_bytes(configuration))
    atomic_write(path / "selection.json", json_bytes(selection))
    atomic_write(path / "design.csv", csv_bytes(rows))
    atomic_write(path / "resolved_design.json", json_bytes(resolved))
    atomic_write(path / "manifest.json", json_bytes({"artifact_type": "reduced_sobol_design_preview",
        "configuration_sha256": sha256((path/"configuration.json").read_bytes()),
        "selection_sha256": content_hash(selection), "design_sha256": sha256((path/"design.csv").read_bytes()),
        "resolved_design_sha256": sha256((path/"resolved_design.json").read_bytes()),
        "expected_rows": len(rows), "geological_evaluations": 0, "conditional_interpretation": CONDITIONAL_NOTICE,
        "note": "Fresh design preview, not a prepared production experiment. No worker or scheduler is invoked."}))
    return path
