"""Load and validate experiment definitions without importing the scientific engine.

These configurations are preparation inputs only; legacy scripts do not read them
yet. Relative output paths are resolved against the configuration file directory
by ``resolve_output_directory``. No directories are created by this module.
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import json
import math
from numbers import Real
from pathlib import Path

from thesis_AHS.parameters import PARAMETERS, validate_parameters


SCENARIO_NAMES = frozenset({"flat", "gentle_fold", "tight_fold"})
RBF_KERNELS = frozenset({
    "linear", "thin_plate_spline", "cubic", "quintic", "multiquadric",
    "inverse_multiquadric", "inverse_quadratic", "gaussian",
})
RESPONSE_COLUMNS = {
    "interface_match": "quality_mean_percent",
    "lithology_match": "lithology_match_percent",
    "mean_rmse": "mean_rmse",
    "mean_mae": "mean_mae",
}


def _keys(value, required, optional=(), *, label):
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object.")
    missing = set(required) - set(value)
    unknown = set(value) - set(required) - set(optional)
    if missing or unknown:
        raise ValueError(f"{label}: missing keys {sorted(missing)}; unknown keys {sorted(unknown)}.")


def _number(value, *, label, minimum=None, inclusive=True):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number.")
    if minimum is not None and (value < minimum if inclusive else value <= minimum):
        raise ValueError(f"{label} is below its permitted minimum.")


def _integer(value, *, label, minimum):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}.")


def _choice(value, choices, *, label):
    if not isinstance(value, str) or value not in choices:
        raise ValueError(f"Unsupported {label}: {value!r}")


def _boolean(value, *, label):
    if type(value) is not bool:
        raise ValueError(f"{label} must be a boolean.")


def expected_evaluations(configuration):
    """Count complete design rows without importing a numerical backend."""
    if configuration.get("experiment_type") == "optimization":
        from thesis_AHS.optimization_design import optimization_points
        return len(optimization_points(configuration))
    settings = configuration["sensitivity"]
    dimensions = sum(item["active"] for item in configuration["parameters"])
    if settings["method"] == "morris":
        return settings["trajectories"] * (dimensions + 1)
    if settings["method"] == "sobol":
        block_size = 2 * dimensions + 2 if settings["calc_second_order"] else dimensions + 2
        return settings["base_sample_size"] * block_size
    raise ValueError(f"Unsupported sensitivity method: {settings['method']!r}")


def validate_configuration(configuration: Mapping) -> dict:
    """Return an independent validated copy; scientific settings have no defaults."""
    if (isinstance(configuration, Mapping)
            and type(configuration.get("schema_version")) is int
            and configuration["schema_version"] == 2):
        from thesis_AHS.configuration_v2 import validate_configuration_v2
        return validate_configuration_v2(configuration)
    optimization = configuration.get("experiment_type") == "optimization"
    required = {
        "schema_version", "experiment_id", "scenario", "interpolation", "sampling",
        "parameters", "sensitivity", "grid", "evaluation", "execution", "output",
    }
    if optimization:
        required = (required - {"sensitivity"}) | {"experiment_type", "optimization"}
    _keys(configuration, required, label="configuration")
    config = deepcopy(dict(configuration))
    if type(config["schema_version"]) is not int or config["schema_version"] != 1:
        raise ValueError("Only schema_version 1 is supported.")
    if not isinstance(config["experiment_id"], str) or not config["experiment_id"].strip():
        raise ValueError("experiment_id must be a nonempty string.")
    _choice(config["scenario"], SCENARIO_NAMES, label="scenario")

    interpolation = config["interpolation"]
    _keys(interpolation, {"method", "settings"}, label="interpolation")
    _choice(interpolation["method"], {"rbf"}, label="interpolation method")
    settings = interpolation["settings"]
    _keys(settings, {"kernel", "epsilon", "neighbors"}, label="interpolation.settings")
    _choice(settings["kernel"], RBF_KERNELS, label="RBF kernel")
    if settings["epsilon"] is not None:
        _number(settings["epsilon"], label="epsilon", minimum=0, inclusive=False)
    elif settings["kernel"] not in {"linear", "thin_plate_spline", "cubic", "quintic"}:
        raise ValueError("The selected RBF kernel requires an explicit positive epsilon.")
    if settings["neighbors"] is not None:
        _integer(settings["neighbors"], label="neighbors", minimum=1)

    sampling = config["sampling"]
    _keys(sampling, {"strategy", "seed"}, label="sampling")
    _choice(sampling["strategy"], {"perturbed_regular_grid"}, label="sampling strategy")
    _integer(sampling["seed"], label="sampling.seed", minimum=0)
    config["parameters"] = validate_parameters(
        config["parameters"], interpolation_method=interpolation["method"]
    )
    missing_parameters = set(PARAMETERS) - {item["name"] for item in config["parameters"]}
    if missing_parameters:
        raise ValueError(f"Declare active bounds or a fixed value for {sorted(missing_parameters)}.")

    if optimization:
        from thesis_AHS.optimization_design import validate_optimization
        validate_optimization(config)
    else:
        _validate_sensitivity(config["sensitivity"])

    _validate_common_settings(config)
    return config


def _validate_sensitivity(sensitivity):
    if not isinstance(sensitivity, Mapping):
        raise ValueError("sensitivity must be an object.")
    _choice(sensitivity.get("method"), {"morris", "sobol"}, label="sensitivity method")
    if sensitivity["method"] == "morris":
        _keys(sensitivity, {"method", "trajectories", "levels", "design_seed", "optimal_trajectories", "analysis"}, label="sensitivity")
        _integer(sensitivity["trajectories"], label="trajectories", minimum=2)
        _integer(sensitivity["levels"], label="levels", minimum=4)
        if sensitivity["levels"] % 2:
            raise ValueError("Morris levels must be even.")
        if sensitivity["optimal_trajectories"] is not None:
            raise ValueError("Trajectory optimization is not supported in this phase; use null.")
    else:
        _keys(sensitivity, {"method", "base_sample_size", "calc_second_order", "scramble", "design_seed", "analysis"}, label="sensitivity")
        _integer(sensitivity["base_sample_size"], label="base_sample_size", minimum=2)
        size = sensitivity["base_sample_size"]
        if size & (size - 1):
            raise ValueError("Sobol base_sample_size must be a power of two.")
        _boolean(sensitivity["calc_second_order"], label="calc_second_order")
        _boolean(sensitivity["scramble"], label="scramble")
    _integer(sensitivity["design_seed"], label="design_seed", minimum=0)
    analysis = sensitivity["analysis"]
    analysis_keys = {"seed", "num_resamples", "conf_level"}
    if sensitivity["method"] == "morris":
        analysis_keys.add("scaled")
    _keys(analysis, analysis_keys, label="sensitivity.analysis")
    _integer(analysis["seed"], label="analysis.seed", minimum=0)
    _integer(analysis["num_resamples"], label="num_resamples", minimum=2)
    _number(analysis["conf_level"], label="conf_level", minimum=0, inclusive=False)
    if analysis["conf_level"] >= 1:
        raise ValueError("conf_level must be less than 1.")
    if sensitivity["method"] == "morris":
        _boolean(analysis["scaled"], label="scaled")


def _validate_common_settings(config):
    grid = config["grid"]
    _keys(grid, {"extent", "resolution"}, label="grid")
    if not isinstance(grid["extent"], (list, tuple)) or len(grid["extent"]) != 6:
        raise ValueError("grid.extent must contain six coordinates.")
    for coordinate in grid["extent"]:
        _number(coordinate, label="grid.extent coordinate")
    if any(grid["extent"][index] >= grid["extent"][index + 1] for index in (0, 2, 4)):
        raise ValueError("Each grid extent minimum must be less than its maximum.")
    if not isinstance(grid["resolution"], (list, tuple)) or len(grid["resolution"]) != 3:
        raise ValueError("grid.resolution must contain three positive integers.")
    for resolution in grid["resolution"]:
        _integer(resolution, label="grid.resolution", minimum=1)

    evaluation = config["evaluation"]
    _keys(evaluation, {"interface_tolerance", "primary_response", "responses"}, label="evaluation")
    _number(evaluation["interface_tolerance"], label="interface_tolerance", minimum=0)
    responses = evaluation["responses"]
    if not isinstance(responses, list) or not responses:
        raise ValueError("evaluation.responses must be a nonempty list.")
    for response in responses:
        _choice(response, RESPONSE_COLUMNS, label="response")
    if len(set(responses)) != len(responses):
        raise ValueError("evaluation.responses must not contain duplicates.")
    _choice(evaluation["primary_response"], responses, label="primary_response")

    execution = config["execution"]
    _keys(execution, {"mode", "resume"}, label="execution")
    _choice(execution["mode"], {"local", "hpc"}, label="execution mode")
    _boolean(execution["resume"], label="resume")
    output = config["output"]
    _keys(output, {"directory", "case_plot_run_ids", "summary_plots", "show_plots"}, label="output")
    if not isinstance(output["directory"], str) or not output["directory"].strip():
        raise ValueError("output.directory must be a nonempty path string.")
    ids = output["case_plot_run_ids"]
    if not isinstance(ids, list):
        raise ValueError("case_plot_run_ids must be a list.")
    run_count = expected_evaluations(config)
    for run_id in ids:
        _integer(run_id, label="case plot run ID", minimum=1)
        if run_id > run_count:
            raise ValueError("Case plot run ID exceeds the design size.")
    if len(set(ids)) != len(ids):
        raise ValueError("Case plot run IDs must be unique.")
    _boolean(output["summary_plots"], label="summary_plots")
    _boolean(output["show_plots"], label="show_plots")
    if execution["mode"] == "hpc" and output["show_plots"]:
        raise ValueError("HPC mode requires show_plots=false.")
    return config


def _unique_json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def load_configuration(path: str | Path) -> dict:
    """Read JSON and validate it without importing WBGeo or creating outputs."""
    with Path(path).open(encoding="utf-8-sig") as stream:
        config = json.load(stream, object_pairs_hook=_unique_json_object)
    return validate_configuration(config)


def resolve_output_directory(config: Mapping, configuration_path: str | Path) -> Path:
    """Resolve relative output paths against the configuration file's directory."""
    output = Path(config["output"]["directory"])
    if not output.is_absolute():
        output = Path(configuration_path).resolve().parent / output
    return output.resolve()
