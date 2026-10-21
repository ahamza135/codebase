"""Generate a saved design without running geological models or analysis."""

from copy import deepcopy

from thesis_AHS.parameters import build_salib_problem, resolve_parameters


def generate_design(configuration):
    """Return ordered rows; retain generated floats without rounding them."""
    problem = build_salib_problem(configuration["parameters"])
    settings = configuration["sensitivity"]
    if settings["method"] == "sobol":
        from thesis_AHS.sobol_design import generate_sobol_samples
        samples = generate_sobol_samples(problem, settings)
    else:
        samples = _morris_samples(problem, settings)
    rows = []
    for run_id, sample in enumerate(samples, start=1):
        active = dict(zip(problem["names"], map(float, sample)))
        design_values = {
            selection["name"]: active[selection["name"]] if selection["active"] else selection["value"]
            for selection in configuration["parameters"]
        }
        physical = resolve_parameters(configuration["parameters"], active)
        rows.append({
            "run": run_id, **design_values,
            **physical["interpolation"]["settings"], **physical["sampling"],
        })
    return problem, rows


def _morris_samples(problem, settings):
    import numpy as np
    from SALib.sample import morris

    # SALib 1.5.1 uses NumPy's global RNG and treats seed=0 as false. Set the
    # configured seed explicitly, and leave the caller's random state intact.
    state = np.random.get_state()
    try:
        np.random.seed(settings["design_seed"])
        samples = morris.sample(
            deepcopy(problem), N=settings["trajectories"],
            num_levels=settings["levels"], seed=settings["design_seed"],
            optimal_trajectories=settings["optimal_trajectories"],
        )
    finally:
        np.random.set_state(state)
    return samples
