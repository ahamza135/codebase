"""SALib Sobol sampling and validation of ordered Saltelli hybrid blocks."""

from copy import deepcopy

import numpy as np


def block_size(dimensions, calc_second_order):
    return 2 * dimensions + 2 if calc_second_order else dimensions + 2


def validate_sobol_blocks(problem, samples, base_sample_size, calc_second_order):
    """Check A, AB_j, [BA_j], B in every block, without estimating indices.

    Hybrids copy coordinates exactly; CSV float round trips retain these values.
    Equal A/B coordinates are allowed. Whole blocks must remain in their saved
    order, protected by the frozen design hash and contiguous run IDs.
    """
    dimensions = problem["num_vars"]
    size = block_size(dimensions, calc_second_order)
    samples = np.asarray(samples, dtype=float)
    if samples.shape != (base_sample_size * size, dimensions):
        raise ValueError("Sobol design has an incorrect shape or incomplete blocks.")
    bounds = np.asarray(problem["bounds"], dtype=float)
    if not np.isfinite(samples).all() or np.any(samples < bounds[:, 0]) or np.any(samples > bounds[:, 1]):
        raise ValueError("Sobol design contains nonfinite or out-of-bounds coordinates.")
    blocks = samples.reshape(base_sample_size, size, dimensions)
    a, b = blocks[:, 0], blocks[:, -1]
    for factor in range(dimensions):
        ab = a.copy()
        ab[:, factor] = b[:, factor]
        if not np.array_equal(blocks[:, 1 + factor], ab):
            raise ValueError(f"Invalid Sobol AB hybrid for factor {problem['names'][factor]}.")
        if calc_second_order:
            ba = b.copy()
            ba[:, factor] = a[:, factor]
            if not np.array_equal(blocks[:, 1 + dimensions + factor], ba):
                raise ValueError(f"Invalid Sobol BA hybrid for factor {problem['names'][factor]}.")


def generate_sobol_samples(problem, settings):
    """Use SALib 1.5.1's scrambled Sobol sampler; never skip base points."""
    from SALib.sample import sobol

    samples = sobol.sample(
        deepcopy(problem), settings["base_sample_size"],
        calc_second_order=settings["calc_second_order"],
        scramble=settings["scramble"], skip_values=0, seed=settings["design_seed"],
    )
    validate_sobol_blocks(problem, samples, settings["base_sample_size"], settings["calc_second_order"])
    return samples
