"""Exact-count nested XY designs for new schema-v2 sampling definitions only."""

from dataclasses import dataclass

import numpy as np

from thesis_AHS.configuration_v2 import resolve_sampling_configuration


# Stable literal identifiers; never use Python's randomized hash().
STREAM_IDS = {"arrangement": 101, "completeness": 211, "vertical_noise": 307}


def random_stream(replication, stream):
    from thesis_AHS.parameter_registry import REGISTRY
    for name in ("master_seed", "replicate_id"):
        REGISTRY[name].validate(replication[name])
    if stream not in STREAM_IDS:
        raise ValueError(f"Unknown stochastic stream {stream!r}.")
    sequence = np.random.SeedSequence([
        replication["master_seed"], replication["replicate_id"], STREAM_IDS[stream],
    ])
    return np.random.Generator(np.random.PCG64(sequence))


@dataclass(frozen=True)
class SamplingDesign:
    xy: np.ndarray
    unit_xy: np.ndarray
    support_window: tuple
    resolved: dict


def generate_sampling_design(configuration, design_values=None):
    resolved = resolve_sampling_configuration(configuration, design_values)
    inputs = resolved["physical_values"]
    n = inputs["n_locations"]
    beta = inputs["arrangement_beta"]
    candidate_count = resolved["sampling"]["candidate_count"]
    rng = random_stream(resolved["replication"], "arrangement")
    sites = np.empty((n, 2), dtype=float)
    sites[0] = rng.random(2)
    for i in range(1, n):
        # Draw count per step is independent of the final target n.
        for attempt in range(100):
            candidates = rng.random((candidate_count, 2))
            distances = np.sqrt(np.min(np.sum(
                (candidates[:, None, :] - sites[None, :i, :]) ** 2, axis=2,
            ), axis=1))
            allowed = distances > 0
            if np.any(allowed):
                break
        else:
            raise ValueError("Could not produce a unique candidate site.")
        # log weights are centered BEFORE multiplication to avoid exp overflow.
        scaled_distance = distances * np.sqrt(i)
        center = np.max(scaled_distance[allowed]) if beta >= 0 else np.min(scaled_distance[allowed])
        with np.errstate(over="ignore", under="ignore"):
            log_weights = beta * (scaled_distance - center)
            weights = np.where(allowed, np.exp(log_weights), 0.0)
        eligible = np.flatnonzero(weights > 0)
        cumulative = np.cumsum(weights[eligible] / np.sum(weights[eligible]))
        cumulative[-1] = 1.0
        index = int(np.searchsorted(cumulative, rng.random(), side="right"))
        sites[i] = candidates[eligible[index]]
    xmin, xmax, ymin, ymax = resolved["sampling"]["domain"]
    shrink = np.sqrt(inputs["coverage"])
    width, height = (xmax - xmin) * shrink, (ymax - ymin) * shrink
    left, bottom = xmin + ((xmax - xmin) - width) / 2, ymin + ((ymax - ymin) - height) / 2
    window = (left, left + width, bottom, bottom + height)
    xy = np.column_stack((left + sites[:, 0] * width, bottom + sites[:, 1] * height))
    if width <= 0 or height <= 0 or len(np.unique(xy, axis=0)) != n:
        raise ValueError("Support window is too small to retain unique floating-point XY locations.")
    return SamplingDesign(xy=xy, unit_xy=sites, support_window=window, resolved=resolved)
