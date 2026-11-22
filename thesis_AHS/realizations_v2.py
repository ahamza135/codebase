"""Supervisor-review realizations, opt-in only; all Phase A/B/C APIs stay intact."""

from copy import deepcopy
from dataclasses import dataclass
import math
import numpy as np
from scipy.spatial import cKDTree

from thesis_AHS.ground_truth.configurable_fold import ConfigurableFold
from thesis_AHS.sampling_design import SamplingDesign, generate_sampling_design
from thesis_AHS.sampling_observations import generate_observations


STREAM_IDS = {"coverage_position":401, "fold_phase":503}


def realization(replication):
    if set(replication) != {"master_seed","replicate_id"}:
        raise ValueError("Explicit master seed and replicate ID required.")
    if any(type(v) is not int or v < 0 for v in replication.values()):
        raise ValueError("Nonnegative integer seed and replicate ID required.")
    def rng(name):
        return np.random.Generator(np.random.PCG64(np.random.SeedSequence([
            replication["master_seed"],replication["replicate_id"],STREAM_IDS[name]])))
    offsets = rng("coverage_position").random(2)
    return {**replication,"stream_policy":"independent_seedsequence_v2",
            "coverage_offset_u_x":float(offsets[0]),"coverage_offset_u_y":float(offsets[1]),
            "fold_phase_fraction":float(rng("fold_phase").random())}


@dataclass(frozen=True)
class RealizedFold(ConfigurableFold):
    fold_phase_fraction: float = 0.

    def __post_init__(self):
        if not math.isfinite(self.fold_phase_fraction) or not 0 <= self.fold_phase_fraction < 1:
            raise ValueError("Phase fraction must lie in [0,1).")
        super().__post_init__()

    def _normal_coordinate(self, x, y):
        # Only the sinusoidal coordinate shifts: the regional plane/origin do not.
        return super()._normal_coordinate(x,y)+self.wavelength*self.fold_phase_fraction

    @property
    def physical_values(self):
        return {**super().physical_values,"fold_phase_fraction":self.fold_phase_fraction,
                "fold_phase_radians":2*math.pi*self.fold_phase_fraction}


def sample_realized(case, *, unit_cache=None):
    """Return the same arrangement sequence with a translated support window."""
    if type(case["sampling"]["candidate_count"]) is not int or case["sampling"]["candidate_count"] != 64:
        raise ValueError("The entire v2 campaign fixes candidate_count K=64.")
    latent = realization(case["replication"])
    cache = unit_cache if unit_cache is not None else {}
    key = (case["fixed"]["n_locations"],case["fixed"]["arrangement_beta"],
           case["replication"]["master_seed"],case["replication"]["replicate_id"])
    # Keep the original algorithm/RNG byte-for-byte; only its normalized sites
    # are cached. Coverage, geometry and interpolation do not alter the sequence.
    if key not in cache: cache[key] = generate_sampling_design(case).unit_xy.copy()
    sites = cache[key]
    xmin,xmax,ymin,ymax = case["sampling"]["domain"]
    shrink = math.sqrt(case["fixed"]["coverage"])
    width,height = (xmax-xmin)*shrink,(ymax-ymin)*shrink
    dx,dy = ((xmax-xmin)-width)*latent["coverage_offset_u_x"],((ymax-ymin)-height)*latent["coverage_offset_u_y"]
    left,bottom = xmin+dx,ymin+dy
    window = (left,left+width,bottom,bottom+height)
    from thesis_AHS.configuration_v2 import resolve_sampling_configuration
    resolved = resolve_sampling_configuration(case)
    metadata = {"candidate_count":64,"coverage_offset_u_x":latent["coverage_offset_u_x"],
                "coverage_offset_u_y":latent["coverage_offset_u_y"],"coverage_offset_x":dx,"coverage_offset_y":dy,
                "support_window":list(window),"nominal_coverage":case["fixed"]["coverage"]}
    resolved.update(realization=latent,resolved_sampling=metadata)
    xy = np.column_stack((left+sites[:,0]*width,bottom+sites[:,1]*height))
    design = SamplingDesign(xy=xy,unit_xy=sites,support_window=window,resolved=resolved)
    from thesis_AHS.parameter_registry import GEOMETRY_PARAMETERS
    geometry = RealizedFold(**{k:case["fixed"][k] for k in GEOMETRY_PARAMETERS},
        **case["geometry"]["settings"],domain=case["geometry"]["domain"],fold_phase_fraction=latent["fold_phase_fraction"])
    resolved["geometry"] = {**resolved["geometry"],"physical_values":geometry.physical_values,
                            "domain_validation":geometry.domain_diagnostics(),"realization":latent}
    obs = generate_observations(design,geometry.interfaces)
    if obs.observed_ordering_violations or not np.all((obs.z_observed >= geometry.domain[4]) & (obs.z_observed <= geometry.domain[5])):
        raise ValueError("Realized observations cross interfaces or leave the model domain; no rows may be dropped.")
    return geometry,design,obs


def observation_identity(observations):
    from thesis_AHS.morris_campaign import content_hash
    return content_hash({k:getattr(observations,k).tolist() for k in
        ("site_ids","interface","xy","z_true","z_error","z_observed","complete_mask")})


def mean_spacing(design, observations):
    """Physical XYZ, before candidate anisotropy; also report unique-site XY."""
    xyz = np.column_stack((observations.xy,observations.z_observed))
    nearest = cKDTree(xyz).query(xyz,k=2)[0][:,1]
    xy_nn = cKDTree(design.xy).query(design.xy,k=2)[0][:,1]
    scale = max(np.ptp(xyz,axis=0).max(),1.)
    if not np.isfinite(nearest).all() or nearest.min() <= 1e-12*scale:
        raise ValueError("Coincident/nearly coincident structural observations; spacing is ill-conditioned.")
    return {"realized_mean_data_spacing":float(nearest.mean()),"min_observation_spacing":float(nearest.min()),
            "mean_unique_xy_spacing":float(xy_nn.mean()),"spacing_definition":"mean nearest-neighbour physical XYZ structural observations, before anisotropy"}
