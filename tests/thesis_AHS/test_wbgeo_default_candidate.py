"""WBGeo's own defaults as an explicit candidate kind; stops before any fit."""
from copy import deepcopy

import numpy as np
import pytest

from case_block_support import no_native_fits
from thesis_AHS import interpolation_v2 as adapter
from thesis_AHS.execution import native_case_blocks as cases


class StoppedBeforeFit(Exception):
    pass


@pytest.fixture(autouse=True)
def guard():
    with no_native_fits() as guards:
        yield guards


def group_before_fit(monkeypatch, state, candidate):
    """Run the real model assembly and return the group that would be fitted."""
    from core.structural_modeling_components import general
    from thesis_AHS.interpolation import _get_group
    seen = []
    def stop(frame, **kwargs):
        seen.append(_get_group(frame)); raise StoppedBeforeFit
    monkeypatch.setattr(general, "compute_structural_model", stop)
    with pytest.raises(StoppedBeforeFit):
        adapter.run_interpolation_v2(candidate, adapter.observation_frame(state["observations"]),
                                     grid_extent=state["config"]["grid"]["extent"], grid_resolution=(5, 5, 5))
    return seen[0]


def default_state(condition, case, cache):
    config = cases.case_configuration(cases.condition_templates()[condition], case, condition)
    return cases.resolve_case_state(config, cases.design_values(config, case), "wbgeo_default", unit_cache=cache)


@pytest.mark.parametrize("condition", cases.DEFAULT_CONDITIONS)
def test_defaults_equal_the_groups_own_values_in_all_heldout_cases(condition, monkeypatch):
    cache = {}
    for case in cases.load_design()["heldout_cases"]:
        state = default_state(condition, case, cache); candidate = state["candidate"]
        group = group_before_fit(monkeypatch, state, candidate)
        assert group.get_interpolation_params().model_dump() == candidate["physical_values"]
        assert state["metadata"]["physical_values"] == candidate["physical_values"]
        # The matched reference stays the study reference and still passes the old adapter.
        assert "candidate_kind" not in state["reference"]
        adapter.native_backend_configuration(state["reference"])


def test_changed_defaults_are_refused(monkeypatch):
    from core.structural_modeling_components import general
    case = cases.load_design()["heldout_cases"][0]; state = default_state("ok_gaussian", case, {}); candidate = state["candidate"]
    monkeypatch.setattr(general, "compute_structural_model", lambda *a, **k: pytest.fail("must stop earlier"))
    for name in ("range", "nugget"):
        changed = deepcopy(candidate); changed["physical_values"][name] = float(np.nextafter(changed["physical_values"][name], np.inf))
        with pytest.raises(ValueError, match="own defaults"):
            adapter.native_backend_configuration(changed)
    for change in (lambda c: c.update(candidate_kind="other"), lambda c: c.update(extra=1),
                   lambda c: c["conditions"].update(variogram_model="exponential")):
        changed = deepcopy(candidate); change(changed)
        with pytest.raises(ValueError, match="Unknown candidate kind"):
            adapter.native_backend_configuration(changed)
    # Consistent values for another context pass the adapter but not the group comparison.
    context = {**candidate["context"], "mean_nn_distance": candidate["context"]["mean_nn_distance"] * 2}
    foreign = {**deepcopy(candidate), "context": context, "physical_values": adapter._wbgeo_default_values("ordinary_kriging", context)}
    adapter.native_backend_configuration(foreign)
    with pytest.raises(ValueError, match="group defaults differ"):
        adapter.run_interpolation_v2(foreign, adapter.observation_frame(state["observations"]),
                                     grid_extent=state["config"]["grid"]["extent"], grid_resolution=(5, 5, 5))


def test_other_conditions_have_no_default_and_other_candidates_keep_their_limits():
    templates = cases.condition_templates(); coordinates = np.random.default_rng(0).random((20, 3))
    for condition in set(templates) - set(cases.DEFAULT_CONDITIONS):
        with pytest.raises(ValueError, match="WBGeo defaults exist only"):
            adapter.wbgeo_default_candidate(templates[condition]["interpolation"], coordinates)
    case = cases.load_design()["heldout_cases"][0]; config = cases.case_configuration(templates["rbf_tps_degree1"], case, "rbf_tps_degree1")
    normal = cases.resolve_case_state(config, cases.design_values(config, case), "anchor")["candidate"]
    adapter.native_backend_configuration(normal)
    for name, value in (("smoothing", .05), ("neighbors", 30)):
        changed = deepcopy(normal); changed["physical_values"][name] = value
        with pytest.raises(ValueError):
            adapter.native_backend_configuration(changed)
