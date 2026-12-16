"""No-field unit checks plus read-only tests of real accepted Windows fields."""

from copy import deepcopy
from pathlib import Path
import pytest

from thesis_AHS.native_pilot_comparison import comparison_protocol, numeric_difference, physical_input_binding
from thesis_AHS.native_response_catalog import sealed
from thesis_AHS.storage import read_json


def test_numeric_quantiles_and_strict_mask_policy():
    protocol = comparison_protocol()
    result = numeric_difference([1., 2., float("nan")], [1.+1e-10, 2., float("nan")], protocol["scalar_field"])
    assert result["pass"] and result["compared_values"] == 2
    assert len(result["absolute_difference_quantiles"]) == 5
    assert not numeric_difference([1., float("nan")], [1., 2.], protocol["scalar_field"])["pass"]
    assert not numeric_difference([1.], [1., 2.], protocol["scalar_field"])["pass"]
    assert not numeric_difference([1.], [1.01], protocol["scalar_field"])["pass"]


def test_protocol_predeclared_no_boundary_waiver():
    protocol = comparison_protocol()
    assert protocol["predeclared"]
    assert "Every categorical mismatch fails" in protocol["threshold_policy"]
    assert protocol["selected_depth"]["atol"] < .001
    assert "never post-hoc relaxation" in protocol["rationale"]


def test_physical_binding_removes_only_platform_identity():
    path = Path(r"D:\Thesis\WBGeo_Integration_Reports\Task10A\Smoke_Plan.json")
    if not path.exists(): pytest.skip("Read-only Task10A evidence not available on this machine")
    plan = read_json(path); other = deepcopy(plan)
    other["source_manifest_sha256"] = "new source"
    for p in other["pairs"]:
        p["row"]["task"]["reference_binding"]["environment_sha256"] = "Linux"
        p["row"]["task"]["reference_binding"]["source_manifest_sha256"] = "successor"
    assert physical_input_binding(plan) == physical_input_binding(other)
    other["pairs"][0]["row"]["observations"]["z_observed"][0] += 1e-10
    assert physical_input_binding(plan) != physical_input_binding(other)


def test_missing_linux_export_cannot_pass():
    from thesis_AHS.native_pilot_comparison import compare_exports
    rows = [{"condition": str(i//2), "margin": "reference" if i % 2 == 0 else "candidate"} for i in range(14)]
    windows = sealed({"records": rows, "physical_input_binding_sha256": "a"*64})
    linux = sealed({"records": [{**r, "result": None, "missing_reason": "not_executed"} for r in rows], "physical_input_binding_sha256": "a"*64})
    result = compare_exports(windows, linux, comparison_protocol())
    assert not result["pass"] and result["requires_review"]
    assert len(result["margins"]) == 14
    assert all(not p["pass"] for p in result["paired"])
