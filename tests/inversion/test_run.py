"""Tests for run and the plot hooks, on the made-up inversion of conftest.py."""

import json
import os
from pathlib import Path

import fips
import numpy as np
import pytest
import xarray as xr

import slv.inversion.jacobian
from slv.inversion import pipelines, provenance, report, viz
from slv.inversion.cache import _pkg_rev
from slv.inversion.config import InversionConfig
from slv.inversion.coverage import covered_state

from .conftest import jacobian


@pytest.fixture
def steps(monkeypatch):
    """The report and plot steps of run, recorded instead of done."""
    seen = []
    for name in ("plot_inputs", "summarize", "plot_results", "plot_diagnostics"):
        monkeypatch.setattr(report, name, lambda *a, _n=name, **k: seen.append((_n, a)))
    return seen


def test_run_builds_solves_and_summarizes(synthetic, steps):
    config = synthetic()
    post = pipelines.run(config)
    assert isinstance(post, fips.Posterior)
    assert [s[0] for s in steps] == ["summarize"]
    assert post.options.gamma == 1.0
    _, (cfg, summarized, problem) = steps[0]
    assert cfg is config and summarized is post and problem is post.problem


def test_run_records_the_versions_and_the_config(synthetic, steps):
    config = synthetic()
    post = pipelines.run(config)
    assert post.attrs == provenance.record(config)
    assert post.attrs["slv_version"] == _pkg_rev("slv", "slv")


def test_the_record_writes_to_netcdf_and_back(synthetic, steps, tmp_path):
    config = synthetic(prior_base_std=0.02)
    post = pipelines.run(config)

    # one block gives a DataArray, whose attrs are its variable's in the file
    est = post.estimate.to_xarray()
    est.attrs.update(post.attrs)
    est.to_netcdf(tmp_path / "estimate.nc")
    with xr.open_dataset(tmp_path / "estimate.nc") as back:
        assert dict(back["flux"].attrs) == post.attrs
        stored = json.loads(back["flux"].attrs["config"])
    assert InversionConfig(**stored).prior_base_std == 0.02


#: The numbers of the made-up inversion in a few configs. A change meant to move them
#: rewrites the file: ``SLV_UPDATE_REGRESSION=1 pytest tests/inversion/test_run.py -k numbers``.
REGRESSION_FILE = Path(__file__).with_name("run_regression.json")
REGRESSION_CONFIGS = {
    "default": {},
    "scale_on_obs": {"mdm_config": {"transport": {"scale_on": "obs"}}},
    "scale_on_prior": {"mdm_config": {"transport": {"scale_on": "prior"}}},
    "bias": {"bias_std": 0.01},
    "daily": {"aggregate_obs": "1D"},
}


@pytest.mark.parametrize("case", list(REGRESSION_CONFIGS))
def test_the_numbers_stay_the_same(synthetic, steps, case):
    post = pipelines.run(synthetic(**REGRESSION_CONFIGS[case]))
    got = {
        "estimate": post.estimate.values.tolist(),
        "std": np.sqrt(post.variances.values).tolist(),
        "reduced_chi2": float(post.reduced_chi2),
    }
    stored = json.loads(REGRESSION_FILE.read_text())
    if os.environ.get("SLV_UPDATE_REGRESSION"):
        stored[case] = got
        REGRESSION_FILE.write_text(json.dumps(stored, indent=1, sort_keys=True) + "\n")
    for key, value in got.items():
        np.testing.assert_allclose(value, stored[case][key], rtol=1e-10, err_msg=key)


def test_run_solves_the_problem_it_is_given(synthetic, steps):
    config = synthetic()
    problem = pipelines.build_problem(config)
    post = pipelines.run(config, problem)
    assert post.problem is problem


def test_config_gamma_reaches_the_solver(synthetic, steps):
    post = pipelines.run(synthetic(gamma=3.0))
    assert post.options.gamma == 3.0


def test_run_applies_the_filter_and_plots(synthetic, steps):
    config = synthetic(
        jacobian_coverage_percentile=30,
        plot_inputs=True,
        plot_results=True,
        plot_diagnostics=True,
    )
    problem = pipelines.build_problem(config)
    post = pipelines.run(config, problem)
    assert [s[0] for s in steps] == [
        "plot_inputs",
        "summarize",
        "plot_results",
        "plot_diagnostics",
    ]
    keep = covered_state(problem, 30)
    assert len(keep) < len(problem.prior)
    assert post.problem.prior.space == keep
    # the reports get the whole problem
    assert steps[1][1][2] is problem


# --------------------------------------------------------------------------- plot hooks


@pytest.fixture
def viz_calls(monkeypatch):
    """Every viz function report.py calls, recorded instead of drawn."""
    calls = []
    for name in (
        "plot_grid",
        "plot_concentrations",
        "plot_inventory",
        "plot_flux_with_coverage",
        "plot_fluxes",
        "plot_total_fluxes_over_time",
        "plot_obs",
        "plot_residuals",
        "plot_background_and_bias",
        "plot_fluxes_by_timestep",
        "plot_desroziers",
        "plot_removed_contribution",
    ):
        monkeypatch.setattr(
            report.viz, name, lambda *a, _n=name, **k: calls.append((_n, a, k))
        )
    monkeypatch.setattr(
        report,
        "calculate_total_flux",
        lambda config, fluxes, units=None: f"total:{fluxes.name}:{units}",
    )
    monkeypatch.setattr(report.plt, "show", lambda: None)
    return calls


@pytest.fixture(params=[False, True], ids=["whole", "filtered"])
def solved(request, synthetic):
    """The config, the whole problem and its posterior, with or without the filter."""
    config = synthetic()
    problem = pipelines.build_problem(config)
    kept = problem
    if request.param:
        kept = problem.restrict(covered_state(problem, 30))
    return request.param, config, problem, fips.solve(kept)


def test_plot_inputs(viz_calls, solved):
    filtered, config, problem, post = solved
    report.plot_inputs(config, problem, post.problem)
    names = [c[0] for c in viz_calls]
    prior_plot = "plot_flux_with_coverage" if filtered else "plot_inventory"
    assert names == ["plot_grid", "plot_concentrations", prior_plot]
    assert viz_calls[0][2]["sites"] == ["wbb"]


def test_plot_results(viz_calls, solved):
    filtered, config, problem, post = solved
    report.plot_results(config, post, problem)
    names = [c[0] for c in viz_calls]
    expected = ["plot_fluxes", "plot_total_fluxes_over_time", "plot_obs"]
    if filtered:
        expected.insert(1, "plot_flux_with_coverage")
    assert names == [*expected, "plot_residuals", "plot_background_and_bias"]
    (totals,) = [c for c in viz_calls if c[0] == "plot_total_fluxes_over_time"]
    assert totals[1] == ("total:prior:Gg/m2/s", "total:posterior:Gg/m2/s")
    assert totals[2]["units"] == "Gg per flux interval (MS)"


def test_plot_diagnostics(viz_calls, solved):
    filtered, config, problem, post = solved
    report.plot_diagnostics(config, post, problem)
    names = [c[0] for c in viz_calls]
    expected = ["plot_fluxes_by_timestep", "plot_desroziers"]
    if filtered:
        expected.append("plot_removed_contribution")
        (removed,) = [c for c in viz_calls if c[0] == "plot_removed_contribution"]
        contribution, offset = removed[1]
        assert (contribution > 0).any()
        np.testing.assert_allclose(offset - contribution, 1.95)
    assert names == expected
    (desroziers,) = [c for c in viz_calls if c[0] == "plot_desroziers"]
    assert set(desroziers[2]) == {"by_site", "per_obs", "timeseries"}


def test_the_mdm_components_are_plotted_on_a_cache_hit_too(
    synthetic, tmp_path, monkeypatch
):
    drawn = []
    monkeypatch.setattr(viz, "plot_mdm_components", lambda comps: drawn.append(comps))
    # the Jacobian and the footprint key read a STILT project: stub them
    monkeypatch.setattr(pipelines, "get_flux_jacobian", lambda config, obs: jacobian())
    monkeypatch.setattr(pipelines, "_footprint_key", lambda config, obs: [])
    monkeypatch.setattr(
        slv.inversion.jacobian, "_footprint_key", lambda config, obs: []
    )
    config = synthetic(cache=str(tmp_path), plot_diagnostics=True)
    problem = pipelines.build_problem(config)  # a miss: builds and caches the MDM
    pipelines.build_problem(config)  # a hit
    assert len(drawn) == 2
    for comps in drawn:
        assert list(comps) == [c["name"] for c in config.mdm_components]
        assert all(len(c.variances) == len(problem.obs) for c in comps.values())


def test_the_mdm_components_are_not_plotted_by_default(synthetic, monkeypatch):
    drawn = []
    monkeypatch.setattr(viz, "plot_mdm_components", drawn.append)
    pipelines.build_problem(synthetic())
    assert drawn == []
