"""Tests for slv.inversion.mdm: the component settings and the multiplicative scales."""

import numpy as np
import pandas as pd
import pytest

from slv.inversion import mdm
from slv.inversion.config import InversionConfig
from slv.inversion.mdm import DEFAULT_MDM_CONFIG, get_mdm_comp_configs

from .conftest import (
    NO_BACKGROUND,
    NO_FOOTPRINT,
    OBS_INDEX,
    flux_index,
    jacobian,
    prior_series,
)

# ---------------------------------------------------------------------------
# get_mdm_comp_configs
# ---------------------------------------------------------------------------


class TestGetMdmCompConfigs:
    def test_returns_all_default_components(self):
        components = get_mdm_comp_configs({})
        assert len(components) == len(DEFAULT_MDM_CONFIG)

    def test_component_order_matches_defaults(self):
        components = get_mdm_comp_configs({})
        assert [c["name"] for c in components] == list(DEFAULT_MDM_CONFIG.keys())

    def test_default_values_are_preserved(self):
        components = get_mdm_comp_configs({})
        for comp in components:
            defaults = DEFAULT_MDM_CONFIG[comp["name"]]
            for key, val in defaults.items():
                assert comp[key] == val

    def test_override_single_std(self):
        components = get_mdm_comp_configs({"part": {"std": 0.001}})
        part = next(c for c in components if c["name"] == "part")
        assert part["std"] == 0.001

    def test_override_does_not_affect_other_keys_in_same_component(self):
        components = get_mdm_comp_configs({"part": {"std": 0.001}})
        part = next(c for c in components if c["name"] == "part")
        assert part["correlated"] == DEFAULT_MDM_CONFIG["part"]["correlated"]

    def test_override_does_not_affect_other_components(self):
        components = get_mdm_comp_configs({"part": {"std": 0.001}})
        instr = next(c for c in components if c["name"] == "instr")
        assert instr["std"] == DEFAULT_MDM_CONFIG["instr"]["std"]

    def test_override_multiple_components(self):
        components = get_mdm_comp_configs(
            {"part": {"std": 0.001}, "bg": {"scale": "10d"}}
        )
        part = next(c for c in components if c["name"] == "part")
        bg = next(c for c in components if c["name"] == "bg")
        assert part["std"] == 0.001
        assert bg["scale"] == "10d"
        assert bg["std"] == DEFAULT_MDM_CONFIG["bg"]["std"]

    @pytest.mark.parametrize(
        "config, bad",
        [
            ({"transport": {"fracton": 0.1}}, "fracton"),
            ({"bg": {"sclae": "1d"}}, "sclae"),
            ({"bg": {"shraed": True}}, "shraed"),
            ({"part": {"fraction": 0.1}}, "fraction"),  # part is not multiplicative
            ({"part": {"new_key": "foo"}}, "new_key"),
        ],
    )
    def test_unknown_parameter_raises_naming_it(self, config, bad):
        with pytest.raises(
            ValueError, match=rf"component '\w+' has no parameter.*{bad}"
        ):
            get_mdm_comp_configs(config)
        with pytest.raises(ValueError, match=bad):
            InversionConfig(mdm_config=config)

    def test_parameters_of_each_component_type_are_accepted(self):
        get_mdm_comp_configs(
            {
                "transport": {"fraction": 0.5, "scale_on": "obs", "scale": "1d"},
                "subhour": {"fraction": 1.0},
                "bg": {
                    "std": 0.02,
                    "interday": False,
                    "correlated": True,
                    "shared": True,
                },
                "aggr": {"multiplicative": True, "fraction": 1.0},
            }
        )

    def test_unknown_scale_on_raises(self):
        config = {"transport": {"scale_on": "footprints"}}
        with pytest.raises(ValueError, match="scale_on='footprints'"):
            InversionConfig(mdm_config=config)

    def test_unknown_mdm_component_is_rejected(self):
        """A retired/misspelled MDM key must fail loudly, not be ignored (and share a hash)."""
        with pytest.raises(ValueError, match="transport_pbl"):
            get_mdm_comp_configs({"transport_pbl": {"std": 0.20}})


# ---------------------------------------------------------------------------
# Multiplicative MDM scales
# ---------------------------------------------------------------------------


def test_scale_on_prior_matches_by_label():
    J = jacobian()
    prior = prior_series()
    prior.index = flux_index()  # the Jacobian's own cells, in another level order
    obs = pd.Series(1.0, index=OBS_INDEX)
    cells = J.cols.select("flux")
    x = prior.reorder_levels(cells.names).reindex(cells).to_numpy()
    expected = np.abs(J.dense() @ x)
    positional = np.abs(J.dense() @ prior.to_numpy())
    assert not np.allclose(expected, positional)  # the orders really differ here

    got = mdm.multiplicative_scale(
        obs, "prior", prior=prior, jacobian=J, constant=pd.Series(dtype=float)
    )
    receptors = J.rows.select("concentration")
    on_obs = pd.Series(expected, index=receptors).reindex(OBS_INDEX).fillna(0.0)
    np.testing.assert_allclose(got, on_obs.to_numpy())


def test_scale_on_prior_matches_labels_that_differ_in_the_last_digit():
    # prior_series() carries 1e-9 of noise in its latitudes, as a regrid leaves
    J = jacobian()
    obs = pd.Series(2.0, index=OBS_INDEX.drop(NO_FOOTPRINT))
    got = mdm.multiplicative_scale(
        obs, "prior", prior=prior_series(), jacobian=J, constant=pd.Series(dtype=float)
    )
    exact = prior_series()
    exact.index = flux_index()
    want = mdm.multiplicative_scale(
        obs, "prior", prior=exact, jacobian=J, constant=pd.Series(dtype=float)
    )
    assert (want > 0).all()
    np.testing.assert_allclose(got, want)


def test_scale_on_prior_raises_when_no_prior_cell_matches():
    prior = prior_series()
    prior.index = prior.index.set_levels(prior.index.levels[1] + 1.0, level="lat")
    with pytest.raises(ValueError, match="No prior cell matches"):
        mdm.multiplicative_scale(
            pd.Series(1.0, index=OBS_INDEX),
            "prior",
            prior=prior,
            jacobian=jacobian(),
            constant=pd.Series(dtype=float),
        )


def test_unknown_scale_on_is_not_read_as_prior():
    with pytest.raises(ValueError, match="scale_on='footprints'"):
        mdm.multiplicative_scale(
            pd.Series(1.0, index=OBS_INDEX),
            "footprints",
            prior=prior_series(),
            jacobian=jacobian(),
            constant=pd.Series(dtype=float),
        )


def test_scale_on_the_footprint_is_zero_without_one():
    J = jacobian()
    obs = pd.Series(1.0, index=OBS_INDEX)
    got = mdm.multiplicative_scale(
        obs, "footprint", prior=prior_series(), jacobian=J, constant=pd.Series()
    )
    rows = np.abs(J.dense()).sum(axis=1) * float(np.mean(prior_series().values))
    expected = pd.Series(rows, index=J.rows.select("concentration")).reindex(OBS_INDEX)
    np.testing.assert_allclose(got, expected.fillna(0.0).to_numpy())
    assert got[OBS_INDEX.get_loc(NO_FOOTPRINT)] == 0.0


def test_scale_on_obs_is_the_enhancement():
    obs = pd.Series(2.0, index=OBS_INDEX)
    constant = pd.Series(1.9, index=OBS_INDEX.drop(NO_BACKGROUND))
    got = mdm.multiplicative_scale(
        obs, "obs", prior=prior_series(), jacobian=jacobian(), constant=constant
    )
    expected = np.where(OBS_INDEX == NO_BACKGROUND, 0.0, 0.1)
    np.testing.assert_allclose(got, expected)
