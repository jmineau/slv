"""Tests for site- and organization-keyed MDM terms with mobile (TRAX) obs."""

import numpy as np
import pandas as pd
import pytest
from fips import Space

from slv.inversion.covariances import build_mdm_error
from slv.measurements.sites import load_site_config

SITE_CONFIG = load_site_config()
# A tower obs is keyed by its site; a TRAX receptor by its PYSTILT location_id.
OBS_INDEX = pd.MultiIndex.from_arrays(
    [["wbb", "hw", "-111.9_40.7_4"], pd.to_datetime(["2024-01-01 20:00"] * 3)],
    names=["obs_location", "obs_time"],
)
OBS_SITES = ["wbb", "hw", "trx01"]


def variances(component):
    return component.build(Space({"concentration": OBS_INDEX})).variances.values


def test_time_dimension_is_obs_time():
    # the obs index always has an obs_time level; there is no argument to rename it
    with pytest.raises(TypeError, match="time_dim"):
        build_mdm_error("part", OBS_INDEX, std=0.1, time_dim="time")  # type: ignore[call-arg]


def test_organization_std_needs_the_obs_site():
    with pytest.raises(ValueError, match="not in site_config"):
        build_mdm_error(
            "instr", OBS_INDEX, std={"UATAQ": 0.1, "DAQ": 0.3}, site_config=SITE_CONFIG
        )


def test_organization_std_uses_obs_sites():
    comp = build_mdm_error(
        "instr",
        OBS_INDEX,
        std={"UATAQ": 0.1, "DAQ": 0.3},
        correlated=False,
        site_config=SITE_CONFIG,
        obs_sites=OBS_SITES,
    )
    # wbb and trx01 are UATAQ, hw is DAQ
    np.testing.assert_allclose(variances(comp), [0.01, 0.09, 0.01])


def test_site_season_std_uses_obs_sites():
    std = {s: {"DJF": 0.1 * (i + 1)} for i, s in enumerate(OBS_SITES)}
    comp = build_mdm_error(
        "custom", OBS_INDEX, std=std, correlated=False, obs_sites=OBS_SITES
    )
    np.testing.assert_allclose(variances(comp), [0.01, 0.04, 0.09])


@pytest.mark.parametrize(
    ("value", "expected"),
    [("14d", "14D"), ("32d", "32D"), ("2.8h", "2.8h"), ("7D", "7D"), (None, None)],
)
def test_normalize_duration(value, expected):
    from slv.inversion.covariances import normalize_duration

    assert normalize_duration(value) == expected


def test_correlated_components_stay_within_their_groups():
    times = pd.to_datetime(["2024-01-01 20:00", "2024-01-01 21:00", "2024-01-02 20:00"])
    index = pd.MultiIndex.from_arrays(
        [["wbb"] * 3, times], names=["obs_location", "obs_time"]
    )
    space = Space({"concentration": index})
    within_day = build_mdm_error("aggr", index, std=0.1, scale=None).build(space)
    np.testing.assert_allclose(
        within_day.dense(), 0.01 * np.array([[1, 1, 0], [1, 1, 0], [0, 0, 1]])
    )
    across_days = build_mdm_error("bg", index, std=0.1, scale="7d", interday=True)
    C = across_days.build(space).dense()
    assert C[0, 2] == pytest.approx(0.01 * np.exp(-1 / 7))


def test_misspelled_parameter_raises():
    with pytest.raises(TypeError, match="sclae"):
        build_mdm_error("bg", OBS_INDEX, std=0.1, sclae="1d")


# One background (one series by obs_time) seen by two sites at three times.
SHARED_TIMES = pd.to_datetime(
    ["2020-01-05 20:00", "2020-01-05 21:00", "2020-01-06 20:00"]
)
SHARED_INDEX = pd.MultiIndex.from_product(
    [["wbb", "-111.90_40.76_5"], SHARED_TIMES], names=["obs_location", "obs_time"]
)


def shared_bg(**kwargs):
    space = Space({"concentration": SHARED_INDEX})
    return build_mdm_error("bg", SHARED_INDEX, 0.011, **kwargs).build(space).dense()


def test_unshared_background_is_independent_between_sites():
    C = shared_bg(scale="7d", interday=True)
    np.testing.assert_array_equal(C, shared_bg(scale="7d", interday=True, shared=False))
    assert not C[:3, 3:].any()


def test_shared_background_is_one_error_at_each_time():
    C = shared_bg(scale="7d", interday=True, shared=True)
    var = 0.011**2
    # obs at the same time at the two sites share the full variance
    np.testing.assert_allclose(np.diag(C[:3, 3:]), var)
    # obs at different times are as correlated across sites as within one
    np.testing.assert_array_equal(C[:3, 3:], C[:3, :3])
    assert C[0, 4] == pytest.approx(var * np.exp(-1 / 168))
    assert np.linalg.eigvalsh(C).min() > -1e-12 * var


def test_shared_background_within_a_day_is_zero_across_days():
    C = shared_bg(scale="7d", interday=False, shared=True)
    assert C[0, 5] == C[0, 2] == 0
    assert C[0, 4] == pytest.approx(0.011**2 * np.exp(-1 / 168))
    assert np.linalg.eigvalsh(C).min() > -1e-12 * 0.011**2


def test_shared_needs_correlated():
    with pytest.raises(ValueError, match="shared but not correlated"):
        build_mdm_error("bg", SHARED_INDEX, 0.011, correlated=False, shared=True)
