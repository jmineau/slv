"""A made-up inversion small enough to build and solve in a test, with no data access."""

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from fips import Independent, Operator, Problem, Space, Vector, solve

from slv.inversion import mdm, pipelines, priors, report
from slv.inversion.config import InversionConfig


def obs_index(locations, times) -> pd.MultiIndex:
    """An obs index: one location and one time per obs."""
    return pd.MultiIndex.from_arrays(
        [locations, pd.to_datetime(times)], names=["obs_location", "obs_time"]
    )


def solve_flux(prior, obs_rows, obs_values, H, *, obs_std=0.05, offset=1.9, **options):
    """
    A solved flux inversion: ``prior`` (a flux series) and the obs at ``obs_rows`` seen
    through the forward matrix ``H``. ``obs_std`` is one value or one per obs; ``options``
    go to ``fips.solve``.
    """
    x0 = Vector.from_series(prior, block="flux")
    obs = Vector.from_series(
        pd.Series(obs_values, index=obs_rows), block="concentration"
    )
    std = obs_std if np.isscalar(obs_std) else pd.Series(obs_std, index=obs_rows)
    problem = Problem(
        prior=x0,
        prior_cov=Independent().with_std(0.5),
        obs=obs,
        obs_cov=Independent().with_std(std),
        forward=Operator(H, obs.space, x0.space),
        offset=offset,
    )
    return solve(problem, **options)


def solved_two_months():
    """A small solved inversion: four obs, a flux block over two months and two cells."""
    index = pd.MultiIndex.from_product(
        [pd.to_datetime(["2023-01-01", "2023-02-01"]), [40.5], [-112.0, -111.9]],
        names=["time", "lat", "lon"],
    )
    obs_rows = obs_index(
        ["wbb"] * 4, pd.date_range("2023-01-05", periods=4, freq="10D")
    )
    H = np.random.default_rng(0).random((4, 4)) * 0.1
    return solve_flux(
        pd.Series([1.0, 2.0, 1.5, 2.5], index=index),
        obs_rows,
        [2.1, 2.3, 2.2, 2.6],
        H,
    )


#: ``solved_two_months``'s flux intervals are Jan and Feb 2023: 59 days, in years of 365.25 days.
SOLVED_YEARS = 59 / 365.25


def solved_two_months_config() -> InversionConfig:
    """The config of ``solved_two_months``: its two months."""
    return InversionConfig(tstart="2023-01-01", tend="2023-03-01")


def solved_year(freq):
    """A solved inversion over 2020 whose prior is 1 umol/m2/s in every cell."""
    times = pd.date_range("2020-01-01", "2020-12-31", freq=freq)
    index = pd.MultiIndex.from_product(
        [times, [40.525, 40.575], [-111.975, -111.925]], names=["time", "lat", "lon"]
    )
    obs_rows = obs_index(
        ["wbb"] * 4, pd.date_range("2020-03-05", periods=4, freq="10D")
    )
    H = np.random.default_rng(0).random((4, len(index))) * 0.1
    return solve_flux(pd.Series(1.0, index=index), obs_rows, [2.1, 2.3, 2.2, 2.6], H)


#: Two months, two by two cells, hourly obs at one tower over three days.
TIMES = pd.DatetimeIndex(["2020-01-01", "2020-02-01"])
LATS = [40.5, 40.6]
LONS = [-112.0, -111.9]
OBS_TIMES = pd.to_datetime(
    [
        "2020-01-05 20:00",
        "2020-01-05 21:00",
        "2020-01-06 20:00",
        "2020-01-06 21:00",
        "2020-02-05 20:00",
        "2020-02-05 21:00",
    ]
)
OBS_INDEX = obs_index(["wbb"] * len(OBS_TIMES), OBS_TIMES)
#: The obs without a background (2020-01-06 20:00) and the one without a footprint
#: (2020-02-05 21:00).
NO_BACKGROUND = OBS_INDEX[2]
NO_FOOTPRINT = OBS_INDEX[5]


def prior_series() -> pd.Series:
    """The prior as get_slv_prior gives it: (time, lat, lon), float32, float noise."""
    index = pd.MultiIndex.from_product(
        [TIMES, [lat + 1e-9 for lat in LATS], LONS], names=["time", "lat", "lon"]
    )
    values = (np.arange(len(index)) + 1.0) * 0.01
    return pd.Series(values.astype(np.float32), index=index, name="flux")


def flux_index(lats=LATS, lons=LONS) -> pd.MultiIndex:
    """The prior's cells, (time, lat, lon), without the float noise."""
    return pd.MultiIndex.from_product([TIMES, lats, lons], names=["time", "lat", "lon"])


def jacobian() -> Operator:
    """
    The Jacobian as get_flux_jacobian gives it: receptor rows, (lon, lat, time) columns.

    One obs has no footprint, and one receptor is not an obs.
    """
    extra = obs_index(["wbb"], pd.to_datetime(["2020-01-07 20:00"]))
    rows = OBS_INDEX.drop(NO_FOOTPRINT).append(extra)
    cols = pd.MultiIndex.from_product([LONS, LATS, TIMES], names=["lon", "lat", "time"])
    rng = np.random.default_rng(0)
    values = rng.random((len(rows), len(cols))) * 0.1
    # each receptor sees only the flux of its own month
    month = rows.get_level_values("obs_time").to_period("M").to_timestamp()
    values[np.asarray(month)[:, None] != cols.get_level_values("time").values] = 0.0
    return Operator(
        sp.csr_array(values),
        Space({"concentration": rows}),
        Space({"flux": cols}),
        name="jacobian",
    )


def observations() -> pd.DataFrame:
    """The obs as get_slv_observations gives them: a CH4 column."""
    return pd.DataFrame(
        {"CH4": 2.0 + 0.01 * np.arange(len(OBS_INDEX))}, index=OBS_INDEX
    )


def background() -> pd.Series:
    """The background as get_slv_background gives it: by obs_time, one time missing."""
    times = OBS_TIMES.drop(NO_BACKGROUND[1])
    return pd.Series(1.95, index=pd.Index(times, name="obs_time"), name="concentration")


@pytest.fixture(autouse=True)
def no_stilt_project(monkeypatch):
    """The tests open no STILT project: a footprint reaches no hour before its receptor."""
    monkeypatch.setattr(pipelines, "footprint_hours", lambda config: 0)


@pytest.fixture
def synthetic(monkeypatch):
    """
    Stub the data loaders, and return a function that makes a config for them.

    ``build_problem`` then runs on the made-up inversion above, through every slv step
    and the real model-data mismatch (the within-hour std is zero).
    """
    monkeypatch.setattr(pipelines, "get_slv_observations", lambda **k: observations())
    monkeypatch.setattr(priors, "get_slv_prior", lambda **k: prior_series())
    monkeypatch.setattr(pipelines, "get_slv_background", lambda **k: background())
    monkeypatch.setattr(
        pipelines, "_project_jacobian", lambda config, project, locs: jacobian()
    )
    monkeypatch.setattr(
        mdm, "get_slv_subhour_std", lambda **k: pd.Series(0.0, index=OBS_INDEX)
    )

    def make(**overrides) -> InversionConfig:
        settings = dict(
            sites=["wbb"],
            tstart="2020-01-01",
            tend="2020-03-01",
            flux_freq="MS",
            xmin=-112.05,
            xmax=-111.85,
            ymin=40.45,
            ymax=40.65,
            dx=0.1,
            dy=0.1,
            min_obs_per_interval=1,
            aggregate_obs=False,
            prior_base_std=0.01,
            prior_std_frac=0.5,
            plot_inputs=False,
            plot_results=False,
            plot_diagnostics=False,
        )
        return InversionConfig(**(settings | overrides))

    return make


@pytest.fixture
def summing(monkeypatch):
    """Domain totals as the sum over the cells (no xesmf needed)."""
    monkeypatch.setattr(
        report,
        "calculate_total_flux",
        lambda config, fluxes, units=None: fluxes.groupby(level="time").sum(),
    )
