"""Tests for prior construction: aligning inventory periods to the flux times."""

import sys
import types

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from slv.inversion import priors


def inventory(times, values=None):
    """A one-cell inventory labelled at period starts, like lair's inventories."""
    times = pd.DatetimeIndex(times)
    if values is None:
        values = times.year
    return xr.DataArray(
        np.asarray(values, dtype=float).reshape(-1, 1, 1),
        coords={"time": times, "lat": [40.5], "lon": [-112.0]},
        dims=("time", "lat", "lon"),
        name="flux",
        attrs={"units": "umol/m2/s"},
    )


def annual(years):
    return inventory([f"{y}-01-01" for y in years])


#: January 2019 to December 2020, each month's value its month number
MONTHLY_2019_2020 = inventory(
    pd.date_range("2019-01-01", "2020-12-01", freq="MS"),
    values=list(range(1, 13)) * 2,
)


def flux_times_2021():
    return pd.date_range("2021-01-01", "2021-12-01", freq="MS")


class TestAlignToFluxTimes:
    def test_months_take_their_own_year(self):
        # Nearest-neighbour matching gave Aug-Dec the next year's field.
        flux_times = pd.date_range("2016-01-01", "2016-12-01", freq="MS")
        out = priors.align_to_flux_times(annual([2015, 2016, 2017]), flux_times)
        assert (out.values.ravel() == 2016).all()

    def test_time_coordinate_is_flux_times(self):
        flux_times = pd.date_range("2016-01-01", periods=5, freq="MS")
        out = priors.align_to_flux_times(annual([2016]), flux_times)
        pd.testing.assert_index_equal(
            out.indexes["time"], flux_times, check_names=False
        )

    def test_before_inventory_holds_first_period(self):
        flux_times = pd.date_range("2014-06-01", "2015-02-01", freq="MS")
        out = priors.align_to_flux_times(annual([2015, 2016]), flux_times)
        assert (out.values.ravel() == 2015).all()

    def test_after_inventory_holds_last_period(self):
        # e.g. EPA holds 2020 for 2021-2023
        flux_times = pd.date_range("2021-01-01", "2023-12-01", freq="QS")
        out = priors.align_to_flux_times(annual([2019, 2020]), flux_times)
        assert (out.values.ravel() == 2020).all()

    def test_monthly_inventory_daily_fluxes(self):
        monthly = inventory(
            pd.date_range("2020-01-01", periods=3, freq="MS"), values=[1, 2, 3]
        )
        flux_times = pd.DatetimeIndex(["2020-01-01", "2020-01-20", "2020-02-28"])
        out = priors.align_to_flux_times(monthly, flux_times)
        assert out.values.ravel().tolist() == [1.0, 1.0, 2.0]

    def test_annual_inventory_repeats_its_last_year_every_month(self):
        # a monthly flux grid past the end of an annual inventory is unchanged: all 2020
        flux_times = pd.date_range("2021-01-01", "2023-12-01", freq="MS")
        out = priors.align_to_flux_times(annual([2019, 2020]), flux_times)
        assert (out.values.ravel() == 2020).all()

    def test_monthly_inventory_repeats_the_months_of_its_last_year(self):
        # the months of 2021 took December 2020's field: [12] * 12
        out = priors.align_to_flux_times(MONTHLY_2019_2020, flux_times_2021())
        assert out.values.ravel().astype(int).tolist() == list(range(1, 13))

    def test_monthly_inventory_repeats_for_every_later_year(self):
        flux_times = pd.date_range("2021-01-01", "2024-12-01", freq="MS")
        out = priors.align_to_flux_times(MONTHLY_2019_2020, flux_times)
        assert out.values.ravel().astype(int).tolist() == list(range(1, 13)) * 4

    def test_monthly_inventory_inside_its_years_is_unchanged(self):
        flux_times = pd.date_range("2019-01-01", "2020-12-01", freq="MS")
        out = priors.align_to_flux_times(MONTHLY_2019_2020, flux_times)
        assert out.values.ravel().astype(int).tolist() == list(range(1, 13)) * 2

    def test_times_inside_a_month_take_that_month_of_the_last_year(self):
        flux_times = pd.DatetimeIndex(
            ["2021-03-15 12:00", "2022-11-30 23:00", "2021-12-31"]
        )
        out = priors.align_to_flux_times(MONTHLY_2019_2020, flux_times)
        assert out.values.ravel().astype(int).tolist() == [3, 11, 12]

    def test_leap_day_takes_february_of_a_year_without_one(self):
        # 2021 and 2023 have no Feb 29, 2024 has one that 2020 has too
        flux_times = pd.DatetimeIndex(["2021-02-28", "2023-02-28", "2024-02-29"])
        out = priors.align_to_flux_times(MONTHLY_2019_2020, flux_times)
        assert out.values.ravel().astype(int).tolist() == [2, 2, 2]
        monthly_2021 = inventory(
            pd.date_range("2021-01-01", "2021-12-01", freq="MS"), values=range(1, 13)
        )
        out = priors.align_to_flux_times(
            monthly_2021, pd.DatetimeIndex(["2024-02-29", "2024-03-01"])
        )
        assert out.values.ravel().astype(int).tolist() == [2, 3]

    def test_partial_last_year_holds_its_last_month_for_the_months_it_lacks(self):
        partial = inventory(
            pd.date_range("2019-01-01", "2020-06-01", freq="MS"),
            values=list(range(1, 13)) + list(range(1, 7)),
        )
        out = priors.align_to_flux_times(partial, flux_times_2021())
        assert out.values.ravel().astype(int).tolist() == [1, 2, 3, 4, 5, 6] + [6] * 6

    def test_monthly_inventory_before_it_starts_holds_its_first_month(self):
        flux_times = pd.date_range("2018-06-01", "2018-12-01", freq="MS")
        out = priors.align_to_flux_times(MONTHLY_2019_2020, flux_times)
        assert (out.values.ravel() == 1).all()

    def test_flux_times_keep_their_order_and_repeats(self):
        flux_times = pd.DatetimeIndex(["2022-05-01", "2021-02-01", "2022-05-01"])
        out = priors.align_to_flux_times(MONTHLY_2019_2020, flux_times)
        assert out.values.ravel().astype(int).tolist() == [5, 2, 5]
        pd.testing.assert_index_equal(
            out.indexes["time"], flux_times, check_names=False
        )


class _FakeInventory:
    """Stands in for a lair inventory: clip / convert_units are no-ops."""

    def __init__(self, data):
        self.data = data

    def clip(self, **kwargs):
        return self

    def convert_units(self, units):
        return self


@pytest.fixture
def identity_regrid(monkeypatch):
    """``xesmf`` is conda-only: an identity regridder, and sectors that are already summed."""
    xe = types.ModuleType("xesmf")
    xe.Regridder = lambda src, dst, method: lambda da: da.copy()
    monkeypatch.setitem(sys.modules, "xesmf", xe)
    monkeypatch.setattr(priors.inventories, "sum_sectors", lambda data: data)


def monthly_values(prior):
    return prior.groupby(level="time").first().tolist()


class TestLoadersAlignByPeriod:
    flux_times = pd.date_range("2016-06-01", "2017-05-01", freq="MS")
    expected = [2016.0] * 7 + [2017.0] * 5

    def test_epa_express(self, monkeypatch, identity_regrid):
        inv = annual(range(2012, 2021))
        monkeypatch.setattr(
            priors.inventories, "EPAv2", lambda **kwargs: _FakeInventory(inv)
        )
        prior = priors.load_epa_prior(
            out_grid=None, flux_times=self.flux_times, flux_freq="MS", express=True
        )
        assert monthly_values(prior) == self.expected

    def test_edgar(self, monkeypatch, identity_regrid):
        inv = annual(range(2012, 2023))
        monkeypatch.setattr(
            priors.inventories, "EDGARv8", lambda *args, **kwargs: _FakeInventory(inv)
        )
        prior = priors.load_edgar_prior(
            out_grid=None, flux_times=self.flux_times, flux_freq="MS"
        )
        assert monthly_values(prior) == self.expected

    def test_epa_scaled_by_month_keeps_its_seasonal_cycle_after_2020(
        self, monkeypatch, identity_regrid
    ):
        # the default config: monthly EPA through December 2020, fluxes through 2022
        monkeypatch.setattr(
            priors.inventories,
            "EPAv2",
            lambda **kwargs: _FakeInventory(MONTHLY_2019_2020),
        )
        flux_times = pd.date_range("2020-11-01", "2022-02-01", freq="MS")
        prior = priors.load_epa_prior(
            out_grid=None, flux_times=flux_times, flux_freq="MS", express=False
        )
        assert monthly_values(prior) == [11.0, 12.0] + [
            float(m) for m in range(1, 13)
        ] + [
            1.0,
            2.0,
        ]

    def test_epa_express_holds_2020_for_every_later_month(
        self, monkeypatch, identity_regrid
    ):
        # paper 1's setup: annual rates, so 2021 and 2022 are 2020 in every month
        monkeypatch.setattr(
            priors.inventories,
            "EPAv2",
            lambda **kwargs: _FakeInventory(annual(range(2012, 2021))),
        )
        flux_times = pd.date_range("2020-11-01", "2022-12-01", freq="MS")
        prior = priors.load_epa_prior(
            out_grid=None, flux_times=flux_times, flux_freq="MS", express=True
        )
        assert monthly_values(prior) == [2020.0] * len(flux_times)


class TestBboxCropsTheInventory:
    """The loaders crop by ``bbox`` (west, south, east, north); ``extent`` is for maps."""

    bbox = (
        -112.1,
        40.7,
        -111.9,
        40.9,
    )  # cells on the edge are kept: 3 by 3 of the 4 by 4 cells below

    @pytest.fixture
    def grid_inventory(self, monkeypatch, identity_regrid):
        from lair.geo import clip, write_rio_crs

        lon, lat = [-112.2, -112.1, -112.0, -111.9], [40.6, 40.7, 40.8, 40.9]
        data = xr.DataArray(
            np.arange(16.0).reshape(1, 4, 4),
            coords={"time": pd.to_datetime(["2020-01-01"]), "lat": lat, "lon": lon},
            dims=("time", "lat", "lon"),
            name="flux",
            attrs={"units": "umol/m2/s"},
        )
        data = write_rio_crs(data.rio.set_spatial_dims(x_dim="lon", y_dim="lat"), 4326)

        class Inventory(_FakeInventory):
            def clip(self, **kwargs):
                return Inventory(clip(self.data, **kwargs))

        monkeypatch.setattr(
            priors.inventories, "EDGARv8", lambda *a, **k: Inventory(data)
        )
        monkeypatch.setattr(priors.inventories, "EPAv2", lambda **k: Inventory(data))

    @pytest.mark.parametrize("loader", ["load_epa_prior", "load_edgar_prior"])
    def test_the_box_keeps_its_cells(self, grid_inventory, loader):
        prior = getattr(priors, loader)(
            out_grid=None, flux_times=pd.to_datetime(["2020-01-01"]), bbox=self.bbox
        )
        assert sorted(prior.index.get_level_values("lat").unique()) == [
            40.7,
            40.8,
            40.9,
        ]
        assert sorted(prior.index.get_level_values("lon").unique()) == [
            -112.1,
            -112.0,
            -111.9,
        ]

    @pytest.mark.parametrize(
        "call",
        [
            lambda **kw: priors.load_epa_prior(None, [], **kw),
            lambda **kw: priors.load_edgar_prior(None, [], **kw),
            lambda **kw: priors.get_slv_prior("epa", None, [], **kw),
        ],
        ids=["epa", "edgar", "get_slv_prior"],
    )
    def test_extent_is_refused(self, call):
        with pytest.raises(TypeError):
            call(extent=(-112.1, -111.9, 40.7, 40.9))


class TestGetSlvPrior:
    @pytest.fixture
    def calls(self, monkeypatch):
        seen = {}
        for name in ("load_epa_prior", "load_edgar_prior", "build_constant_prior"):
            monkeypatch.setattr(
                priors, name, lambda _n=name, **kw: seen.setdefault(_n, kw) and _n
            )
        return seen

    def test_epa_in_jacobian_units(self, calls):
        assert priors.get_slv_prior("EPA", None, [], express=True) == "load_epa_prior"
        assert calls["load_epa_prior"]["units"] == "umol/m2/s"
        assert calls["load_epa_prior"]["express"] is True

    def test_edgar_drops_the_epa_only_kwarg(self, calls):
        priors.get_slv_prior("edgar", None, [], express=True)
        assert "express" not in calls["load_edgar_prior"]

    def test_constant(self, calls):
        priors.get_slv_prior("constant", None, [], value=0.5)
        assert calls["build_constant_prior"]["value"] == 0.5

    def test_unknown_prior_raises(self):
        with pytest.raises(ValueError, match="Unsupported prior"):
            priors.get_slv_prior("odiac", None, [])


def test_constant_prior_fills_every_cell_and_time():
    grid = xr.DataArray(
        np.zeros((2, 3)), coords={"lat": [40.5, 40.6], "lon": [-112.0, -111.9, -111.8]}
    )
    times = pd.date_range("2020-01-01", periods=2, freq="MS")
    prior = priors.build_constant_prior(grid, times, value=0.25, units="umol/m2/s")
    assert len(prior) == 2 * 2 * 3 and (prior == 0.25).all()
    assert prior.name == "flux" and prior.index.names == ["time", "lon", "lat"]


def _sectors(times, **values):
    ds = xr.Dataset(
        {
            name: (("time", "lat", "lon"), np.asarray(v, float).reshape(-1, 1, 1))
            for name, v in values.items()
        },
        coords={"time": pd.DatetimeIndex(times), "lat": [40.5], "lon": [-112.0]},
    )
    return ds


def test_epa_monthly_uses_the_monthly_inventory_alone(monkeypatch, identity_regrid):
    # lair >= v2026.12.6: EPAv2(scale_by_month=True) keeps every sector, holding the
    # annual-only ones (landfill) at their annual rate in every month
    months = pd.date_range("2016-01-01", periods=12, freq="MS")
    monthly_ds = _sectors(months, landfill=[10.0] * 12, gas=np.arange(12.0))

    def fake_epa(express=False, scale_by_month=False, **kwargs):
        assert scale_by_month, "the annual inventory is no longer needed"
        assert express, "the monthly prior reads the express product, as paper 1 does"
        return _FakeInventory(monthly_ds)

    def fake_sum(ds):
        total = ds.to_array("sector").sum("sector")
        total.attrs["units"] = "umol/m2/s"
        return total

    monkeypatch.setattr(priors.inventories, "EPAv2", fake_epa)
    monkeypatch.setattr(priors.inventories, "sum_sectors", fake_sum)
    prior, regridder = priors.load_epa_prior(
        out_grid=None, flux_times=months, express=False, return_regridder=True
    )
    assert monthly_values(prior) == (10.0 + np.arange(12.0)).tolist()
    assert callable(regridder)


@pytest.fixture
def epa_v2_express_dir(tmp_path, monkeypatch):
    """
    A tiny EPA v2 express archive (as in lair's tests): one annual file per year,
    2017-2019, with ``emi_ch4_<code>_<name>`` variables including the supplemental
    post-meter, and 2017-2018 monthly scale factors (month/6.5) for four sectors, three
    of which EPA allows scaling past 2018. Points ``$LAIR_INVENTORY_DIR`` at it.
    """
    lat, lon = np.array([40.05, 40.15]), np.array([-111.95, -111.85])
    d = tmp_path / "EPA" / "v2"
    (d / "express").mkdir(parents=True)
    (d / "monthly_scale_factors").mkdir()
    rates = {
        "1A_Combustion_Stationary": 1.0,  # scaled to 2018 only
        "3B_Manure_Management": 2.0,  # scaled past 2018 too
        "3C_Rice_Cultivation": 0.0,  # scaled past 2018 too
        "3F_Field_Burning": 0.0,  # scaled past 2018 too
        "3A_Enteric_Fermentation": 3.0,  # annual only
        "5A1_Landfills_MSW": 4.0,  # annual only
        "Supp_1B2b_PostMeter": 5.0,  # annual only, express only
    }
    scaled = list(rates)[:4]
    for year in [2017, 2018, 2019]:
        ds = xr.Dataset(
            {
                f"emi_ch4_{n}": (("time", "lat", "lon"), np.full((1, 2, 2), v))
                for n, v in rates.items()
            },
            coords={"time": [pd.Timestamp(f"{year}-01-01")], "lat": lat, "lon": lon},
        )
        ds["grid_cell_area"] = (("time", "lat", "lon"), np.ones((1, 2, 2)))
        ds.to_netcdf(d / "express" / f"Gridded_GHGI_Methane_v2_{year}.nc")
    for year in [2017, 2018]:
        months = pd.date_range(f"{year}-01-01", periods=12, freq="MS")
        sf = xr.Dataset(
            {
                f"monthly_scale_factor_{n}": (
                    ("time", "lat", "lon"),
                    np.ones((12, 2, 2)) * (months.month.values[:, None, None] / 6.5),
                )
                for n in scaled
            },
            coords={"time": months, "lat": lat, "lon": lon},
        )
        sf.to_netcdf(
            d
            / "monthly_scale_factors"
            / f"Gridded_GHGI_Methane_v2_Monthly_Scale_Factors_{year}.nc"
        )
    monkeypatch.setenv("LAIR_INVENTORY_DIR", str(tmp_path))
    return tmp_path


def test_epa_monthly_is_the_express_product_scaled_by_month(
    epa_v2_express_dir, monkeypatch
):
    """
    On a real (tiny) lair EPAv2 express archive, every sector reaches the prior,
    post-meter included, and only EPA's extrapolable sectors are scaled past 2018.
    """
    xe = types.ModuleType("xesmf")
    xe.Regridder = lambda src, dst, method: lambda da: da.copy()
    monkeypatch.setitem(sys.modules, "xesmf", xe)

    months = pd.date_range("2018-01-01", periods=24, freq="MS")
    prior = priors.load_epa_prior(out_grid=None, flux_times=months)
    m = months.month.values
    expected = np.where(
        months.year == 2018,
        3.0 * m / 6.5 + 12.0,  # combustion + manure scaled; 3 + 4 + 5 annual
        2.0 * m / 6.5 + 13.0,  # manure scaled; combustion back at its annual 1
    )
    np.testing.assert_allclose(monthly_values(prior), expected)


def test_coarser_flux_freq_averages_the_inventory(monkeypatch, identity_regrid):
    months = pd.date_range("2016-01-01", periods=12, freq="MS")
    inv = inventory(months, values=np.arange(1.0, 13.0))
    monkeypatch.setattr(
        priors.inventories, "EPAv2", lambda **kwargs: _FakeInventory(inv)
    )
    quarters = pd.date_range("2016-01-01", periods=4, freq="QS")
    prior = priors.load_epa_prior(
        out_grid=None, flux_times=quarters, flux_freq="QS", express=True
    )
    assert monthly_values(prior) == [2.0, 5.0, 8.0, 11.0]
