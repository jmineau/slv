"""Prior flux fields for the SLV inversion (EPA, EDGAR or constant) on the state grid."""

import warnings

import pandas as pd
import xarray as xr
from lair import inventories
from pandas.tseries.offsets import BaseOffset


def get_slv_prior(
    prior: str, out_grid, flux_times, flux_freq=None, bbox=None, extent=None, **kwargs
):
    """
    Build the prior flux for ``InversionConfig.prior``.

    Parameters
    ----------
    prior : str
        ``"epa"`` (:func:`load_epa_prior`), ``"edgar"`` (:func:`load_edgar_prior`) or
        ``"constant"`` (:func:`build_constant_prior`); case-insensitive.
    out_grid : xr.DataArray
        Target lon/lat grid (``InversionConfig.grid``).
    flux_times : pd.DatetimeIndex
        Start of each flux interval.
    flux_freq : str, optional
        Flux interval (e.g. ``"MS"``); a coarser interval than the inventory's is
        averaged to.
    bbox, extent : tuple, optional
        Clip the inventory before regridding.
    **kwargs
        Passed to the loader (e.g. ``express=True`` for EPA, ``value=`` for constant).

    Returns
    -------
    pd.Series
        Flux in umol/m2/s (the Jacobian's units), indexed by (time, lat, lon) or
        (time, lon, lat).
    """
    units = "umol/m2/s"  # Must match jacobian (STILT)
    if prior.lower() == "epa":
        return load_epa_prior(
            out_grid=out_grid,
            flux_times=flux_times,
            flux_freq=flux_freq,
            bbox=bbox,
            extent=extent,
            units=units,
            return_regridder=False,
            **kwargs,
        )
    elif prior.lower() == "edgar":
        kwargs.pop(
            "express", None
        )  # EPA-only kwarg; base_config injects it, N/A to EDGAR
        return load_edgar_prior(
            out_grid=out_grid,
            flux_times=flux_times,
            flux_freq=flux_freq,
            bbox=bbox,
            extent=extent,
            units=units,
            return_regridder=False,
            **kwargs,
        )
    elif prior.lower() == "constant":
        return build_constant_prior(
            out_grid=out_grid,
            flux_times=flux_times,
            units=units,
            **kwargs,
        )
    else:
        raise ValueError(f"Unsupported prior: {prior}")


def _infer_freq(times) -> BaseOffset | None:
    """
    The step of regular ``times`` as an offset (``pd.infer_freq``), or None if irregular.

    pandas 3.1 warns that ``infer_freq`` will return an offset rather than a string, and
    the option that asks for the offset is not in pandas 3.0; so the warning is silenced
    here and the result made an offset, which both versions agree on.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", "A future version of pandas will return a BaseOffset"
        )
        freq = pd.infer_freq(times)
    return None if freq is None else pd.tseries.frequencies.to_offset(freq)


def align_to_flux_times(inventory: xr.DataArray | xr.Dataset, flux_times):
    """
    Give each flux time the inventory period it falls in.

    Inventory times label period starts (lair puts an annual inventory at Jan 1 and a
    monthly one at the 1st), as do ``flux_times``, so each flux time takes the latest
    inventory time at or before it -- a forward fill. Nearest-neighbour matching would
    hand Aug-Dec of an annual inventory the *next* year's field. Flux times before the
    inventory starts hold its first period.

    A flux time after the inventory's last year first moves back, by whole years, into
    that year, so it takes that year's period: an annual inventory repeats its last
    year (EPA 2020 for 2021-2023), a monthly one repeats the same calendar month of its
    last year (March 2021 takes March 2020). A month the last year lacks (the inventory
    ends in June) holds the last period.
    """
    times = inventory.indexes["time"]
    flux_times = pd.DatetimeIndex(flux_times)
    last_year = times[-1].year
    source = pd.DatetimeIndex(
        [
            t - pd.DateOffset(years=t.year - last_year) if t.year > last_year else t
            for t in flux_times
        ]
    )
    pos = times.get_indexer(source, method="ffill")
    pos[pos == -1] = 0
    return inventory.isel(time=pos).assign_coords(time=flux_times)


def build_constant_prior(out_grid, flux_times, value=0.0, units=None):
    """
    Build a spatially and temporally uniform prior.

    Parameters
    ----------
    out_grid : xr.DataArray
        Target grid with lon/lat coordinates.
    flux_times : pd.DatetimeIndex
        Time points for flux estimation.
    value : float
        Constant flux value to fill the prior with (default 0.0).
    units : str, optional
        Units string to attach as metadata.
    """
    grid_da = xr.DataArray(
        data=value,
        coords={"time": flux_times, "lon": out_grid["lon"], "lat": out_grid["lat"]},
        dims=["time", "lon", "lat"],
        name="flux",
        attrs={"units": units} if units else {},
    )
    return grid_da.to_series()


def _on_flux_grid(
    inv, out_grid, flux_times, flux_freq, bbox, extent, units, return_regridder
):
    """
    A lair inventory as the prior: clipped, in ``units``, summed over sectors,
    conservatively regridded to ``out_grid``, resampled to ``flux_freq`` when that is
    coarser than the inventory's step, and aligned to ``flux_times`` (a finer request
    repeats its period). Returns the Series, and the regridder with
    ``return_regridder``.
    """
    if any([bbox, extent]):
        inv = inv.clip(bbox=bbox, extent=extent)
    if units:
        inv = inv.convert_units(units)
    total = inventories.sum_sectors(inv.data)

    import xesmf as xe  # conda-forge only; lazy

    regridder = xe.Regridder(total, out_grid, method="conservative")
    inventory = regridder(total)
    inventory.name = "flux"
    inventory.attrs["units"] = total.attrs["units"]

    if flux_freq is not None:
        inv_freq = _infer_freq(inventory.time.values)
        if inv_freq is not None:
            ref = pd.Timestamp("2020-01-01")
            target_step = ref + pd.tseries.frequencies.to_offset(flux_freq)
            inv_step = ref + inv_freq
            if target_step > inv_step:
                inventory = inventory.resample(time=flux_freq).mean()

    prior = align_to_flux_times(inventory, flux_times).to_series()
    if return_regridder:
        return prior, regridder
    return prior


def load_epa_prior(
    out_grid,
    flux_times,
    flux_freq=None,
    bbox=None,
    extent=None,
    units=None,
    express=False,
    return_regridder=False,
):
    """
    EPA gridded CH4 inventory (v2) regridded to ``out_grid`` and aligned to ``flux_times``.

    Both options use EPA's express product (27 sectors including post-meter, 2012-2020),
    so they hold the same annual emissions and differ only in seasonal timing. Sectors are
    summed and regridded conservatively (needs ``xesmf``). With ``express=False`` it is
    scaled by month: sectors with monthly scale factors vary by month, the rest hold their
    annual rate. ``express=True`` keeps the annual rates (paper 1). A flux time after the
    inventory ends takes its last year (EPA 2020 for 2021-2023): the same month of 2020
    when scaled by month, see :func:`align_to_flux_times`.

    Parameters
    ----------
    out_grid : xr.DataArray
        Target lon/lat grid.
    flux_times : pd.DatetimeIndex
        Start of each flux interval.
    flux_freq : str, optional
        Flux interval; the inventory is averaged to it when coarser than the inventory.
    bbox, extent : tuple, optional
        Clip the inventory before regridding.
    units : str, optional
        Convert to these units (e.g. ``"umol/m2/s"``).
    express : bool
        Keep the annual rates (True, paper 1) instead of scaling by month (False).
    return_regridder : bool
        Also return the ``xesmf.Regridder``.

    Returns
    -------
    pd.Series or (pd.Series, xesmf.Regridder)
        The prior flux named ``"flux"``.
    """
    # Both options read EPA's express product, the one paper 1 used: the 2012-2018 base
    # inventory revised, extended to 2020, plus the supplemental post-meter sector. The
    # base product (26 sectors, to 2018) is ~13% lower in the SLV, ~7.5 points of it
    # post-meter. express=False scales it by month: lair holds sectors without monthly
    # scale factors (post-meter, landfills, ...) at their annual rate, and past 2018
    # scales only the sectors EPA says can be extrapolated.
    epa = inventories.EPAv2(express=True, scale_by_month=not express)

    return _on_flux_grid(
        epa, out_grid, flux_times, flux_freq, bbox, extent, units, return_regridder
    )


def load_edgar_prior(
    out_grid,
    flux_times,
    flux_freq=None,
    bbox=None,
    extent=None,
    units=None,
    return_regridder=False,
):
    """
    EDGAR v8 annual CH4 prior -- the sensitivity alternative to the EPA prior.

    Mirrors ``load_epa_prior``'s express branch (load -> clip -> convert -> sum sectors ->
    conservative regrid -> resample/align to flux_times). EDGAR v8 annual covers 1970-2022,
    so 2023 holds 2022 (cf. EPA holding 2020 for 2021-2023).
    """
    edgar = inventories.EDGARv8("CH4", time_step="annual")

    return _on_flux_grid(
        edgar, out_grid, flux_times, flux_freq, bbox, extent, units, return_regridder
    )
