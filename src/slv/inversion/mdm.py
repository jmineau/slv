"""The model-data mismatch (S_z) of the SLV inversion: the sum of ``config.mdm_components``."""

from __future__ import annotations

import inspect
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import scipy.sparse as sp
from fips import Covariance, Operator, Space
from fips.covariance import CovarianceModel

import slv.inversion.jacobian
from slv._time import local_time
from slv.inversion.cache import fips_cache
from slv.inversion.covariances import build_mdm_error
from slv.inversion.data import get_slv_subhour_std
from slv.inversion.jacobian import rounded

if TYPE_CHECKING:  # config imports this module
    from slv.inversion.config import InversionConfig


# Default MDM component parameters
# Notes:
# - `std`: absolute standard deviation in ppm (can be float or dict[site][season])
# - Footprint-dependent terms recomputed 2026-06 on the full-hour PYSTILT sims:
#   `part` = finite-particle SEM. `aggr` right-sized from the inflated 60 ppb
#   placeholder to the measured TRAX per-pass spatial std (mean, Mallia 2020).
#   `instr`/`bg` unchanged (no footprints).
DEFAULT_MDM_CONFIG = {
    "part": {
        "std": 0.000765,
        "correlated": False,
    },  # finite-particle SEM, full footprints
    "instr": {
        "std": {"UATAQ": 0.0033, "DAQ": 0.0033 * 3},
        "correlated": False,
    },  # per org error
    "aggr": {
        "std": 0.0257,
        "scale": None,
        "interday": False,
    },  # spatial representativeness: TRAX per-pass spatial std (mean)
    # Temporal representativeness: sigma = fraction * (per-obs within-hour CH4 std). The hour-mean
    # footprint cannot represent sub-hour structure, so each obs is down-weighted by how unsteady
    # it actually was -- a passing-plume day gets a large error instead of being dropped. Replaces
    # the binary spike filter (top-10% within-hour-variance drop), which removed those days' real
    # emission signal and biased the total low; this
    # keeps them, weighted. The temporal counterpart to aggr (spatial). fraction=2.0 calibrated
    # to reduced chi^2 ~ 1 with filter_spikes=False (headline 36 dropping them -> 37.6 keeping
    # them weighted). The ~2x factor absorbs the
    # daily aggregation: the term is built per-hour then averaged to daily, which shrinks it.
    "subhour": {
        "per_obs": "subhour",
        "fraction": 2.0,
        "correlated": False,
    },
    "bg": {"std": 0.011, "scale": "7d", "interday": True},
    # Multiplicative transport + representation error: sigma = fraction * |H| * mean(x_prior)
    # (footprint strength in enhancement units). Extreme shallow-PBL footprint days -- which
    # STILT models least reliably and which over-leverage the winter months under a flat error
    # -- get a proportionally large error, regardless of what the obs did (no circularity) or
    # the EPA spatial pattern. Scaling on the observed enhancement instead trusts the low-obs
    # winter dips (the strong footprint sees little) and biases the total low; scaling on the
    # prior under-weights exactly the low-EPA-cell footprints that over-leverage. Supersedes
    # the additive transport_wind + transport_pbl terms (recoverable from git history).
    # fraction calibrated to reduced chi^2 ~ 1 on the WBB inversion (f=0.80).
    "transport": {
        "fraction": 0.8,
        "multiplicative": True,
        "scale_on": "footprint",  # |H|*mean(x_prior); also "obs" (|obs-bg|) or "prior" (|H x_prior|)
        "scale": "2.8h",
        "interday": False,
    },
}


#: The values :func:`multiplicative_scale` takes for ``scale_on``.
_SCALE_ON = ("footprint", "obs", "prior")


def get_mdm_comp_configs(config: dict) -> list[dict]:
    """
    Build MDM components list from config dict, merging with defaults.

    Raises ``ValueError`` for a component name that is not in
    ``DEFAULT_MDM_CONFIG``, and for a parameter a component does not take (a
    misspelled ``fraction``, or ``scale_on`` on a component that is not
    ``multiplicative``), and for a ``scale_on`` other than ``"footprint"``,
    ``"obs"`` or ``"prior"``: each would otherwise be ignored silently, and the MDM
    cache key would not change either. The parameters are those of
    :func:`~slv.inversion.covariances.build_mdm_error` plus ``multiplicative``,
    ``fraction`` and ``scale_on`` (a ``multiplicative`` component) or ``per_obs`` and
    ``fraction`` (a ``per_obs`` one), as
    :func:`~slv.inversion.mdm.get_modeldata_mismatch` reads them.

    Parameters
    ----------
    config : dict
        Component name to the parameters that replace that component's defaults
        (``DEFAULT_MDM_CONFIG``); a component left out keeps them.
    """
    unknown = set(config) - set(DEFAULT_MDM_CONFIG)
    if unknown:
        raise ValueError(
            f"Unknown MDM component(s) {sorted(unknown)}; "
            f"valid names: {sorted(DEFAULT_MDM_CONFIG)}"
        )
    # the arguments mdm() supplies itself are not the config's to set
    builder = set(inspect.signature(build_mdm_error).parameters) - {
        "name",
        "obs_index",
        "site_config",
        "obs_sites",
    }
    merged_components = []
    for name, default_params in DEFAULT_MDM_CONFIG.items():
        params = {**default_params, **(config.get(name, {}))}
        if params.get("multiplicative"):
            allowed = builder | {"multiplicative", "fraction", "scale_on"}
        elif params.get("per_obs") is not None:
            allowed = builder | {"multiplicative", "per_obs", "fraction"}
        else:
            allowed = builder | {"multiplicative"}
        if bad := set(params) - allowed:
            raise ValueError(
                f"MDM component '{name}' has no parameter(s) {sorted(bad)}; "
                f"valid: {sorted(allowed)}"
            )
        if (
            params.get("multiplicative")
            and params.get("scale_on", "footprint") not in _SCALE_ON
        ):
            raise ValueError(
                f"MDM component '{name}' has scale_on={params['scale_on']!r}; "
                f"valid: {list(_SCALE_ON)}"
            )
        merged_components.append({"name": name, **params})
    return merged_components


def _on_obs(values: pd.Series, obs: pd.Series) -> np.ndarray:
    """``values`` (keyed by some of the obs' levels) for each obs, 0 where it has none."""
    key = obs.index.droplevel(
        [n for n in obs.index.names if n not in values.index.names]
    )
    return values.reindex(key).fillna(0.0).to_numpy()


def multiplicative_scale(
    obs: pd.Series,
    scale_on: str,
    *,
    prior: pd.Series,
    jacobian: Operator,
    constant: pd.Series,
) -> np.ndarray:
    """
    Per-obs scale [ppm] for a multiplicative MDM term.

    ``scale_on="obs"`` gives ``|obs - background|``, the observed enhancement: the actual
    signal, so extreme shallow-PBL days the prior under-predicts still get a large error.
    ``scale_on="prior"`` gives ``|H x_prior|``, the prior-modeled enhancement (the
    prior's cells are matched to the Jacobian's columns by labels rounded to
    :data:`~slv.inversion.jacobian.LABEL_DECIMALS`, and the function raises when none
    match); it under-scales where the EPA prior is low, exactly the over-leveraged days. Obs
    lacking the needed term get 0 (floor-only error). ``scale_on="footprint"`` gives
    ``|H| * mean(x_prior)``, the footprint strength in enhancement units. It
    down-weights extreme shallow-PBL days by how much air they integrate, independent of
    the obs (no circularity) or the EPA pattern, so it eases both the low-obs winter
    dips and the high-obs spikes, which share an extreme ``|H|``.

    Parameters
    ----------
    obs : pd.Series
        The obs, indexed by ``(obs_location, obs_time)``.
    scale_on : {"footprint", "obs", "prior"}
        The scale.
    prior : pd.Series
        The flux prior, as :func:`~slv.inversion.pipelines.get_prior` gives it.
    jacobian : Operator
        The flux Jacobian, as :func:`~slv.inversion.pipelines.get_flux_jacobian` gives
        it (rows: receptors; columns: cells and times).
    constant : pd.Series
        The background of each obs, as :func:`~slv.inversion.pipelines.get_constant`
        gives it.
    """
    receptors = jacobian.rows.select("concentration")
    if scale_on == "footprint":
        xref = float(np.mean(prior.to_numpy()))
        row_abs = np.asarray(abs(jacobian.sparse()).sum(axis=1)).ravel()
        return _on_obs(pd.Series(row_abs * xref, index=receptors), obs)
    if scale_on == "obs":
        key = obs.index.droplevel(
            [n for n in obs.index.names if n not in constant.index.names]
        )
        bg = constant.reindex(key).to_numpy(dtype=float)
        return np.abs(np.nan_to_num(obs.to_numpy() - bg, nan=0.0))
    if scale_on != "prior":
        raise ValueError(f"scale_on={scale_on!r}; valid: {list(_SCALE_ON)}")
    # Match the prior to the Jacobian columns by label, not position: their level
    # orders differ (the EPA prior is (time, lat, lon), the Jacobian (lon, lat, time)).
    # The labels are rounded as build_problem rounds them: a regrid moves the last digits.

    cells = rounded(jacobian.cols.select("flux"))
    x = prior.reorder_levels(cells.names)
    x = x.set_axis(rounded(x.index)).reindex(cells)
    if x.isna().all():
        raise ValueError(
            "No prior cell matches a Jacobian column, so scale_on='prior' would give "
            "every obs a zero error: the prior and the Jacobian are on different grids "
            "or flux times."
        )
    e = pd.Series(
        jacobian.sparse() @ x.fillna(0.0).to_numpy(dtype=float), index=receptors
    )
    return np.abs(_on_obs(e, obs))


def per_obs_std(config: InversionConfig, obs: pd.Series, src: str) -> np.ndarray:
    """
    Per-obs std [ppm] for a data-derived MDM term.

    ``src="subhour"`` -> each obs's within-hour CH4 std (temporal representativeness error:
    the sub-hour variability an hour-mean footprint cannot represent). Obs with no
    multi-point hour (std undefined) get 0 -- no representativeness penalty.

    Parameters
    ----------
    config : InversionConfig
        The inversion; its sites, flux window, hour filters and ``workers`` pick the record
        read.
    obs : pd.Series
        The obs, indexed by ``(obs_location, obs_time)``.
    src : str
        What the std is of; only ``"subhour"``, the within-hour CH4 std, is known.
    """
    if src != "subhour":
        raise ValueError(f"unknown per_obs MDM source {src!r}")
    s = get_slv_subhour_std(
        sites=config.sites,
        site_config=config.site_config,
        time_range=config.flux_window,
        subset_hours=config.subset_hours,
        filter_pcaps=config.filter_pcaps,
        workers=config.workers,
        utc_offset=config.utc_offset,
    )
    return _on_obs(s, obs)


def _footprint_key(config: InversionConfig, obs: pd.Series, **_) -> list:
    """The footprints the MDM is built from, for its cache key (a multiplicative term scales with the Jacobian's rows)."""
    return slv.inversion.jacobian._footprint_key(config, obs)


def _local_obs_space(config: InversionConfig, obs: pd.Series) -> Space:
    """
    The obs' space with ``obs_time`` in local standard time, which the MDM models of
    :func:`mdm_components` are over: a model's day (``obs_time.date``) is the local day.
    """
    labels = obs.index.to_frame(index=False)
    labels["obs_time"] = local_time(labels["obs_time"], config.utc_offset)
    return Space({"concentration": pd.MultiIndex.from_frame(labels)})


def mdm_components(
    config: InversionConfig,
    obs: pd.Series,
    *,
    prior: pd.Series,
    jacobian: Operator,
    constant: pd.Series,
    obs_sites: pd.Index,
) -> dict[str, CovarianceModel]:
    """
    Each of ``config.mdm_components``, by name, as a covariance model over the obs.

    Each is built by :func:`~slv.inversion.covariances.build_mdm_error` over the obs
    with ``obs_time`` in local standard time (so ``interday=False`` correlates obs
    within a local day), with site-keyed terms resolved through ``obs_sites`` (TRAX
    receptors belong to their mobile site). A ``multiplicative`` component's std is
    ``fraction`` times the per-obs enhancement scale (:func:`multiplicative_scale`,
    ``scale_on``); a ``per_obs`` component's is ``fraction`` times a per-obs std (e.g.
    the within-hour std for ``subhour``, :func:`per_obs_std`). The arguments are those
    of :func:`get_modeldata_mismatch`.

    Parameters
    ----------
    config : InversionConfig
        The inversion; its ``mdm_components`` are built.
    obs : pd.Series
        The obs, indexed by ``(obs_location, obs_time)``.
    prior : pd.Series
        The flux prior, as :func:`~slv.inversion.pipelines.get_prior` gives it.
    jacobian : Operator
        The flux Jacobian, as :func:`~slv.inversion.pipelines.get_flux_jacobian` gives it.
    constant : pd.Series
        The background of each obs, as :func:`~slv.inversion.pipelines.get_constant` gives it.
    obs_sites : pd.Index
        The site of each obs (:func:`~slv.inversion.data.obs_sites`).
    """
    local = _local_obs_space(config, obs).select("concentration")
    components = {}
    for comp in config.mdm_components:
        c = dict(comp)
        if c.pop("multiplicative", False):
            scale = multiplicative_scale(
                obs,
                c.pop("scale_on", "footprint"),
                prior=prior,
                jacobian=jacobian,
                constant=constant,
            )
            c["std"] = c.pop("fraction") * scale  # sigma = fraction * enhancement
        elif (src := c.pop("per_obs", None)) is not None:
            # sigma = fraction * per-obs data-derived std (e.g. subhour within-hour std)
            c["std"] = c.pop("fraction", 1.0) * per_obs_std(config, obs, src)
        components[c["name"]] = build_mdm_error(
            obs_index=local,
            site_config=config.site_config,
            obs_sites=obs_sites,
            **c,
        )
    return components


@fips_cache("modeldata_mismatch", key=_footprint_key)
def get_modeldata_mismatch(
    config: InversionConfig,
    obs: pd.Series,
    *,
    prior: pd.Series,
    jacobian: Operator,
    constant: pd.Series,
    obs_sites: pd.Index,
) -> Covariance:
    """
    Model-data mismatch covariance: the sum of ``config.mdm_components``, on the obs.

    The components are those of :func:`mdm_components`.

    Parameters
    ----------
    config : InversionConfig
        The inversion.
    obs : pd.Series
        The obs the problem has, indexed by ``(obs_location, obs_time)``.
    prior, jacobian, constant :
        The run's prior, flux Jacobian and background, for the multiplicative terms.
    obs_sites : pd.Index
        The site of each obs (:func:`~slv.inversion.data.obs_sites`).

    Returns
    -------
    Covariance
        S_z on the obs' labels, as the one block ``concentration``.
    """
    components = mdm_components(
        config,
        obs,
        prior=prior,
        jacobian=jacobian,
        constant=constant,
        obs_sites=obs_sites,
    )
    models = list(components.values())
    total = models[0]
    for model in models[1:]:
        total = total + model
    local = _local_obs_space(config, obs)
    space = Space({"concentration": obs.index})
    # built on local times, then put back on the obs' UTC labels (W S W^T, W = I)
    same = Operator(sp.eye_array(len(obs), format="csr"), space, local)
    return total.build(local, name="modeldata_mismatch").aggregate(same)
