"""Prior error and model-data mismatch covariances for the SLV inversion."""

import numpy as np
import pandas as pd
from fips import Constant, Covariance, Exponential, Independent, Kronecker, Space
from fips.covariance import CovarianceModel
from lair.clock import SEASONS


def normalize_duration(value):
    """
    ``"14d"`` -> ``"14D"``. pandas deprecates the lowercase day unit (Pandas4Warning).
    Config strings keep their spelling -- they are hashed into cache keys and sweep IDs --
    and are converted only where they are parsed.

    Parameters
    ----------
    value
        A pandas offset alias, such as ``"14d"``. Anything but a string ending in ``"d"``
        (``"1h"``, a ``Timedelta``) comes back unchanged.
    """
    if isinstance(value, str) and value.endswith("d"):
        return value[:-1] + "D"
    return value


def build_prior_error(
    prior: pd.Series,
    *,
    time_scale: str,
    spatial_scale: float,
    base_std: float = 0.0,
    std_frac: float = 0.0,
) -> Covariance:
    """
    The prior flux error covariance S_0: a Kronecker product of a time and a space decay.

    Each cell's standard deviation is ``base_std + std_frac * prior``; the correlation
    decays exponentially in time (``time_scale``) and with the great-circle distance
    between cells (``spatial_scale``, km). The covariance is kept as its two factors.

    Parameters
    ----------
    prior : pd.Series
        The flux prior, indexed by (time, lat, lon) in any order of the levels.
    time_scale : str
        The e-folding time of the correlation (``"32d"``).
    spatial_scale : float
        The e-folding distance of the correlation, in km.
    base_std, std_frac : float
        The standard deviation's floor and its fraction of the prior.

    Returns
    -------
    Covariance
        S_0 on the prior's labels, as the one block ``flux``, kept as Kronecker factors.
    """
    # The variances are computed in the prior's own dtype (float32 for the EPA prior)
    # and square-rooted, as slv and fips 0.1 did, so S_0 is the same as theirs.
    variances = (base_std + std_frac * prior) ** 2
    # a Series on the prior's labels, which with_std lines up with the space
    std = pd.Series(np.sqrt(variances.to_numpy()), index=variances.index)
    model = Kronecker(
        Exponential("time", normalize_duration(time_scale)),
        Exponential(["lat", "lon"], spatial_scale, metric="haversine"),
    )
    return model.with_std(std).build(Space({"flux": prior.index}), name="prior_error")


def build_mdm_error(
    name,
    obs_index,
    std,
    correlated=True,
    scale=None,
    interday=False,
    shared=False,
    site_config=None,
    obs_sites=None,
) -> CovarianceModel:
    """
    Unified builder for Model-Data Mismatch covariance components.

    Returns a covariance model, to build on the observations' space (whose labels must
    be ``obs_index``, in that order: a per-observation ``std`` is read in that order).

    Parameters
    ----------
    name : str
        Component name (used in error messages)
    obs_index : pd.MultiIndex
        Observation index with 'obs_location' and 'obs_time' levels
    std : float or dict
        Absolute standard deviation in ppm.
        If dict with nested dicts: std[site][season] structure (site/season-specific)
        If dict with scalar values: std[organization] structure (organization-specific)
    correlated : bool
        Whether errors are correlated
    scale : str, optional
        Time scale for correlation decay
    interday : bool
        Whether correlations extend across midnight. Off, obs are correlated only
        within a day of ``obs_index``'s ``obs_time`` (``obs_time.date``): the
        inversion passes local standard time, so that is the local day.
    shared : bool
        Whether the error is one error shared by every observation at a time, whatever
        its ``obs_location``, as a background is: one series by ``obs_time``, so the
        same error for every site and TRAX receptor at that time. Off, the error is
        correlated only within one ``obs_location``. Needs ``correlated``. With
        ``interday`` too, every two obs are correlated, so the term is a dense matrix
        over all the obs (as it is over one site's obs when not shared).
    site_config : pd.DataFrame, optional
        Site configuration with 'organization' column, required for organization-based std
    obs_sites : sequence of str, optional
        The site of each observation, aligned with ``obs_index``, for site- or
        organization-keyed ``std``. Defaults to the ``obs_location`` level, which is the
        site for a tower but a PYSTILT location_id for a mobile receptor.

    Raises
    ------
    TypeError
        For a parameter this builder does not have (a misspelled ``scale``, say).
    ValueError
        For ``shared`` without ``correlated``.

    Examples
    --------
    The background error, shared by two sites: the obs at the same time have the
    full variance as their covariance, and the obs an hour apart that of one site.

    >>> import pandas as pd
    >>> from fips import Space
    >>> times = pd.to_datetime(["2020-01-05 20:00", "2020-01-05 21:00"])
    >>> obs = pd.MultiIndex.from_product(
    ...     [["wbb", "hdp"], times], names=["obs_location", "obs_time"]
    ... )
    >>> model = build_mdm_error(
    ...     "bg", obs, 0.011, scale="7d", interday=True, shared=True
    ... )
    >>> (model.build(Space({"concentration": obs})).dense() * 1e6).round(1)
    array([[121. , 120.3, 121. , 120.3],
           [120.3, 121. , 120.3, 121. ],
           [121. , 120.3, 121. , 120.3],
           [120.3, 121. , 120.3, 121. ]])
    """
    if shared and not correlated:
        raise ValueError(f"Component '{name}' is shared but not correlated.")
    # Check if std is a dict (site/season-specific or organization-specific) or scalar
    if isinstance(std, dict):
        times = obs_index.get_level_values("obs_time")
        locations = (
            pd.Index(obs_sites)
            if obs_sites is not None
            else obs_index.get_level_values("obs_location")
        )

        # Detect if this is a nested dict (site/season) or flat dict (organization)
        first_value = next(iter(std.values()))
        is_nested = isinstance(first_value, dict)

        if is_nested:
            # Site/season-specific std
            seasons = times.to_series().dt.month.map(SEASONS).values

            # Look up std for each observation by site and season
            std_values = []
            for loc, season in zip(locations, seasons, strict=False):
                try:
                    std_val = std[loc][season]
                    std_values.append(std_val)
                except (KeyError, TypeError):
                    raise ValueError(
                        f"No std value found for site='{loc}', season='{season}' in component '{name}'"
                    ) from None
        else:
            # Organization-specific std (flat dict)
            if site_config is None:
                raise ValueError(
                    f"site_config must be provided for organization-based std in component '{name}'"
                )

            # Look up std for each observation by organization
            std_values = []
            for loc in locations:
                if loc not in site_config.index:
                    raise ValueError(
                        f"Site {loc!r} is not in site_config (component '{name}')"
                    )
                org = site_config.at[loc, "organization"]
                try:
                    std_val = std[org]
                    std_values.append(std_val)
                except KeyError:
                    raise ValueError(
                        f"No std value found for organization='{org}' (site='{loc}') in component '{name}'"
                    ) from None

        std = pd.Series(std_values, index=obs_index, dtype=float)
    elif isinstance(std, (np.ndarray, pd.Series, list, tuple)):
        # Per-observation std array, aligned to obs_index (e.g. a multiplicative
        # transport term f * |H x_prior| that scales with the modeled enhancement).
        std = np.asarray(std, dtype=float)
        if len(std) != len(obs_index):
            raise ValueError(
                f"Component '{name}' has {len(std)} stds for {len(obs_index)} obs."
            )
        # fips's with_std lines a Series up with the obs by label (a plain array raises)
        std = pd.Series(std, index=obs_index)

    # Uncorrelated errors (diagonal)
    if not correlated:
        return Independent().with_std(std)

    # Correlated errors: within groups of all non-time levels (e.g. 'obs_location', but
    # not it when ``shared``), and within a day unless ``interday`` (to sever midnight
    # correlations)
    skip = {"obs_time", "obs_location"} if shared else {"obs_time"}
    within = [level for level in obs_index.names if level not in skip]
    if not interday:
        within.append("obs_time.date")
    if scale is None:
        return Constant(within=within).with_std(std)
    return Exponential("obs_time", normalize_duration(scale), within=within).with_std(
        std
    )
