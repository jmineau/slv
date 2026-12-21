"""
The SLV methane inversion: functions that build the fips :class:`~fips.Problem` and solve it.

:func:`build_problem` loads (or builds) each component -- the obs, the prior, the
background, the flux Jacobian, the prior error and the model-data mismatch -- and puts
them together as one problem; :func:`run` solves it and reports. Each ``get_*`` function
takes the :class:`~slv.inversion.config.InversionConfig` first and is cached by
:func:`~slv.inversion.cache.fips_cache`. The model-data mismatch, the coverage filter
and the reports live in :mod:`.mdm`, :mod:`.coverage` and :mod:`.report`.
"""

import time
from pathlib import Path
from typing import Any

import fips
import pandas as pd
from fips import Covariance, Independent, Operator, Posterior, Problem, Space, Vector
from pandas.tseries.frequencies import to_offset

from slv._time import local_time
from slv.inversion import provenance, report, viz
from slv.inversion._once import one_run
from slv.inversion.background import get_slv_background
from slv.inversion.cache import fips_cache
from slv.inversion.config import InversionConfig
from slv.inversion.covariances import build_prior_error
from slv.inversion.coverage import check_state_cells, covered_state
from slv.inversion.data import get_slv_observations, obs_sites
from slv.inversion.jacobian import (
    _footprint_key,
    _project_jacobian,
    footprint_hours,
    rounded,
    stack_jacobians,
)
from slv.inversion.mdm import _local_obs_space, get_modeldata_mismatch, mdm_components


@fips_cache("obs")
def get_obs(config: InversionConfig) -> pd.Series:
    """
    The observations (CH4, ppm), indexed by ``(obs_location, obs_time)``, named ``"obs"``.

    Every obs the config's sites and filters give, over the config's whole time range;
    :func:`filter_state_space` trims them afterwards.

    Parameters
    ----------
    config : InversionConfig
        The inversion.
    """
    data = get_slv_observations(
        sites=config.sites,
        site_config=config.site_config,
        time_range=config.flux_window,
        subset_hours=config.subset_hours,
        filter_pcaps=config.filter_pcaps,
        filter_spikes=config.filter_spikes,
        spike_quantile=config.spike_quantile,
        workers=config.workers,
        mobile_obs=config.mobile_obs,
        utc_offset=config.utc_offset,
    )
    return data["CH4"].rename("obs")


@fips_cache("prior")
def get_prior(config: InversionConfig) -> pd.Series:
    """
    The prior flux (umol/m2/s) on the config's grid and flux times, named ``"prior"``.

    Parameters
    ----------
    config : InversionConfig
        The inversion.
    """
    from slv.inversion.priors import get_slv_prior

    prior = get_slv_prior(
        prior=config.prior,
        out_grid=config.grid,
        flux_times=config.flux_times,
        flux_freq=config.flux_freq,
        bbox=config.bbox,
        **config.prior_kwargs,
    )
    return prior.rename("prior")


@fips_cache("forward_operator", key=lambda config, obs: _footprint_key(config, obs))
def get_flux_jacobian(config: InversionConfig, obs: pd.Series) -> Operator:
    """
    The flux Jacobian from the PYSTILT footprints (cached as ``forward_operator``).

    Its rows are the receptors (``(obs_location, obs_time)``) with a footprint at the
    locations of ``obs``, the block ``concentration``; its columns the state grid's cells
    and flux times, the block ``flux``. ``config.stilt_project`` may name several
    projects (``config.stilt_projects``): the UOU and DAQ footprints live in one
    project and the TRAX ones in their own. Each project contributes the rows for the
    obs it has footprints for, and the rows are stacked into one Jacobian. All projects
    are aggregated onto the same state grid and flux time bins, so their columns line up.
    The cache key also sees the footprints (``jacobian._footprint_key``), so simulations run
    since a Jacobian was cached rebuild it.

    Parameters
    ----------
    config : InversionConfig
        The inversion.
    obs : pd.Series
        The obs, indexed by ``(obs_location, obs_time)``; only the locations are read.
    """
    obs_locations = set(obs.index.get_level_values("obs_location"))
    parts: list[tuple[Path, Operator]] = []
    for project in config.stilt_projects:
        H = _project_jacobian(config, project, obs_locations)
        if H is not None:
            parts.append((project, H))
    if not parts:
        raise ValueError(
            f"None of the STILT projects {[str(p) for p in config.stilt_projects]} "
            "has simulations matching the obs."
        )
    if len(parts) == 1:
        return parts[0][1]
    return stack_jacobians(parts)


@fips_cache("prior_error")
def get_prior_error(config: InversionConfig, prior: pd.Series) -> Covariance:
    """
    The prior flux error covariance on the labels of ``prior``, the block ``flux``.

    See :func:`~slv.inversion.covariances.build_prior_error`. A bias block is added by
    :func:`build_problem`, per run.

    Parameters
    ----------
    config : InversionConfig
        The inversion.
    prior : pd.Series
        The flux prior, as :func:`get_prior` gives it.
    """
    return build_prior_error(
        prior,
        base_std=config.prior_base_std,
        std_frac=config.prior_std_frac,
        time_scale=config.prior_time_scale,
        spatial_scale=config.prior_spatial_scale,
    )


@fips_cache("constant")
def get_constant(config: InversionConfig, obs: pd.Series) -> pd.Series:
    """
    Background concentration for each obs (``config.background``), named ``"background"``.

    Obs whose background is missing (outside the ct_stilt product, rolling-baseline
    gaps) are left out rather than filled; :func:`build_problem` drops those obs.

    Parameters
    ----------
    config : InversionConfig
        The inversion.
    obs : pd.Series
        The obs, indexed by ``(obs_location, obs_time)``.
    """
    obs_times = obs.index.get_level_values("obs_time").unique()
    data = get_slv_background(
        background=config.background,
        obs_times=obs_times,
        sites=config.sites,
        site_config=config.site_config,
        time_range=config.flux_window,
        filter_pcaps=config.filter_pcaps,
        workers=config.workers,
        utc_offset=config.utc_offset,
        **config.background_kwargs,
    )

    # Align background to obs index
    data = (
        obs.to_frame("obs")
        .reset_index()
        .join(data, on="obs_time")
        .set_index(["obs_location", "obs_time"])["concentration"]
    )
    return data.dropna().rename("background")


def filter_state_space(config: InversionConfig, obs: pd.Series) -> pd.Series:
    """
    Trim the obs to ``config.flux_window`` (``tend`` excluded), in UTC and in local time.

    The readers include the obs at ``tend``. An obs whose local day is outside the range
    (at 00 UTC on ``tstart`` with ``utc_offset=-8``, 16:00 the local day before) is
    dropped: it would be a day of its own, with no bias interval. The obs within one
    footprint length (:func:`~slv.inversion.jacobian.footprint_hours`) after ``tstart`` are dropped too: the
    footprint's hours before ``tstart`` have no flux interval and are left out of the
    Jacobian, so such an obs would lose part of its sensitivity and fit the first
    interval to a model that sees too little of the enhancement. The obs of sparse flux
    intervals (``config.min_obs_per_interval``) are dropped later, by
    :func:`build_problem`, once the obs without a background or a footprint are gone.

    Parameters
    ----------
    config : InversionConfig
        The inversion.
    obs : pd.Series
        The obs, indexed by ``(obs_location, obs_time)``.
    """
    tstart, tend = config.flux_window
    obs_times = obs.index.get_level_values("obs_time")
    first = tstart + pd.Timedelta(hours=footprint_hours(config))
    local = local_time(obs_times, config.utc_offset)
    in_range = (
        (obs_times >= tstart) & (obs_times < tend) & (local >= tstart) & (local < tend)
    )
    kept = in_range & (obs_times >= first)
    if (in_range & ~kept).any():
        print(
            f"  Dropping {int((in_range & ~kept).sum())} obs before {first} "
            "(tstart plus the footprint length)"
        )
    return obs[kept]


def _drop_sparse_intervals(config: InversionConfig, obs: pd.Series) -> pd.Series:
    """
    The obs of the flux intervals that have at least ``config.min_obs_per_interval`` of
    them (the interval's fluxes stay in the state, constrained by the prior alone).
    """
    if config.min_obs_per_interval <= 1:
        return obs
    # the flux intervals themselves, closed on the left: an obs at 00:00 on the first of
    # a month counts for that month
    interval = pd.Index(
        pd.cut(obs.index.get_level_values("obs_time"), bins=config.flux_time_bins)
    )
    counts = (
        pd.Series(1, index=obs.index)
        .groupby(interval, observed=True)
        .transform("count")
    )
    sparse = (counts < config.min_obs_per_interval).to_numpy()
    if sparse.any():
        print(
            f"  Dropping {int(sparse.sum())}/{len(obs)} obs in flux intervals with "
            f"fewer than {config.min_obs_per_interval} obs"
        )
    return obs[~sparse]


def get_bias(config: InversionConfig, obs_space: Space) -> tuple[Vector, Operator]:
    """
    The bias block: one unknown offset per group of obs, by ``config.bias_grouping``.

    The intervals are ``config.bias_time_bins`` (the flux intervals unless
    ``config.bias_freq`` is set). ``None`` or ``"time"``: one per interval, shared by
    every site; ``"site"``: per interval and site; ``"site_group"``: per interval and
    site organization. A mobile receptor belongs to its mobile site (:func:`~slv.inversion.data.obs_sites`).
    The obs locations are the Jacobian's rows, already named by site where
    ``config.location_site_map`` maps them. Only groups with obs get an offset; each is
    labeled by its interval's start (``obs_time``) and its site (``obs_location``) or
    organization (``site_group``). Built every run from the obs, which change with the
    obs filters the cache key leaves out; its prior std is :func:`get_bias_std`.

    Parameters
    ----------
    config : InversionConfig
        The inversion.
    obs_space : Space
        The obs space, with the block ``concentration`` indexed by ``(obs_location,
        obs_time)``.

    Returns
    -------
    prior : Vector
        Zeros, the one block ``bias``.
    forward : Operator
        The obs-by-bias block of the forward operator (1 where an obs has the offset).
    """
    grouping = config.bias_grouping
    by: list[Any] = [config.bias_time_bins.rename("obs_time")]
    if grouping in ("site", "site_group"):
        locations = obs_space.select("concentration").get_level_values("obs_location")
        unique = locations.unique()
        sites = obs_sites(config, unique)
        if grouping == "site":
            by.append(pd.Series(sites, index=unique, name="obs_location"))
        else:
            organization = config.site_config.organization.to_dict()
            groups = [organization.get(site, "unknown") for site in sites]
            by.append(pd.Series(groups, index=unique, name="site_group"))
    elif grouping not in (None, "time"):
        raise ValueError(
            f"Unknown bias_grouping: {grouping}. "
            f"Expected None, 'time', 'site', or 'site_group'"
        )
    return fips.bias_block(obs_space, by=by, block="bias")


def get_bias_std(config: InversionConfig, bias: Vector) -> float | pd.Series | None:
    """
    The prior std of each offset in the bias block ``bias`` (from :func:`get_bias`).

    ``config.bias_std`` itself when it is one number. When it is a Series of std by
    the local date each interval starts on, each offset takes its interval's value
    (every site's offset in an interval the same one), as a Series on the block's
    labels (the intervals' starts in UTC,
    :attr:`~slv.inversion.config.InversionConfig.bias_time_bins`). ``None`` when
    ``config.bias_std`` is ``None`` (no bias block).

    Parameters
    ----------
    config : InversionConfig
        The inversion.
    bias : Vector
        The bias prior from :func:`get_bias`.

    Raises
    ------
    ValueError
        If an interval that has an offset (it has obs) has no std in
        ``config.bias_std``: fill those intervals (e.g. with a typical value) or drop
        their obs; the std is never made up here.

    Examples
    --------
    One offset a local day, shared by both sites; the obs are on January 1 and 3 (12-14
    local time at the default ``utc_offset=-7``):

    >>> import pandas as pd
    >>> from fips import Space
    >>> from slv.inversion import InversionConfig
    >>> from slv.inversion.pipelines import get_bias, get_bias_std
    >>> times = pd.to_datetime(
    ...     ["2020-01-01 20:00", "2020-01-01 21:00", "2020-01-03 20:00"]
    ... )
    >>> obs = pd.MultiIndex.from_arrays(
    ...     [["wbb", "trx01", "wbb"], times], names=["obs_location", "obs_time"]
    ... )
    >>> days = pd.date_range("2020-01-01", periods=3)
    >>> std = pd.Series([0.01, 0.02, 0.03], index=days)
    >>> config = InversionConfig(
    ...     tstart="2020-01-01",
    ...     tend="2020-02-01",
    ...     sites=["wbb", "trx01"],
    ...     bias_freq="D",
    ...     bias_std=std,
    ... )
    >>> prior, forward = get_bias(config, Space({"concentration": obs}))
    >>> get_bias_std(config, prior).round(3).tolist()
    [0.01, 0.03]
    """
    std = config.bias_std
    if not isinstance(std, pd.Series):
        return std
    labels = bias.space.select("bias")
    starts = local_time(labels.get_level_values("obs_time"), config.utc_offset)
    missing = starts[~starts.isin(std.index)].unique().sort_values()
    if len(missing):
        raise ValueError(
            f"bias_std has no std for {len(missing)} bias interval(s) that have obs "
            f"(e.g. {list(missing[:3].astype(str))}); give every interval that has obs "
            "a std, or drop its obs."
        )
    return pd.Series(std.reindex(starts).to_numpy(), index=labels, name="bias_std")


@one_run()
def build_problem(config: InversionConfig) -> Problem:
    """
    The fips problem for ``config``: every component loaded or built, then put together.

    Steps: the obs, prior and background (:func:`get_obs`, :func:`get_prior`,
    :func:`get_constant`); :func:`filter_state_space`; the flux Jacobian
    (:func:`get_flux_jacobian`), checked to cover the prior's cells
    (:func:`~slv.inversion.coverage.check_state_cells`); the prior error; the obs without
    a background are dropped; the obs whose receptor has no footprint are dropped too (a
    receptor with an empty footprint has a row of zeros and keeps its obs;
    :func:`~slv.inversion.jacobian.project_jacobian`); then the obs of the flux intervals left with fewer than
    ``config.min_obs_per_interval`` obs; the model-data mismatch on the obs that are left
    (with ``config.plot_diagnostics``, each component's RMS std is plotted, on a cache hit
    too); the bias block when ``config.bias_std`` is set; and the means of the obs over
    ``config.aggregate_obs`` (a local day) when it is set. The Jacobian's rows for the obs are
    placed on them, and the float labels are rounded to :data:`~slv.inversion.jacobian.LABEL_DECIMALS`.

    Parameters
    ----------
    config : InversionConfig
        The inversion's settings.

    Returns
    -------
    Problem
        The state has the block ``flux`` (and ``bias``), the obs the block
        ``concentration``; the background is the offset.
    """
    step_start = time.perf_counter()
    print("Loading observations...")
    obs = get_obs(config)
    print(f"Observations loaded in {time.perf_counter() - step_start:.2f}s")

    step_start = time.perf_counter()
    print("Loading prior...")
    full_prior = get_prior(config)
    print(f"Prior loaded in {time.perf_counter() - step_start:.2f}s")

    step_start = time.perf_counter()
    print("Loading constant term (if any)...")
    constant = get_constant(config, obs)
    print(f"Constant term loaded in {time.perf_counter() - step_start:.2f}s")

    step_start = time.perf_counter()
    print("Optionally, filtering state space...")
    obs = filter_state_space(config, obs)
    print(
        f"Optionally, state space filtered in {time.perf_counter() - step_start:.2f}s"
    )

    step_start = time.perf_counter()
    print("Building forward operator...")
    jacobian = get_flux_jacobian(config, obs)
    check_state_cells(full_prior.index, jacobian.cols.index)
    print(f"Forward operator built in {time.perf_counter() - step_start:.2f}s")

    prior = full_prior.set_axis(rounded(full_prior.index))
    step_start = time.perf_counter()
    print("Building prior error covariance...")
    prior_error = get_prior_error(config, prior)
    print(f"Prior error covariance built in {time.perf_counter() - step_start:.2f}s")

    # The obs whose background is missing are dropped rather than given a zero one
    have_bg = obs.index.isin(constant.index)
    if not have_bg.all():
        print(
            f"  Dropping {int((~have_bg).sum())}/{len(have_bg)} obs "
            "with missing background"
        )
        obs = obs[have_bg]
    # The obs whose receptor has no footprint (not run, or failed) are dropped: a row
    # of zeros would say they saw no emissions
    receptors = jacobian.rows.select("concentration")
    have_footprint = obs.index.isin(receptors)
    if not have_footprint.all():
        print(
            f"  Dropping {int((~have_footprint).sum())}/{len(have_footprint)} obs "
            "whose receptor has no footprint"
        )
        obs = obs[have_footprint]
    # counted on the obs that are left, so an interval keeps no fewer than the threshold
    obs = _drop_sparse_intervals(config, obs)

    step_start = time.perf_counter()
    print("Building model-data mismatch covariance...")
    sites = obs_sites(config, obs.index.get_level_values("obs_location"))
    mdm = get_modeldata_mismatch(
        config,
        obs,
        prior=full_prior,
        jacobian=jacobian,
        constant=constant,
        obs_sites=sites,
    )
    if config.plot_diagnostics:
        # drawn here, not in the cached function, so it appears on a cache hit too
        components = mdm_components(
            config,
            obs,
            prior=full_prior,
            jacobian=jacobian,
            constant=constant,
            obs_sites=sites,
        )
        space = _local_obs_space(config, obs)
        viz.plot_mdm_components({k: m.build(space) for k, m in components.items()})
    print(
        "Model-data mismatch covariance built in "
        f"{time.perf_counter() - step_start:.2f}s"
    )

    obs_vector = Vector.from_series(obs, block="concentration")
    state = Vector.from_series(prior, block="flux")
    offset = Vector.from_series(constant.reindex(obs.index), block="concentration")
    in_obs = receptors.isin(obs.index)
    blocks: dict[tuple[str, str], Any] = {
        ("concentration", "flux"): (
            jacobian.sparse()[in_obs],
            receptors[in_obs],
            rounded(jacobian.cols.select("flux")),
        )
    }
    prior_cov: Any = prior_error
    if config.bias_std is not None:
        bias_prior, bias_forward = get_bias(config, obs_vector.space)
        state = Vector.from_blocks({"flux": state, "bias": bias_prior}, name="prior")
        blocks[("concentration", "bias")] = bias_forward
        bias_std = get_bias_std(config, bias_prior)
        assert bias_std is not None  # `config.bias_std` is not None in this branch
        prior_cov = Covariance.block_diag(
            flux=prior_error,
            bias=Independent().with_std(bias_std),
        )
    problem = Problem(
        prior=state,
        prior_cov=prior_cov,
        obs=obs_vector,
        obs_cov=mdm,
        forward=Operator.from_blocks(
            blocks, rows=obs_vector.space, cols=state.space, name="forward_operator"
        ),
        offset=offset,
    )

    step_start = time.perf_counter()
    print("Optionally, aggregating observation space (if needed)...")
    if config.aggregate_obs:
        freq = config.aggregate_obs
        if not isinstance(freq, str):
            raise TypeError(
                f"aggregate_obs is a pandas frequency such as '1D', got {freq!r}."
            )
        levels = [n for n in obs.index.names if n != "obs_time"]
        # periods of local time (a day is 07-07 UTC at UTC-7), labeled by their UTC
        # start; pandas moves only days and hours, so a week or month stays UTC
        fixed = isinstance(to_offset(freq), pd.offsets.Tick | pd.offsets.Day)
        local = pd.Timedelta(hours=-config.utc_offset) if fixed else None
        W = fips.aggregate.mean(
            problem.obs.space,
            by=[*levels, pd.Grouper(level="obs_time", freq=freq, offset=local)],
            blocks="concentration",
        )
        problem = problem.aggregate(W)
    print(
        "Optionally, observation space aggregated in "
        f"{time.perf_counter() - step_start:.2f}s"
    )
    return problem


def run(config: InversionConfig, problem: Problem | None = None) -> Posterior:
    """
    Build the problem, solve it, summarize and plot.

    Steps: :func:`build_problem` (cached components), the Jacobian coverage filter when
    ``config.jacobian_coverage_percentile`` is set (the poorly covered cells are held at
    their prior: :func:`~slv.inversion.coverage.covered_state`), the solve
    (``config.gamma`` scales the obs error), :func:`~slv.inversion.report.summarize`,
    then the plots the config turns on.

    Parameters
    ----------
    config : InversionConfig
        The inversion.
    problem : Problem, optional
        The problem to solve; :func:`build_problem` of ``config`` by default. Pass the
        one you built to keep the whole state: with the coverage filter on, the
        posterior's problem holds only the kept cells, and
        ``post.estimate.combine_first(problem.prior)`` is the estimate on every cell.

    Returns
    -------
    Posterior
        The solution; ``post.problem`` is the problem that was solved. Its ``attrs``
        is :func:`~slv.inversion.provenance.record` of ``config``: the versions of
        slv, fips, pystilt, lair and uataq, and the config as JSON. fips's Posterior
        has no ``attrs``; this one is slv's, so it is not kept by pickling the
        posterior or by ``with_gamma`` and ``with_data``.
    """
    total_start = time.perf_counter()
    print("Getting problem inputs...")
    if problem is None:
        problem = build_problem(config)
    print(f"Inputs prepared in {time.perf_counter() - total_start:.2f}s")

    solved = problem
    if config.jacobian_coverage_percentile is not None:
        step_start = time.perf_counter()
        print("Filtering cells by Jacobian coverage...")
        keep = covered_state(problem, config.jacobian_coverage_percentile)
        if len(keep) < len(problem.prior):
            solved = problem.restrict(keep)
        print(f"Cells filtered in {time.perf_counter() - step_start:.2f}s")

    if config.plot_inputs:
        step_start = time.perf_counter()
        report.plot_inputs(config, problem, solved)
        print(f"Inputs plotted in {time.perf_counter() - step_start:.2f}s")

    print("Solving...")
    step_start = time.perf_counter()
    if config.gamma is None:
        post = fips.solve(solved)
    else:
        post = fips.solve(solved, gamma=config.gamma)
    print(f"Solve completed in {time.perf_counter() - step_start:.2f}s")
    # fips's Posterior has no place for metadata, so ``attrs`` is slv's own attribute
    # pyrefly: ignore[missing-attribute]
    post.attrs = provenance.record(config)

    print("Calculating summary...")
    step_start = time.perf_counter()
    report.summarize(config, post, problem)
    print(f"Summary calculated in {time.perf_counter() - step_start:.2f}s")

    if config.plot_results:
        step_start = time.perf_counter()
        report.plot_results(config, post, problem)
        print(f"Results plotted in {time.perf_counter() - step_start:.2f}s")

    if config.plot_diagnostics:
        step_start = time.perf_counter()
        report.plot_diagnostics(config, post, problem)
        print(f"Diagnostics plotted in {time.perf_counter() - step_start:.2f}s")

    print(f"Total pipeline time: {time.perf_counter() - total_start:.2f}s")
    return post
