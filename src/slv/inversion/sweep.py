"""
Parameter sweep harness for SLV methane inversions.

Run many inversion configurations (:func:`~slv.inversion.pipelines.run`)
in one pass, collect goodness-of-fit metrics (targeting reduced chi² ≈ 1), and
analyse which parameter combinations produce stable, well-fitting inversions.

Quick start — single-node sweep
--------------------------------
.. code-block:: python

    from slv.inversion.sweep import Sweep, SweepResults

    # Create and run a parameter sweep
    sweep = Sweep(
        cache="/scratch/my_sweep/cache",
        prior_base_std=[0.01, 0.019, 0.03],
        prior_std_frac=[0.3, 0.5, 0.7],
        prior_time_scale=["16d", "32d", "64d"],
        mdm_config=[
            {},  # all defaults
            {"transport": {"fraction": 0.6}},
            {"transport": {"fraction": 1.0}},
        ],
    )
    # 3 × 3 × 3 × 3 = 81 configs
    results = sweep.run(results_dir="/scratch/my_sweep", n_jobs=8)

    best = results.best(tol=0.1)  # chi² ∈ [0.9, 1.1]
    results.plot_chi2("cfg_prior_base_std")
    cfg, pipeline = results.to_config(best.iloc[0])

SLURM job-array usage
----------------------
.. code-block:: bash

    # 1. Generate the grid without running (n_jobs=0)
    python -c "
    from slv.inversion.sweep import Sweep
    sweep = Sweep(cache='/scratch/sweep/cache', ...)
    sweep.run(results_dir='/scratch/sweep', n_jobs=0)
    "

    # 2. Submit one job per config
    sbatch --array=0-80 job.sh

    # job.sh:
    # python -c "
    # from slv.inversion.sweep import run_sweep_job
    # run_sweep_job('/scratch/sweep')
    # "
"""

from __future__ import annotations

import contextlib
import dataclasses
import fcntl
import hashlib
import importlib
import itertools
import json
import logging
import os
import sys
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fips import Posterior, Problem
from joblib import Parallel, delayed

from slv._files import replacing
from slv.inversion import pipelines
from slv.inversion.config import InversionConfig
from slv.inversion.provenance import VERSION_COLUMNS, to_json, version_columns
from slv.inversion.report import domain_totals, fit_metrics

#: A pipeline: the function that solves one config, as :func:`~slv.inversion.pipelines.run`.
Pipeline = Callable[[InversionConfig], Posterior]

logger = logging.getLogger(__name__)

#: Fields added after sweeps were run, left out of config_id while at their default, so
#: a config that does not use them keeps the id it had before they existed.
_LATER_FIELD_DEFAULTS: dict[str, Any] = {"bias_freq": None}

#: Fields that no longer exist, still hashed into config_id at the value they always had,
#: so that a sweep finished before they were deleted finds its configs by their old ids.
_DELETED_FIELD_VALUES: dict[str, Any] = {"sparse_jacobian": True}

# Fields excluded from config_id and swept_params capture (non-scientific)
_NON_SCIENTIFIC_FIELDS = frozenset(
    {
        "cache",
        "cache_overwrite",
        "tiler",
        "tiler_zoom",
        "plot_inputs",
        "plot_results",
        "plot_diagnostics",
        "stilt_project",
        "num_processes",
    }
)


#: Columns of every results row, success or error, in this order; the ``cfg_*``
#: columns follow. Rows are appended to the CSV by position, so they must agree.
_RESULT_COLUMNS = (
    "config_id",
    "error",
    "warning",
    "runtime_seconds",
    "reduced_chi2",
    "chi2_distance",
    "DOFS",
    "uncertainty_reduction",
    "prior_total_Gg_per_yr",
    "posterior_total_Gg_per_yr",
    "flux_change_pct",
    "prior_conc_rmse",
    "posterior_conc_rmse",
    "prior_conc_mean_bias",
    "posterior_conc_mean_bias",
    "prior_enh_r2",
    "posterior_enh_r2",
    "prior_enh_corr2",
    "posterior_enh_corr2",
    "n_obs",
    "n_state",
    *VERSION_COLUMNS,
)


# ---------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------


def _cfg_columns(config: InversionConfig, swept_params: list[str] | None) -> dict:
    """
    Config values as ``cfg_*`` columns (all scientific fields when *swept_params*
    is None); dicts and lists are JSON-encoded so they survive a CSV round-trip.
    """
    if swept_params is None:
        swept_params = [
            f.name
            for f in dataclasses.fields(config)
            if f.name not in _NON_SCIENTIFIC_FIELDS
        ]
    cols = {}
    for p in swept_params:
        val = getattr(config, p, None)
        if isinstance(val, (dict, list, pd.Series)):
            val = json.dumps(to_json(val), sort_keys=True)
        cols[f"cfg_{p}"] = val
    return cols


def _error_row(
    cid: str, exc: Exception, config: InversionConfig, swept_params: list[str] | None
) -> dict[str, Any]:
    """A results row for a failed run: the full column set with empty metrics."""
    row: dict[str, Any] = dict.fromkeys(_RESULT_COLUMNS)
    row.update(config_id=cid, error=str(exc), **version_columns())
    row.update(_cfg_columns(config, swept_params))
    return row


@contextlib.contextmanager
def _locked(csv_path: Path):
    """
    Hold an exclusive lock on ``<csv>.lock`` for the block.

    Sweep jobs on several nodes write one results CSV; without the lock two first
    writes, or an append during the rewrite below, lose a row.
    """
    with open(csv_path.with_name(csv_path.name + ".lock"), "a") as lock:
        fcntl.lockf(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.lockf(lock, fcntl.LOCK_UN)


def _done_ids(csv_path: Path) -> set[str]:
    """
    The ``config_id`` of every row in the results CSV that did not fail.

    A config whose row has an ``error`` is run again on resume: the error may have been
    transient (a node out of memory, a file system hiccup).
    """
    if not csv_path.exists():
        return set()
    with _locked(csv_path):
        existing = pd.read_csv(csv_path, dtype={"config_id": str})
    if "config_id" not in existing.columns:
        return set()
    if "error" in existing.columns:
        existing = existing[existing["error"].isna()]
    return set(existing["config_id"].dropna())


def _append_row(csv_path: Path, row: dict | None) -> None:
    """
    Append one row to the results CSV, lined up with the columns already there.

    ``to_csv(mode="a")`` writes by position, so a row whose keys differ from the
    header would land its values under the wrong columns. A row with a column the
    file lacks (e.g. a CSV written before the column existed) rewrites the file with
    the wider header. The file is locked while it is read and written (see
    :func:`_locked`).
    """
    if row is None:
        return
    with _locked(csv_path):
        _write_row(csv_path, pd.DataFrame([row]))


def _write_row(csv_path: Path, new: pd.DataFrame) -> None:
    """The write :func:`_append_row` does under its lock."""
    if not csv_path.exists():
        new.to_csv(csv_path, index=False)
        return
    header = pd.read_csv(csv_path, nrows=0).columns.tolist()
    if set(new.columns) - set(header):
        pd.concat([pd.read_csv(csv_path), new]).to_csv(csv_path, index=False)
    else:
        new.reindex(columns=header).to_csv(
            csv_path, mode="a", header=False, index=False
        )


def _import_pipeline(name: str) -> Pipeline:
    """The pipeline function a grid names by its dotted path (``module.function``)."""
    module_path, func_name = name.rsplit(".", 1)
    return getattr(importlib.import_module(module_path), func_name)


def _config_from_fields(fields: dict[str, Any]) -> InversionConfig:
    """An :class:`InversionConfig` from a grid entry's ``fields`` (the tiler is not kept)."""
    valid = {f.name for f in dataclasses.fields(InversionConfig) if f.name != "tiler"}
    return InversionConfig(**{k: v for k, v in fields.items() if k in valid})


def _solve(pipeline: Pipeline, config: InversionConfig) -> tuple[Posterior, Problem]:
    """
    Solve one config; return the posterior and the whole problem it was given.

    The default pipeline, :func:`~slv.inversion.pipelines.run`, is handed the problem
    :func:`~slv.inversion.pipelines.build_problem` builds, so that the domain totals
    (:func:`collect_metrics`) count the cells the coverage filter holds at the prior.
    Any other pipeline returns only its posterior, so its totals cover ``post.problem``.
    """
    if pipeline is pipelines.run:
        problem = pipelines.build_problem(config)
        return pipelines.run(config, problem), problem
    post = pipeline(config)
    return post, post.problem


# ---------------------------------------------------------------------------
# Config identification
# ---------------------------------------------------------------------------


def config_id(config: InversionConfig) -> str:
    """
    Return a stable 16-char hex identifier for a config.

    Excludes non-scientific fields (cache paths, plotting flags, etc.) so that
    changing only where to write outputs does not produce a new ID, and a field added
    later while it is at its default (``_LATER_FIELD_DEFAULTS``), so that a config that
    does not use it keeps the ID it had before.
    """
    fields = {
        f.name: getattr(config, f.name)
        for f in dataclasses.fields(config)
        if f.name not in _NON_SCIENTIFIC_FIELDS
    }
    for name, default in _LATER_FIELD_DEFAULTS.items():
        if fields[name] == default:
            del fields[name]
    fields.update(_DELETED_FIELD_VALUES)
    serialized = json.dumps(to_json(fields), sort_keys=True)
    return hashlib.sha256(serialized.encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Sweep class
# ---------------------------------------------------------------------------


class Sweep:
    """
    Object-oriented interface for parameter sweeps.

    Examples
    --------
    **Basic usage:**

    .. code-block:: python

        sweep = Sweep(
            cache="./cache",
            base_config=base,
            prior_base_std=[0.01, 0.02],
            gamma=[1.0, 3.0],
        )
        results = sweep.run(results_dir="./my_sweep", n_jobs=40)
        post = sweep.get_posterior(results.best().iloc[0]["config_id"])

    **Resume/merge with existing grid:**

    .. code-block:: python

        sweep = Sweep(
            cache="./cache",
            grid_path="./my_sweep/sweep_grid.json",  # Load existing
            prior_base_std=[0.03, 0.04],  # Add new configs
        )
        results = sweep.run(results_dir="./my_sweep", n_jobs=40, resume=True)

    **SLURM job array:**

    .. code-block:: python

        # Generate grid without running
        sweep = Sweep(cache="./cache", prior_base_std=[...], ...)
        sweep.run(results_dir="./my_sweep", n_jobs=0)

        # Submit SLURM job array (uses run_sweep_job)
        # sbatch --array=0-N job.sh
    """

    def __init__(
        self,
        cache: str | Path,
        pipeline: Pipeline = pipelines.run,
        base_config: InversionConfig | None = None,
        grid_path: str | Path | None = None,
        **sweep_kwargs: list[Any],
    ):
        """
        Initialize sweep with configs.

        Parameters
        ----------
        cache :
            Cache directory for inversion components.
        pipeline :
            The function that solves one config (``InversionConfig -> Posterior``);
            :func:`slv.inversion.pipelines.run` by default. It must be importable by
            name (a module-level function), so the grid can name it. With another
            pipeline the domain totals cover only the cells it solved
            (``post.problem``): the sweep cannot see the cells it left out.
        base_config :
            Base configuration for all configs.
        grid_path :
            Optional path to existing grid JSON. If provided, configs are loaded
            from the grid and merged with any new configs from ``**sweep_kwargs``.
        **sweep_kwargs :
            The values to sweep, a list, tuple or array per field (e.g.
            ``prior_base_std=[0.01, 0.02]``). A string or a dict is not a list of
            values: one value is written ``prior_time_scale=["32d"]``.

        Raises
        ------
        ValueError
            If a swept name is not an :class:`InversionConfig` field, if its values
            are not a non-empty list, tuple or array, or if it is a field that
            :func:`config_id` leaves out (``cache``, ``stilt_project``,
            ``num_processes``, the tiler and plot settings): its values would all get
            one id and run as one config. To compare STILT projects, run one sweep per
            project, each with its own ``results_dir``.
        """
        self.cache = Path(cache)
        self.pipeline = pipeline
        self.base_config = base_config
        self.sweep_kwargs = sweep_kwargs

        self.configs: list[tuple[InversionConfig, Pipeline]] = []
        self._config_map: dict[str, tuple[InversionConfig, Pipeline]] = {}

        self._build_configs(grid_path)

    def _build_configs(self, grid_path: str | Path | None) -> None:
        """Build configs from grid (if exists) and/or sweep_kwargs."""
        existing_ids: set[str] = set()

        # Load from existing grid if provided
        if grid_path:
            grid_path = Path(grid_path)
            if grid_path.exists():
                with open(grid_path) as f:
                    grid = json.load(f)

                for entry in grid:
                    cfg = _config_from_fields(entry["fields"])
                    pipeline = _import_pipeline(entry["pipeline"])

                    cid = config_id(cfg)
                    self.configs.append((cfg, pipeline))
                    self._config_map[cid] = (cfg, pipeline)
                    existing_ids.add(cid)

                print(f"Loaded {len(grid)} configs from {grid_path}")

        # Generate new configs from sweep_kwargs
        if self.sweep_kwargs:
            # Validate sweep parameters are InversionConfig fields
            valid_fields = {f.name for f in dataclasses.fields(InversionConfig)}
            unknown = set(self.sweep_kwargs.keys()) - valid_fields
            if unknown:
                raise ValueError(
                    f"Unknown InversionConfig field(s): {', '.join(sorted(unknown))}"
                )
            # config_id leaves these out, so the values would collapse into one config
            unswept = sorted(set(self.sweep_kwargs) & _NON_SCIENTIFIC_FIELDS)
            if unswept:
                raise ValueError(
                    f"Cannot sweep {', '.join(unswept)}: config_id leaves it out, so its "
                    "values would collapse into one config. Run one sweep per value, each "
                    "with its own results_dir."
                )
            for name, values in self.sweep_kwargs.items():
                if (
                    not isinstance(values, (list, tuple, np.ndarray))
                    or len(values) == 0
                ):
                    raise ValueError(
                        f"{name}={values!r}: give a non-empty list, tuple or array of the "
                        f"values to sweep ({name}=[value] for one value)."
                    )

            # Cartesian product of sweep parameters
            base_fields = (
                {
                    f.name: getattr(self.base_config, f.name)
                    for f in dataclasses.fields(self.base_config)
                }
                if self.base_config
                else {}
            )

            param_names = list(self.sweep_kwargs.keys())
            param_values = list(self.sweep_kwargs.values())

            added = 0
            for combo in itertools.product(*param_values):
                overrides = dict(zip(param_names, combo, strict=True))
                all_fields: dict[str, Any] = {
                    **base_fields,
                    **overrides,
                    "cache": str(self.cache),
                }
                cfg = InversionConfig(
                    **{k: v for k, v in all_fields.items() if k in valid_fields}
                )

                cid = config_id(cfg)
                if cid not in existing_ids:
                    self.configs.append((cfg, self.pipeline))
                    self._config_map[cid] = (cfg, self.pipeline)
                    existing_ids.add(cid)
                    added += 1

            if added > 0:
                print(f"Added {added} new configs from sweep parameters")

        if not self.configs:
            raise ValueError(
                "No configs to sweep. Provide either grid_path or **sweep_kwargs."
            )

        print(f"Sweep initialized with {len(self.configs)} total configs")

    def run(
        self,
        results_dir: str | Path,
        n_jobs: int = 1,
        swept_params: list[str] | None = None,
        resume: bool = True,
        config_ids: list[str] | None = None,
    ) -> SweepResults:
        """
        Run the sweep.

        Parameters
        ----------
        results_dir :
            Directory for results CSV and grid JSON. A grid already there keeps its
            configs at their indices; the ones it lacks are added after them.
        n_jobs :
            Number of parallel workers (0 = write grid only, no runs).
        swept_params :
            Config fields to capture as columns. None = all scientific fields.
        resume :
            Skip the configs that already have a row without an error in the results
            CSV; a config whose run failed is run again.
        config_ids :
            Optional list of config IDs to run. If None, run all configs.
            Use this to run a random sample of the full sweep.

        Returns
        -------
        SweepResults wrapping the output CSV.
        """
        results_dir = Path(results_dir)
        results_dir.mkdir(parents=True, exist_ok=True)
        csv_path = results_dir / "sweep_results.csv"
        grid_path = results_dir / "sweep_grid.json"

        # Write grid for SLURM compatibility
        self._write_grid(grid_path)

        if n_jobs == 0:
            print("n_jobs=0: grid written, no runs executed.")
            return SweepResults(csv_path)

        # Determine which configs still need to run
        done_ids: set[str] = set()
        if resume and csv_path.exists():
            done_ids = _done_ids(csv_path)
            skipped = sum(1 for cfg, _ in self.configs if config_id(cfg) in done_ids)
            remaining = len(self.configs) - skipped
            print(f"Resuming: {skipped} already done, {remaining} remaining.")

        # Filter by config_ids if provided
        target_ids = set(config_ids) if config_ids is not None else None
        if target_ids is not None:
            print(f"Targeting {len(target_ids)} specific config IDs")

        pending = [
            (cfg, pipeline, str(results_dir), swept_params, n_jobs > 1)
            for cfg, pipeline in self.configs
            if config_id(cfg) not in done_ids
            and (target_ids is None or config_id(cfg) in target_ids)
        ]

        if not pending:
            print("All configs already completed.")
            return SweepResults(csv_path)

        # Run sweep (sequential or parallel)
        if n_jobs == 1:
            print("Running sweep sequentially (n_jobs=1)...")
            try:
                from tqdm import tqdm

                iterator = tqdm(pending, desc="Sweep", unit="run")
            except ImportError:
                iterator = iter(pending)
            for args in iterator:
                _append_row(csv_path, self._run_single(args))
        else:
            print(
                f"Running sweep in parallel (n_jobs={n_jobs}). "
                f"Output suppressed - check errors.log for failures."
            )
            # Use loky backend for robust nested parallelism; rows are written as each
            # run finishes, so one slow config does not hold back the others' rows
            rows = Parallel(
                n_jobs=n_jobs, backend="loky", return_as="generator_unordered"
            )(delayed(self._run_single)(args) for args in pending)
            try:
                from tqdm import tqdm

                rows = tqdm(rows, total=len(pending), desc="Sweep", unit="run")
            except ImportError:
                pass
            for row in rows:
                _append_row(csv_path, row)

        print(f"Sweep complete. Results at {csv_path}")
        return SweepResults(csv_path)

    @staticmethod
    def _run_single(
        args: tuple[InversionConfig, Pipeline, str, list[str] | None, bool],
    ) -> dict[str, Any]:
        """
        Run one inversion and return a metrics dict.

        Catches all exceptions so a single failed run does not abort the whole sweep;
        its traceback goes to ``errors.log`` in the results folder. Used by
        :meth:`Sweep.run` and :func:`run_sweep_job`.
        """
        config, pipeline, results_dir, swept_params, suppress_output = args
        cid = config_id(config)

        # Suppress plots in sweep runs
        config.plot_inputs = False
        config.plot_results = False
        config.plot_diagnostics = False

        start = time.perf_counter()
        try:
            # Suppress stdout/stderr when running in parallel
            if suppress_output:
                with _suppress_output():
                    post, problem = _solve(pipeline, config)
            else:
                post, problem = _solve(pipeline, config)
            row = collect_metrics(
                post, config, swept_params=swept_params, problem=problem
            )
            row["runtime_seconds"] = round(time.perf_counter() - start, 1)
            return row
        except Exception as exc:
            tb = traceback.format_exc()
            # Log to file instead of printing full traceback
            error_log = Path(results_dir) / "errors.log"
            with open(error_log, "a") as f:
                f.write(f"\n{'=' * 60}\n")
                f.write(f"Config: {cid}\n")
                f.write(f"Error: {exc}\n")
                f.write(tb)
            logger.error(f"[{cid}] Run failed: {exc}")
            if not suppress_output:
                print(f"[{cid}] Error: {exc}")

            row = _error_row(cid, exc, config, swept_params)
            row["runtime_seconds"] = round(time.perf_counter() - start, 1)
            return row

    def _write_grid(self, path: Path) -> None:
        """
        Add this sweep's configs to the grid JSON for SLURM job arrays.

        The entries already in the grid keep their place, so a job array still running
        on it reads the same config at each index; this sweep's new configs follow.
        """
        with _locked(path):
            grid = json.loads(path.read_text()) if path.exists() else []
            known = {entry["config_id"] for entry in grid}
            for cfg, pipeline in self.configs:
                if config_id(cfg) in known:
                    continue
                fields = {
                    f.name: getattr(cfg, f.name)
                    for f in dataclasses.fields(cfg)
                    if f.name != "tiler"
                }
                grid.append(
                    {
                        "index": len(grid),
                        "config_id": config_id(cfg),
                        "pipeline": f"{pipeline.__module__}.{pipeline.__qualname__}",
                        "fields": to_json(fields),
                    }
                )
            with replacing(path) as tmp:
                tmp.write_text(json.dumps(grid, indent=2))

    def get_posterior(self, config_id: str) -> Posterior:
        """
        Reconstruct and run a single config by ID.

        Parameters
        ----------
        config_id :
            Config ID from results CSV.

        Returns
        -------
        The posterior the pipeline returns for that config.

        Raises
        ------
        ValueError
            If config_id not found in sweep.
        """
        if config_id not in self._config_map:
            raise ValueError(
                f"Config {config_id} not found in sweep. "
                f"Available IDs: {list(self._config_map.keys())[:10]}..."
            )

        cfg, pipeline = self._config_map[config_id]
        return pipeline(cfg)

    def __len__(self) -> int:
        """Return number of configs in sweep."""
        return len(self.configs)

    def __repr__(self) -> str:
        return f"Sweep({len(self)} configs, pipeline={self.pipeline.__name__})"


# ---------------------------------------------------------------------------
# Metrics extraction
# ---------------------------------------------------------------------------


def collect_metrics(
    post: Posterior,
    config: InversionConfig,
    swept_params: list[str] | None = None,
    problem: Problem | None = None,
) -> dict[str, Any]:
    """
    Extract goodness-of-fit and flux metrics from a solved inversion.

    The primary target metric is ``reduced_chi2`` — ideally close to 1.0,
    which indicates the error covariances are well-specified.

    The ``prior_*`` and ``posterior_*`` fit columns are the rows of
    :func:`~slv.inversion.report.fit_metrics`, the numbers
    :func:`~slv.inversion.report.summarize` prints: the root mean square
    (``*_conc_rmse``) and the mean (``*_conc_mean_bias``, **model minus
    observed**, positive when the model is above the observations) of the
    residual between the modeled concentration (``H x + background``) and the
    observed one, in the units of the observations; and two R² of the
    enhancement (observed concentration minus background): ``*_enh_r2``, the
    enhancement-variance R² ``1 - SS_res/SS_tot`` that paper 1 quotes, and
    ``*_enh_corr2``, the squared correlation, which ignores a bias or a scale.

    Parameters
    ----------
    post :
        The posterior the pipeline returned (:func:`~slv.inversion.pipelines.run`).
    config :
        :class:`InversionConfig` used for this run.
    swept_params :
        Config field names to capture as ``cfg_*`` columns in the output row.
        If *None*, all non-scientific fields are excluded and the rest included.
    problem :
        The whole problem the pipeline was given (``post.problem`` by default). The
        domain totals (``prior_total_Gg_per_yr``, ``posterior_total_Gg_per_yr``,
        ``flux_change_pct``) cover every cell of it, as
        :func:`~slv.inversion.report.summarize` does: with the coverage filter on
        (``config.jacobian_coverage_percentile``), the cells left out of the solve
        count at their prior. The totals are rates in Gg per year (the mass emitted
        from ``tstart`` to ``tend`` over that period in years of 365.25 days), so runs
        with another ``flux_freq`` or ``output_units`` compare. The fit columns and ``n_state`` are of the problem
        that was solved, ``post.problem``.

    Returns
    -------
    Flat :class:`dict` ready to append as a row to the results CSV. A metric that
    could not be computed is left empty and the reason is in the ``warning`` column;
    the run still counts as done (``error`` stays empty).
    """
    whole = post.problem if problem is None else problem
    problem = post.problem

    metrics: dict[str, Any] = dict.fromkeys(_RESULT_COLUMNS)
    metrics |= {
        "config_id": config_id(config),
        **version_columns(),
        # Primary chi² metric — target ≈ 1.0
        "reduced_chi2": float(post.reduced_chi2),
        "chi2_distance": abs(float(post.reduced_chi2) - 1.0),
        # Supplementary fit metrics
        "DOFS": float(post.dofs),
        "uncertainty_reduction": float(post.uncertainty_reduction),
    }
    prior_fluxes = problem.prior.to_series("flux").rename("prior")

    # Domain-integrated flux totals over every cell, the left-out ones at their prior:
    # one fixed unit, mass per year, so that no setting changes what the number means
    try:
        total_prior, total_posterior = domain_totals(
            config, post, whole, units="Gg/m2/s"
        )
        tstart, tend = config.time_range
        years = (tend - tstart) / pd.Timedelta(days=365.25)
        prior_total = float(total_prior.sum() / years)
        posterior_total = float(total_posterior.sum() / years)
        metrics["prior_total_Gg_per_yr"] = prior_total
        metrics["posterior_total_Gg_per_yr"] = posterior_total
        if prior_total != 0:
            metrics["flux_change_pct"] = (
                (posterior_total - prior_total) / prior_total * 100
            )
        else:
            metrics["flux_change_pct"] = None
    except Exception as exc:
        _warn(metrics, f"flux totals failed: {exc!r}")
        metrics["prior_total_Gg_per_yr"] = metrics["posterior_total_Gg_per_yr"] = None
        metrics["flux_change_pct"] = None

    # Fit to the observed concentrations, from the one helper the printed report uses
    try:
        fit = fit_metrics(post)
        for state in fit.index:
            for name, value in fit.loc[state].items():
                metrics[f"{state}_{name}"] = float(value)
        metrics["n_obs"] = int(len(problem.obs))
        metrics["n_state"] = int(len(prior_fluxes))
    except Exception as exc:
        _warn(metrics, f"concentration fit failed: {exc!r}")

    # Capture swept config field values as cfg_* columns
    metrics.update(_cfg_columns(config, swept_params))

    return metrics


def _warn(metrics: dict[str, Any], message: str) -> None:
    """Log ``message`` and add it to the row's ``warning`` column."""
    logger.warning("[%s] collect_metrics: %s", metrics["config_id"], message)
    metrics["warning"] = "; ".join(filter(None, [metrics.get("warning"), message]))


# ---------------------------------------------------------------------------
# Output suppression context manager
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _suppress_output():
    """Context manager to suppress stdout and stderr."""
    with open(os.devnull, "w") as devnull:
        old_stdout = sys.stdout
        old_stderr = sys.stderr
        try:
            sys.stdout = devnull
            sys.stderr = devnull
            yield
        finally:
            sys.stdout = old_stdout
            sys.stderr = old_stderr


# ---------------------------------------------------------------------------
# SLURM job-array entry point
# ---------------------------------------------------------------------------


def run_sweep_job(results_dir: str | Path) -> None:
    """
    Run a single config from a pre-serialised sweep grid (SLURM job arrays).

    Reads ``$SLURM_ARRAY_TASK_ID`` (falls back to ``--index`` CLI argument) to
    pick which config to run.  Writes one row to
    ``{results_dir}/sweep_results.csv``.

    Typical usage::

        python -c "
        from slv.inversion.sweep import run_sweep_job
        run_sweep_job('/scratch/my_sweep')
        "

    Submitted as::

        sbatch --array=0-<N-1> job.sh
    """
    import argparse

    results_dir = Path(results_dir)
    grid_path = results_dir / "sweep_grid.json"

    if not grid_path.exists():
        raise FileNotFoundError(
            f"sweep_grid.json not found at {grid_path}. "
            "Call Sweep(...).run(results_dir, n_jobs=0) first to generate the grid."
        )

    # Resolve index: SLURM env var > --index CLI flag
    idx_str = os.environ.get("SLURM_ARRAY_TASK_ID")
    if idx_str is None:
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--index", type=int, required=True)
        args, _ = parser.parse_known_args()
        idx_str = str(args.index)
    idx = int(idx_str)

    with open(grid_path) as fh:
        grid = json.load(fh)

    if idx >= len(grid):
        raise IndexError(f"Index {idx} out of range (grid has {len(grid)} entries).")

    entry = grid[idx]
    cfg = _config_from_fields(entry["fields"])
    pipeline = _import_pipeline(entry["pipeline"])

    cid = config_id(cfg)
    csv_path = results_dir / "sweep_results.csv"

    # Skip if already done (e.g. job resubmitted after partial failure); a failed
    # config runs again
    if cid in _done_ids(csv_path):
        print(f"[{idx}] {cid} already done — skipping.")
        return

    row = Sweep._run_single((cfg, pipeline, str(results_dir), None, False))
    _append_row(csv_path, row)
    status = "error" if row.get("error") else "ok"
    print(f"[{idx}] {cid} → {status}")


# ---------------------------------------------------------------------------
# Results analysis
# ---------------------------------------------------------------------------


class SweepResults:
    """
    Wraps ``sweep_results.csv`` for post-sweep analysis.

    Attributes
    ----------
    path : pathlib.Path
        Path to the results CSV.
    df : pandas.DataFrame
        One row per config, the latest when a config was run more than once, sorted
        by ``chi2_distance`` (closest to 1 first).

    Examples
    --------
    .. code-block:: python

        results = SweepResults("/scratch/my_sweep/sweep_results.csv")

        # Best-fitting configs (chi² ∈ [0.9, 1.1])
        results.best(tol=0.1)

        # Which values of prior_base_std give a stable posterior flux?
        results.stability("cfg_prior_base_std")

        # Are results more sensitive to prior or MDM params?
        results.sensitivity()

        # 1-D scatter: chi² vs a single parameter
        results.plot_chi2("cfg_prior_base_std")

        # 2-D heatmap: chi² over two parameters
        results.plot_heatmap("cfg_prior_base_std", "cfg_prior_std_frac")

        # Rehydrate best config for a reproduction run
        cfg, pipeline = results.to_config(results.best().iloc[0])
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._reload()

    # ------------------------------------------------------------------
    # I/O
    # ------------------------------------------------------------------

    def _reload(self) -> None:
        if not self.path.exists():  # nothing run yet (e.g. a grid-only n_jobs=0 sweep)
            self.df = pd.DataFrame()
            return
        self.df = pd.read_csv(self.path, dtype={"config_id": str})
        if "config_id" in self.df.columns:
            # a config run again (after a failure, or with resume=False) counts once
            self.df = self.df.drop_duplicates("config_id", keep="last")
        if "chi2_distance" not in self.df.columns and "reduced_chi2" in self.df.columns:
            self.df["chi2_distance"] = (self.df["reduced_chi2"] - 1.0).abs()
        if "chi2_distance" in self.df.columns:
            self.df = self.df.sort_values("chi2_distance").reset_index(drop=True)

    def reload(self) -> SweepResults:
        """Re-read from disk (useful while a sweep is still running)."""
        self._reload()
        return self

    # ------------------------------------------------------------------
    # Selection
    # ------------------------------------------------------------------

    def best(self, target: float = 1.0, tol: float = 0.1) -> pd.DataFrame:
        """
        Return rows where ``|reduced_chi2 - target| < tol``, best first.

        Parameters
        ----------
        target :
            Ideal chi² value (default 1.0).
        tol :
            Acceptance window around *target* (default ±0.1).
        """
        if "reduced_chi2" not in self.df.columns:
            return self.df.iloc[:0]
        dist = (self.df["reduced_chi2"] - target).abs()
        order = dist[dist < tol].sort_values(kind="stable").index
        return self.df.loc[order].reset_index(drop=True)

    def failed(self) -> pd.DataFrame:
        """Return rows that errored during the sweep."""
        if "error" not in self.df.columns:
            return self.df.iloc[:0]
        return self.df[self.df["error"].notna()].copy()

    # ------------------------------------------------------------------
    # Stability / sensitivity analysis
    # ------------------------------------------------------------------

    def stability(
        self,
        groupby_params: str | list[str],
        metric: str = "posterior_total_Gg_per_yr",
    ) -> pd.DataFrame:
        """
        Standard deviation of *metric* grouped by *groupby_params*.

        A low std indicates those parameter values stabilise the posterior. A value of
        None (an empty cell in the CSV) is a group of its own.

        Parameters
        ----------
        groupby_params :
            One or more ``cfg_*`` column names to group by.
        metric :
            Column to compute variability over (default ``"posterior_total_Gg_per_yr"``).
        """
        if isinstance(groupby_params, str):
            groupby_params = [groupby_params]
        return (
            self.df.groupby(groupby_params, dropna=False)[metric]
            .agg(["mean", "std", "count"])
            .rename(columns={"mean": f"{metric}_mean", "std": f"{metric}_std"})
            .sort_values(f"{metric}_std")
        )

    def sensitivity(
        self, metric: str = "reduced_chi2", target: float | None = None
    ) -> pd.DataFrame:
        """
        Rank swept parameters by their effect on *metric*.

        Computes the range (max − min) of the group-mean *metric* when
        grouped by each ``cfg_*`` column.  A larger range means the result
        is more sensitive to that parameter. ``best_value`` is the value whose
        group-mean *metric* is closest to *target* (1 for ``reduced_chi2``), or
        the lowest when there is no target. A value of None (an empty cell in the
        CSV) is a group of its own; its ``best_value`` reads NaN.

        Returns
        -------
        DataFrame sorted by sensitivity (most influential first).
        """
        if target is None and metric == "reduced_chi2":
            target = 1.0
        cfg_cols = [c for c in self.df.columns if c.startswith("cfg_")]
        rows = []
        for col in cfg_cols:
            try:
                grp = self.df.groupby(col, dropna=False)[metric].mean()
                rows.append(
                    {
                        "param": col.removeprefix("cfg_"),
                        "range": float(grp.max() - grp.min()),
                        "best_value": (
                            (grp - target).abs().idxmin()
                            if target is not None
                            else grp.idxmin()
                        ),
                    }
                )
            except Exception:
                pass
        if not rows:  # nothing run yet, or no run with this metric
            return pd.DataFrame(columns=["param", "range", "best_value"])
        return (
            pd.DataFrame(rows)
            .sort_values("range", ascending=False)
            .reset_index(drop=True)
        )

    # ------------------------------------------------------------------
    # Plotting
    # ------------------------------------------------------------------

    def plot_chi2(
        self,
        param: str,
        ax=None,
        target_band: tuple[float, float] = (0.9, 1.1),
    ):
        """
        Scatter plot of reduced chi² vs a swept parameter.

        Parameters
        ----------
        param :
            Column name (with or without the ``cfg_`` prefix).
        ax :
            Existing :class:`matplotlib.axes.Axes`.  If *None*, creates a figure.
        target_band :
            Shade this chi² range in green (default ``(0.9, 1.1)``).
        """
        import matplotlib.pyplot as plt

        if not param.startswith("cfg_"):
            param = f"cfg_{param}"

        if ax is None:
            _, ax = plt.subplots(figsize=(7, 4))

        valid = self.df[["reduced_chi2", param]].dropna()
        ax.scatter(valid[param], valid["reduced_chi2"], alpha=0.7, zorder=3)
        ax.axhline(1.0, color="k", lw=1.5, label="chi² = 1")
        ax.axhspan(
            *target_band, color="green", alpha=0.12, label=f"chi² ∈ {target_band}"
        )
        ax.set_xlabel(param.removeprefix("cfg_"))
        ax.set_ylabel("Reduced chi²")
        ax.set_title(f"chi² vs {param.removeprefix('cfg_')}")
        ax.legend()
        plt.tight_layout()
        return ax

    def plot_heatmap(
        self,
        param_x: str,
        param_y: str,
        metric: str = "reduced_chi2",
        ax=None,
    ):
        """
        Heatmap of *metric* over two swept parameters.

        Parameters
        ----------
        param_x, param_y :
            Column names (with or without ``cfg_`` prefix) for the x / y axes.
        metric :
            CSV column to use as cell values (default ``"reduced_chi2"``). A
            parameter value of None (an empty cell in the CSV) gets its own row or
            column.
        ax :
            Existing :class:`matplotlib.axes.Axes`.  If *None*, creates a figure.
        """
        import matplotlib.pyplot as plt

        if not param_x.startswith("cfg_"):
            param_x = f"cfg_{param_x}"
        if not param_y.startswith("cfg_"):
            param_y = f"cfg_{param_y}"

        pivot = self.df.pivot_table(
            values=metric, index=param_y, columns=param_x, aggfunc="mean", dropna=False
        )

        if ax is None:
            _, ax = plt.subplots(figsize=(8, 5))

        im = ax.imshow(pivot.values, aspect="auto", origin="lower")
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels(pivot.columns, rotation=45, ha="right")
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels(pivot.index)
        ax.set_xlabel(param_x.removeprefix("cfg_"))
        ax.set_ylabel(param_y.removeprefix("cfg_"))
        ax.set_title(f"{metric} heatmap")
        plt.colorbar(im, ax=ax, label=metric)
        plt.tight_layout()
        return ax

    def plot_sensitivity(self, metric: str = "reduced_chi2", ax=None):
        """
        Horizontal bar chart of parameter sensitivity (range of group means).

        Parameters
        ----------
        metric :
            Column to measure sensitivity over (default ``"reduced_chi2"``).
        ax :
            Existing :class:`matplotlib.axes.Axes`.
        """
        import matplotlib.pyplot as plt

        sens = self.sensitivity(metric=metric)
        if sens.empty:
            return ax

        if ax is None:
            _, ax = plt.subplots(figsize=(7, max(3, len(sens) * 0.4)))

        ax.barh(sens["param"][::-1], sens["range"][::-1])
        ax.set_xlabel(f"Range of mean {metric} across parameter values")
        ax.set_title("Parameter sensitivity")
        plt.tight_layout()
        return ax

    # ------------------------------------------------------------------
    # Config rehydration
    # ------------------------------------------------------------------

    def to_config(
        self,
        row: pd.Series,
        pipeline: Pipeline | None = None,
        cache: str | Path | None = None,
    ) -> tuple[InversionConfig, Pipeline]:
        """
        Rebuild the :class:`InversionConfig` of a results row.

        The config is read from ``sweep_grid.json`` next to the results CSV, which
        holds every field of every config as written, by the row's ``config_id``. The
        ``cfg_*`` columns are not used: a CSV gives back numbers as numpy types, empty
        cells as NaN and ``False`` next to a string as ``"False"``, and with
        ``swept_params`` it holds only some fields.

        Parameters
        ----------
        row :
            A row from :attr:`df` (e.g. ``results.best().iloc[0]``).
        pipeline :
            The pipeline function; the one the grid names by default.
        cache :
            Override cache path.  If *None*, keeps the original run's cache.

        Returns
        -------
        ``(InversionConfig, pipeline)``: ``pipeline(config)`` runs it.

        Raises
        ------
        FileNotFoundError
            If there is no ``sweep_grid.json`` next to the results CSV.
        ValueError
            If the grid has no config with the row's ``config_id``.
        """
        grid_path = self.path.with_name("sweep_grid.json")
        if not grid_path.exists():
            raise FileNotFoundError(
                f"{grid_path} not found: the configs are rebuilt from the sweep's grid."
            )
        cid = row["config_id"]
        entry = next(
            (e for e in json.loads(grid_path.read_text()) if e["config_id"] == cid),
            None,
        )
        if entry is None:
            raise ValueError(f"Config {cid} is not in {grid_path}.")
        cfg = _config_from_fields(entry["fields"])
        if config_id(cfg) != cid:
            raise ValueError(
                f"The grid's config {cid} rebuilds as {config_id(cfg)}: the grid was "
                "written by a version of slv whose config ids differ."
            )
        if cache is not None:
            cfg.cache = str(cache)
        return cfg, pipeline or _import_pipeline(entry["pipeline"])
