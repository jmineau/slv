"""
Which code and settings made an inversion result.

:func:`~slv.inversion.pipelines.run` stores :func:`record` as ``post.attrs`` and the
sweep writes :func:`version_columns` into each row of its results CSV, so a result
says which versions of slv and of the packages it computes with produced it. A package
installed from a git checkout (editable) records ``git describe`` of the checkout, with
``-dirty`` for uncommitted edits, so the record names the code that ran, not the last
install; any other install records its version as a tag (``v2026.11.2``). They stay out
of the cache keys (``docs/development/contributing.rst``, "The component cache").
"""

from __future__ import annotations

import dataclasses
import json
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from slv.inversion.config import InversionConfig

#: The distributions whose versions are recorded, slv and the packages it computes with.
PACKAGES = ("slv", "fips", "pystilt", "lair", "uataq")

#: The import name of each of :data:`PACKAGES` (pystilt imports as ``stilt``).
_IMPORT_NAMES = {"pystilt": "stilt"}

#: ``<package>_version``: the column of each package's version in a sweep's results.
VERSION_COLUMNS = tuple(f"{name}_version" for name in PACKAGES)


def to_json(v: Any) -> Any:
    """
    Recursively convert a value to a JSON-serializable form.

    A Series (a per-interval ``bias_std``) becomes a dict of its values by label, so
    the id sees every value and a grid or results CSV gives it back. Numpy scalars and
    arrays become Python numbers and lists, so a grid gives them back as numbers.

    Parameters
    ----------
    v
        The value: a number, string, bool, ``None``, numpy scalar or array, ``pd.Series``,
        or a list, tuple or dict of these. Any other object becomes its ``str``.
    """
    if isinstance(v, np.generic):  # np.int64(30) must not become "30" in a grid
        return v.item()
    if isinstance(v, np.ndarray):
        return [to_json(i) for i in v.tolist()]
    if isinstance(v, (str, int, float, bool, type(None))):
        return v
    if isinstance(v, pd.Series):
        return {str(k): float(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [to_json(i) for i in v]
    if isinstance(v, dict):
        return {k: to_json(vv) for k, vv in sorted(v.items())}
    return str(v)


def package_versions() -> dict[str, str]:
    """
    Return the version of slv, fips, pystilt, lair and uataq that is imported.

    Returns
    -------
    dict
        Distribution name to version string, in the order of :data:`PACKAGES`:
        ``git describe`` of an editable checkout (``v2026.11.2-106-gbf35bd45``, with
        ``-dirty`` for uncommitted edits), else the installed version as a tag
        (``v2026.11.2``). A package that is not installed reads ``"unknown"``.

    Examples
    --------
    >>> from slv.inversion.provenance import package_versions
    >>> list(package_versions())
    ['slv', 'fips', 'pystilt', 'lair', 'uataq']
    """
    from slv.inversion.cache import _pkg_rev  # cache imports this module

    return {name: _pkg_rev(_IMPORT_NAMES.get(name, name), name) for name in PACKAGES}


def version_columns() -> dict[str, str]:
    """
    Return :func:`package_versions` keyed ``<package>_version``, as the sweep's columns.

    Returns
    -------
    dict
        ``{"slv_version": ..., "fips_version": ..., ...}``.

    Examples
    --------
    >>> from slv.inversion.provenance import version_columns
    >>> list(version_columns())[:2]
    ['slv_version', 'fips_version']
    """
    return dict(zip(VERSION_COLUMNS, package_versions().values(), strict=True))


def recorded_fields(config: InversionConfig) -> dict[str, Any]:
    """
    Every field of ``config`` by name (see :func:`config_json`).

    Parameters
    ----------
    config : InversionConfig
        The inversion.
    """
    return {f.name: getattr(config, f.name) for f in dataclasses.fields(config)}


def config_json(config: InversionConfig) -> str:
    """
    Return every field of a config as a JSON string.

    The same fields the sweep's grid file holds: a dict or list as itself, a per-interval
    ``bias_std`` as a dict by interval start, anything else (a path, a timestamp) as
    its string. ``InversionConfig(**json.loads(...))`` rebuilds the config, as
    :func:`~slv.inversion.sweep.run_sweep_job` does from the grid.

    Parameters
    ----------
    config : InversionConfig
        The config to write.

    Returns
    -------
    str
        The fields as JSON, with sorted keys.
    """
    return json.dumps(to_json(recorded_fields(config)), sort_keys=True)


def record(config: InversionConfig) -> dict[str, str]:
    """
    Return the record of a run: the package versions and the config, all strings.

    Every value is a string, so the dict can be set as the attributes of a netCDF
    file or written as JSON as it is.

    Parameters
    ----------
    config : InversionConfig
        The config of the run.

    Returns
    -------
    dict
        The :func:`version_columns` keys and ``"config"``, the :func:`config_json` text.

    Examples
    --------
    Read the config back from a result's record:

    >>> import json
    >>> from slv.inversion import InversionConfig
    >>> from slv.inversion.provenance import record
    >>> attrs = record(InversionConfig(prior_base_std=0.02))
    >>> sorted(attrs)
    ['config', 'fips_version', 'lair_version', 'pystilt_version', 'slv_version', 'uataq_version']
    >>> json.loads(attrs["config"])["prior_base_std"]
    0.02
    """
    return {**version_columns(), "config": config_json(config)}
