"""Tests for slv.inversion.cache: the component keys, the fips_cache decorator, the version tag."""

import pickle
import shutil
import subprocess
import sys
import time

import numpy as np
import pytest

from slv.inversion.cache import (
    DEFAULT_COMPONENT_DEPS,
    DEFAULT_COMPONENT_REVISIONS,
    _component_hash,
    _pkg_rev,
    _pkg_version,
    _version_tag,
    fips_cache,
)
from slv.inversion.config import InversionConfig

from .conftest import jacobian

# ---------------------------------------------------------------------------
# Component hashes
# ---------------------------------------------------------------------------


class TestComponentHash:
    """The cache hash should depend only on the fields listed in DEFAULT_COMPONENT_DEPS."""

    @pytest.mark.parametrize(
        ("component", "one", "other", "rekeyed"),
        [
            ("obs", {"prior_base_std": 0.01}, {"prior_base_std": 0.05}, False),
            ("obs", {"sites": ["wbb"]}, {"sites": ["wbb", "hw"]}, True),
            ("prior_error", {"prior_base_std": 0.01}, {"prior_base_std": 0.03}, True),
            (
                "prior_error",
                {"mdm_config": {}},
                {"mdm_config": {"bg": {"std": 0.02}}},
                False,
            ),
            (
                "modeldata_mismatch",
                {"mdm_config": {}},
                {"mdm_config": {"transport": {"fraction": 0.5}}},
                True,
            ),
            ("forward_operator", {"tend": "2023-01-01"}, {"tend": "2024-01-01"}, True),
            # the Jacobian never reads the prior's values
            ("forward_operator", {"prior": "epa"}, {"prior": "edgar"}, False),
            (
                "forward_operator",
                {"prior_kwargs": {}},
                {"prior_kwargs": {"express": True}},
                False,
            ),
            ("prior", {"prior": "epa"}, {"prior": "edgar"}, True),
        ],
    )
    def test_the_hash_follows_the_fields_the_component_lists(
        self, component, one, other, rekeyed
    ):
        fields = DEFAULT_COMPONENT_DEPS[component]
        same = _component_hash(InversionConfig(**one), fields) == _component_hash(
            InversionConfig(**other), fields
        )
        assert same is not rekeyed

    def test_mdm_hash_changes_only_when_bg_is_shared(self):
        """Sharing the background error re-keys the MDM; the default does not name it."""
        fields = DEFAULT_COMPONENT_DEPS["modeldata_mismatch"]
        default = InversionConfig()
        assert all("shared" not in c for c in default.mdm_components)
        shared = InversionConfig(mdm_config={"bg": {"shared": True}})
        assert _component_hash(default, fields) != _component_hash(shared, fields)

    def test_hash_is_12_chars(self):
        """Hash length must be exactly 12 hex chars."""
        c = InversionConfig()
        h = _component_hash(c, DEFAULT_COMPONENT_DEPS["obs"])
        assert len(h) == 12
        int(h, 16)  # must be valid hex


def test_filter_pcaps_rekeys_the_obs_but_not_the_jacobian():
    # the Jacobian has a row for every receptor of the obs' locations, whichever obs the
    # filter keeps, so toggling it must not rebuild the Jacobian
    on, off = InversionConfig(filter_pcaps=True), InversionConfig(filter_pcaps=False)
    for component, rekeyed in [
        ("obs", True),
        ("constant", True),
        ("modeldata_mismatch", True),
        ("forward_operator", False),
    ]:
        deps = DEFAULT_COMPONENT_DEPS[component]
        assert (_component_hash(on, deps) != _component_hash(off, deps)) is rekeyed


# ---------------------------------------------------------------------------
# The fips_cache decorator
# ---------------------------------------------------------------------------


class TestFipsCache:
    """Hashed components live under ``<cache>/.fips/<version tag>/<component>/<hash>.pkl``."""

    @staticmethod
    def _component_files(cache_dir, component):
        return list((cache_dir / ".fips" / _version_tag() / component).glob("*.pkl"))

    @staticmethod
    def _get_obs(calls):
        @fips_cache("obs")
        def get_obs(config):
            calls.append(1)
            return {"val": 42}

        return get_obs

    def test_caching_disabled_always_calls_and_writes_nothing(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)
        calls = []
        get_obs = self._get_obs(calls)
        get_obs(InversionConfig())  # cache=False by default
        get_obs(InversionConfig())
        assert len(calls) == 2
        assert not (tmp_path / ".fips").exists()

    def test_cache_miss_saves_file(self, tmp_path):
        result = self._get_obs([])(InversionConfig(cache=str(tmp_path)))
        assert result == {"val": 42}
        assert len(self._component_files(tmp_path, "obs")) == 1

    def test_cache_hit_loads_file(self, tmp_path):
        calls = []
        get_obs = self._get_obs(calls)
        assert get_obs(InversionConfig(cache=str(tmp_path))) == {"val": 42}
        assert get_obs(InversionConfig(cache=str(tmp_path))) == {"val": 42}
        assert len(calls) == 1

    def test_jobs_that_want_the_same_component_build_it_once(self, tmp_path):
        # a sweep's array tasks start together on a cold cache: one builds, the rest load
        child = """
import sys, time
from pathlib import Path
from slv.inversion import InversionConfig
from slv.inversion.cache import fips_cache

root, name = Path(sys.argv[1]), sys.argv[2]

@fips_cache("obs")
def build(config):
    time.sleep(1)  # long enough for the others to have passed the cache check
    (root / f"built-{name}").touch()
    return "obs"

(root / f"ready-{name}").touch()
while not (root / "go").exists():
    time.sleep(0.01)
assert build(InversionConfig(cache=str(root / "cache"))) == "obs"
"""
        procs = [
            subprocess.Popen(
                [sys.executable, "-c", child, str(tmp_path), str(i)],
                stdout=subprocess.DEVNULL,
            )
            for i in range(3)
        ]
        deadline = time.monotonic() + 120  # three imports of slv
        while len(list(tmp_path.glob("ready-*"))) < 3 and time.monotonic() < deadline:
            time.sleep(0.05)
        (tmp_path / "go").touch()
        assert [p.wait(timeout=120) for p in procs] == [0, 0, 0]
        assert len(list(tmp_path.glob("built-*"))) == 1

    def test_a_revision_bump_rebuilds_the_component(self, tmp_path, monkeypatch):
        # a file cached before slv changed what a component holds is not read as the new kind
        calls = []
        get_obs = self._get_obs(calls)
        get_obs(InversionConfig(cache=str(tmp_path)))
        monkeypatch.setitem(DEFAULT_COMPONENT_REVISIONS, "obs", 1)
        get_obs(InversionConfig(cache=str(tmp_path)))
        assert len(calls) == 2
        assert len(self._component_files(tmp_path, "obs")) == 2

    def test_an_unknown_component_is_refused(self):
        with pytest.raises(ValueError, match="DEFAULT_COMPONENT_DEPS"):
            fips_cache("test_data")

    def test_two_configs_sharing_obs_deps_share_cache_file(self, tmp_path):
        """Same sites/time → same obs hash → same cache file."""
        get_obs = self._get_obs([])
        get_obs(InversionConfig(cache=str(tmp_path), prior_base_std=0.01))
        get_obs(InversionConfig(cache=str(tmp_path), prior_base_std=0.05))
        assert len(self._component_files(tmp_path, "obs")) == 1

    def test_different_sites_produce_different_cache_files(self, tmp_path):
        get_obs = self._get_obs([])
        get_obs(InversionConfig(cache=str(tmp_path), sites=["wbb"]))
        get_obs(InversionConfig(cache=str(tmp_path), sites=["wbb", "hw"]))
        assert len(self._component_files(tmp_path, "obs")) == 2

    @pytest.mark.parametrize(
        ("overwrite", "calls"),
        [("all", 2), (["obs"], 2), ("obs", 2), (["other_data"], 1)],
    )
    def test_cache_overwrite(self, tmp_path, overwrite, calls):
        seen = []
        get_obs = self._get_obs(seen)
        config = InversionConfig(cache=str(tmp_path), cache_overwrite=overwrite)
        get_obs(config)
        get_obs(config)
        assert len(seen) == calls

    def test_cache_overwrite_all_replaces_the_file(self, tmp_path):
        get_obs = self._get_obs([])
        get_obs(InversionConfig(cache=str(tmp_path)))
        assert len(self._component_files(tmp_path, "obs")) == 1
        get_obs(InversionConfig(cache=str(tmp_path), cache_overwrite="all"))
        # File count stays 1 (the same key's file is rewritten)
        assert len(self._component_files(tmp_path, "obs")) == 1

    def test_cache_overwrite_keeps_other_configs_files(self, tmp_path):
        seen = []
        get_obs = self._get_obs(seen)
        get_obs(InversionConfig(cache=str(tmp_path), sites=["wbb"]))
        get_obs(InversionConfig(cache=str(tmp_path), sites=["hw"]))
        get_obs(
            InversionConfig(cache=str(tmp_path), sites=["wbb"], cache_overwrite="obs")
        )
        get_obs(InversionConfig(cache=str(tmp_path), sites=["hw"]))
        assert len(seen) == 3
        assert len(self._component_files(tmp_path, "obs")) == 2


def test_package_release_rekeys_obs_but_not_the_jacobian(tmp_path, monkeypatch):
    import slv.inversion.cache as cache

    @fips_cache("obs")
    def get_obs(config):
        return "obs"

    @fips_cache("forward_operator")
    def get_fo(config):
        return "fo"

    def files(component):
        return sorted((tmp_path / ".fips").glob(f"*/{component}/*.pkl"))

    config = InversionConfig(cache=str(tmp_path))
    monkeypatch.setattr(cache, "_release", lambda p: "2026.12.2")
    get_obs(config)
    get_fo(config)
    monkeypatch.setattr(cache, "_release", lambda p: "2026.12.3")  # a new lair release
    get_obs(config)
    get_fo(config)
    assert len(files("obs")) == 2
    assert len(files("forward_operator")) == 1


def test_a_cached_operator_loads_as_it_was(tmp_path):
    @fips_cache("forward_operator")
    def get_fo(config):
        return jacobian()

    config = InversionConfig(cache=str(tmp_path))
    built, loaded = get_fo(config), get_fo(config)
    assert loaded is not built
    assert loaded.rows == built.rows and loaded.cols == built.cols
    np.testing.assert_array_equal(loaded.dense(), built.dense())


def test_a_cache_entry_that_fails_to_pickle_is_not_left_behind(tmp_path):
    class Config:
        cache = tmp_path
        cache_overwrite = []

    @fips_cache("obs")
    def build(config):
        return lambda: None  # a lambda cannot be pickled

    with pytest.raises((pickle.PicklingError, AttributeError)):
        build(Config())
    assert not [p for p in tmp_path.rglob("*") if p.is_file()]


# ---------------------------------------------------------------------------
# Cache version tag: _pkg_rev
# ---------------------------------------------------------------------------


def _git(cwd, *args):
    subprocess.run(
        ["git", "-C", str(cwd), "-c", "user.name=t", "-c", "user.email=t@t", *args],
        check=True,
        capture_output=True,
    )


def _repo_with_package(root, pkg_parent, name, tag):
    """A git repo at *root* holding package *name* under *pkg_parent*, tagged *tag*."""
    pkg = pkg_parent / name
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "init")
    _git(root, "tag", tag)


@pytest.mark.skipif(shutil.which("git") is None, reason="git not available")
class TestPkgRev:
    def test_installed_copy_ignores_enclosing_repo(self, tmp_path, monkeypatch):
        # slv's own .venv sits inside the slv repo: git must not answer for fips there.
        site = tmp_path / ".venv" / "lib" / "python3.12" / "site-packages"
        _repo_with_package(tmp_path, site, "slvtest_installed_pkg", "v9.9.9")
        monkeypatch.syspath_prepend(str(site))
        try:
            assert _pkg_rev("slvtest_installed_pkg", "slvtest-installed-pkg") == (
                "unknown"
            )
        finally:
            sys.modules.pop("slvtest_installed_pkg", None)

    def test_installed_release_is_named_as_its_tag(self, tmp_path, monkeypatch):
        # A release names one cache folder, installed (metadata "9.9.9") or checked
        # out (git describe "v9.9.9").
        site = tmp_path / ".venv" / "lib" / "python3.12" / "site-packages"
        _repo_with_package(tmp_path, site, "slvtest_release_pkg", "v0.0.1")
        monkeypatch.syspath_prepend(str(site))
        monkeypatch.setattr("slv.inversion.cache._dist_version", lambda name: "9.9.9")
        try:
            assert _pkg_rev("slvtest_release_pkg", "slvtest-release-pkg") == "v9.9.9"
        finally:
            sys.modules.pop("slvtest_release_pkg", None)

    def test_source_checkout_uses_git_describe(self, tmp_path, monkeypatch):
        src = tmp_path / "src"
        _repo_with_package(tmp_path, src, "slvtest_checkout_pkg", "v1.2.3")
        monkeypatch.syspath_prepend(str(src))
        try:
            assert _pkg_rev("slvtest_checkout_pkg", "slvtest-checkout-pkg") == "v1.2.3"
        finally:
            sys.modules.pop("slvtest_checkout_pkg", None)


# ---------------------------------------------------------------------------
# Package releases in the component cache keys
# ---------------------------------------------------------------------------


def _checkout(root, name, pyproject):
    """An editable-style checkout: <root>/pyproject.toml and <root>/src/<name>/."""
    (root / "src" / name).mkdir(parents=True)
    (root / "src" / name / "__init__.py").write_text("")
    (root / "pyproject.toml").write_text(pyproject)
    return root / "src"


class TestPkgVersion:
    def test_static_pyproject_version(self, tmp_path, monkeypatch):
        src = _checkout(
            tmp_path, "slvtest_static_pkg", '[project]\nname = "x"\nversion = "1.2.3"\n'
        )
        monkeypatch.syspath_prepend(str(src))
        try:
            assert _pkg_version("slvtest_static_pkg", "x") == "1.2.3"
        finally:
            sys.modules.pop("slvtest_static_pkg", None)

    @pytest.mark.skipif(shutil.which("git") is None, reason="git not available")
    def test_scm_version_is_the_latest_tag(self, tmp_path, monkeypatch):
        # a setuptools-scm checkout: the release is the latest tag, not the commit
        src = _checkout(
            tmp_path,
            "slvtest_scm_pkg",
            '[project]\nname = "x"\ndynamic = ["version"]\n',
        )
        _git(tmp_path, "init", "-q")
        _git(tmp_path, "add", "-A")
        _git(tmp_path, "commit", "-qm", "init")
        _git(tmp_path, "tag", "v2026.12.3")
        (tmp_path / "later.txt").write_text("after the release")
        _git(tmp_path, "add", "-A")
        _git(tmp_path, "commit", "-qm", "work after the release")
        monkeypatch.syspath_prepend(str(src))
        try:
            assert _pkg_version("slvtest_scm_pkg", "x") == "2026.12.3"
        finally:
            sys.modules.pop("slvtest_scm_pkg", None)
