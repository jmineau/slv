"""
Tests for building one flux Jacobian from several PYSTILT projects.

The UOU/DAQ footprints live in the production project and the TRAX ones in their own, so a
joint inversion stacks the rows each project contributes.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from fips import Operator, Space
from fips.linalg import SparseOperator
from stilt.footprint import Jacobian

import slv.inversion.pipelines as pl
from slv.inversion._once import one_run
from slv.inversion.config import InversionConfig
from slv.inversion.pipelines import stack_jacobians

TIMES = pd.to_datetime(["2024-06-01", "2024-07-01"])
COLS = pd.MultiIndex.from_product(
    [[-111.95, -111.85], [40.65, 40.75], TIMES], names=["lon", "lat", "time"]
)


def _block(locations, times, cols=COLS, value=None, sparse=False):
    idx = pd.MultiIndex.from_arrays(
        [locations, times], names=["obs_location", "obs_time"]
    )
    rng = np.random.default_rng(len(locations))
    data = (
        np.full((len(idx), len(cols)), value)
        if value is not None
        else rng.random((len(idx), len(cols)))
    )
    return Operator(
        sp.csr_array(data) if sparse else data,
        Space({"concentration": idx}),
        Space({"flux": cols}),
        name="jacobian",
    )


def frame(H):
    """An operator of one block on each axis as a DataFrame on the blocks' labels."""
    df = H.to_frame()
    df.index = df.index.droplevel("block")
    df.columns = df.columns.droplevel("block")
    return df


def _config(**cfg):
    return InversionConfig(cache=False, **cfg)


def _obs(locations, times):
    idx = pd.MultiIndex.from_arrays(
        [locations, pd.to_datetime(times)], names=["obs_location", "obs_time"]
    )
    return pd.Series(2.0, index=idx)


# --------------------------------------------------------------------------- config


def test_stilt_projects_normalises_one_or_many():
    assert InversionConfig(stilt_project="/a").stilt_projects == [Path("/a")]
    assert InversionConfig(stilt_project=["/a", Path("/b")]).stilt_projects == [
        Path("/a"),
        Path("/b"),
    ]


def test_stilt_project_left_as_given_so_single_project_cache_key_is_unchanged():
    assert InversionConfig(stilt_project="/a").stilt_project == "/a"


def test_empty_project_list_is_rejected():
    with pytest.raises(ValueError, match="empty"):
        _ = InversionConfig(stilt_project=[]).stilt_projects


def test_adding_a_project_changes_the_forward_operator_cache_key():
    from slv.inversion.cache import DEFAULT_COMPONENT_DEPS, _component_hash

    deps = DEFAULT_COMPONENT_DEPS["forward_operator"]
    one = _component_hash(InversionConfig(stilt_project="/prod"), deps)
    two = _component_hash(InversionConfig(stilt_project=["/prod", "/trax"]), deps)
    assert one != two


# --------------------------------------------------------------------------- stacking


def test_stack_concatenates_disjoint_rows():
    a = _block(["wbb", "wbb"], TIMES)
    b = _block(["multi_aaaaaaaaaa"], TIMES[:1])
    H = frame(stack_jacobians([(Path("/prod"), a), (Path("/trax"), b)]))
    assert len(H) == 3
    assert set(H.index.get_level_values("obs_location")) == {
        "wbb",
        "multi_aaaaaaaaaa",
    }
    for part in (a, b):
        pd.testing.assert_frame_equal(
            H.loc[frame(part).index], frame(part), check_names=False
        )


def test_stack_aligns_columns_and_zero_fills():
    a = _block(["wbb"], TIMES[:1], cols=COLS[:4])
    b = _block(["multi_aaaaaaaaaa"], TIMES[:1], cols=COLS[4:])
    H = frame(stack_jacobians([(Path("/prod"), a), (Path("/trax"), b)]))
    assert len(H.columns) == len(COLS)
    assert (H.loc[frame(a).index, COLS[4:]] == 0).all().all()
    assert (H.loc[frame(b).index, COLS[:4]] == 0).all().all()


def test_stack_rejects_an_obs_in_two_projects():
    a = _block(["wbb"], TIMES[:1])
    b = _block(["wbb"], TIMES[:1])
    with pytest.raises(ValueError, match="more than one STILT project") as e:
        stack_jacobians([(Path("/prod"), a), (Path("/trax"), b)])
    assert "/prod" in str(e.value) and "/trax" in str(e.value)


def test_stack_stays_sparse():
    a = _block(["wbb"], TIMES[:1], value=0.0, sparse=True)
    b = _block(["multi_aaaaaaaaaa"], TIMES[:1], value=0.0, sparse=True)
    H = stack_jacobians([(Path("/prod"), a), (Path("/trax"), b)])
    assert isinstance(H.data, SparseOperator)


# --------------------------------------------------------------------------- pipeline


def test_flux_jacobian_stacks_every_contributing_project(monkeypatch):
    built = {
        Path("/prod"): _block(["wbb"], TIMES[:1]),
        Path("/trax"): _block(["multi_aaaaaaaaaa"], TIMES[:1]),
        Path("/empty"): None,  # a project with no sims matching the obs is skipped
    }
    monkeypatch.setattr(pl, "_project_jacobian", lambda config, p, locs: built[p])
    config = _config(stilt_project=["/prod", "/trax", "/empty"])
    H = pl.get_flux_jacobian(
        config, _obs(["wbb", "multi_aaaaaaaaaa"], TIMES[:1].repeat(2))
    )
    assert isinstance(H, Operator)
    rows = H.rows.select("concentration").get_level_values("obs_location")
    assert set(rows) == {"wbb", "multi_aaaaaaaaaa"}


def test_single_project_is_passed_through_unstacked(monkeypatch):
    blk = _block(["wbb"], TIMES[:1])
    monkeypatch.setattr(pl, "_project_jacobian", lambda config, p, locs: blk)
    monkeypatch.setattr(
        pl,
        "stack_jacobians",
        lambda *a, **k: pytest.fail("should not stack one project"),
    )
    H = pl.get_flux_jacobian(_config(stilt_project="/prod"), _obs(["wbb"], TIMES[:1]))
    assert H is blk


def test_no_project_matching_the_obs_raises(monkeypatch):
    monkeypatch.setattr(pl, "_project_jacobian", lambda config, p, locs: None)
    with pytest.raises(ValueError, match="None of the STILT projects"):
        pl.get_flux_jacobian(
            _config(stilt_project=["/prod", "/trax"]), _obs(["wbb"], TIMES[:1])
        )


# --------------------------------------------------------------------------- per project


def test_forward_operator_cache_key_has_a_revision():
    # a Jacobian cached before empty footprints got zero rows must not be read as one
    from slv.inversion.cache import (
        DEFAULT_COMPONENT_DEPS,
        DEFAULT_COMPONENT_REVISIONS,
        _component_hash,
    )

    cfg = InversionConfig(stilt_project="/prod")
    deps = DEFAULT_COMPONENT_DEPS["forward_operator"]
    assert DEFAULT_COMPONENT_REVISIONS["forward_operator"] == 2
    assert _component_hash(cfg, deps, (), 2) != _component_hash(cfg, deps)


class _FakeProject:
    """A ``stilt.Project`` that records what the per-project build asked for."""

    calls: list = []

    def __init__(self, path, locations, variants, when):
        self.path = Path(path)
        self.simulations = pd.DataFrame(
            {
                "receptor": [f"r{i}" for i in range(len(locations))] * len(variants),
                "variant": [n for n in variants for _ in locations],
                "time": [when] * len(locations) * len(variants),
                "location": list(locations) * len(variants),
            }
        )
        self.variants = {
            n: SimpleNamespace(footprint=object() if has else None)
            for n, has in variants.items()
        }

    #: receptors with a footprint (None: all), and the folder they are read from
    footprints: set | None = None
    folder = "settings=hrrr-93278c"

    def status(self, sel):
        have = (
            True if self.footprints is None else sel["receptor"].isin(self.footprints)
        )
        return sel.assign(footprint=have)

    @property
    def output(self):
        return SimpleNamespace(folder=lambda kind, variant: Path(self.folder))

    def jacobian(self, sel, target, time_bins, workers=None):
        from scipy import sparse

        _FakeProject.calls.append(
            {
                "project": self.path,
                "variant": set(sel["variant"]),
                "locations": set(sel["location"]),
            }
        )
        columns = pd.MultiIndex.from_product(
            [time_bins.left, [-111.95], [40.65]], names=["time", "lon", "lat"]
        )
        # each receptor's row holds its place in the project plus one, so rows differ
        order = list(self.simulations["receptor"])
        numbers = [1.0 + order.index(r) for r in sel["receptor"]]
        data = sparse.csr_matrix(np.outer(numbers, np.ones(len(columns))))
        return Jacobian(data, pd.Index(sel["receptor"]), columns, [], [])


def _fake_stilt(monkeypatch, projects):
    """``projects``: path -> (receptor location ids, {variant: has a footprint})."""
    import stilt

    cfg = InversionConfig(cache=False)
    when = cfg.flux_time_bins[0].left + pd.Timedelta(hours=cfg.subset_hours_utc[0])

    def project(path):
        locations, variants = projects[Path(path)]
        return _FakeProject(path, locations, variants, when)

    monkeypatch.setattr(stilt, "Project", project)
    monkeypatch.setattr(_FakeProject, "footprints", None)
    _FakeProject.calls = []


def test_project_jacobian_keeps_only_sims_matching_the_obs(monkeypatch):
    _fake_stilt(
        monkeypatch,
        {
            Path("/trax"): (
                ["multi_aaaaaaaaaa", "multi_bbbbbbbbbb"],
                {"hrrr": True},
            ),
        },
    )
    p = _config(stilt_project="/trax", location_site_map={"x": "y"})
    H = pl._project_jacobian(p, Path("/trax"), {"multi_aaaaaaaaaa"})
    assert _FakeProject.calls[0]["locations"] == {"multi_aaaaaaaaaa"}
    assert H is not None


def test_project_with_no_matching_sims_returns_none(monkeypatch):
    _fake_stilt(
        monkeypatch,
        {Path("/prod"): (["multi_cccccccccc"], {"hrrr": True})},
    )
    p = _config(stilt_project="/prod", location_site_map={"x": "y"})
    assert pl._project_jacobian(p, Path("/prod"), {"wbb"}) is None
    assert _FakeProject.calls == []


def test_variant_none_picks_the_one_variant_with_a_footprint(monkeypatch):
    # the production project after migration: the base run and a particles-only error run
    _fake_stilt(
        monkeypatch,
        {Path("/prod"): (["multi_aaaaaaaaaa"], {"hrrr": True, "hrrr-err": False})},
    )
    p = _config(stilt_project="/prod", location_site_map={"x": "y"})
    pl._project_jacobian(p, Path("/prod"), {"multi_aaaaaaaaaa"})
    assert _FakeProject.calls[0]["variant"] == {"hrrr"}


def test_variant_none_with_several_footprint_variants_raises(monkeypatch):
    _fake_stilt(
        monkeypatch,
        {Path("/prod"): (["multi_aaaaaaaaaa"], {"hrrr": True, "hrrr-zi08": True})},
    )
    p = _config(stilt_project="/prod", location_site_map={"x": "y"})
    with pytest.raises(ValueError, match="set InversionConfig.variant"):
        pl._project_jacobian(p, Path("/prod"), {"multi_aaaaaaaaaa"})


def test_named_variant_missing_from_a_project_raises(monkeypatch):
    _fake_stilt(monkeypatch, {Path("/trax"): (["multi_aaaaaaaaaa"], {"hrrr": True})})
    p = _config(
        stilt_project="/trax", variant="hrrr-zi08", location_site_map={"x": "y"}
    )
    with pytest.raises(ValueError, match="not in the STILT project"):
        pl._project_jacobian(p, Path("/trax"), {"multi_aaaaaaaaaa"})


def test_project_jacobian_drops_sims_outside_the_window_or_hours(monkeypatch):
    _fake_stilt(monkeypatch, {Path("/prod"): (["loc_a"], {"hrrr": True})})
    p = _config(stilt_project="/prod", location_site_map={"loc_a": "wbb"})
    inside = _FakeProject(
        "/prod", ["loc_a"], {"hrrr": True}, pd.Timestamp("2000-01-01")
    ).simulations
    good = p.flux_time_bins[0].left + pd.Timedelta(hours=p.subset_hours_utc[0])
    sims = pd.concat(
        [
            inside.assign(receptor="early"),  # before the flux window
            inside.assign(receptor="night", time=good.floor("D")),  # hour not kept
            inside.assign(receptor="kept", time=good),
        ]
    )

    def project(path):
        fake = _FakeProject(path, [], {"hrrr": True}, good)
        fake.simulations = sims
        return fake

    import stilt

    monkeypatch.setattr(stilt, "Project", project)
    H = pl._project_jacobian(p, Path("/prod"), {"wbb"})
    assert list(H.rows.select("concentration")) == [("wbb", good)]


# --------------------------------------------------------------------------- project_jacobian


def _key_config(cache=False):
    return InversionConfig(
        cache=cache,
        stilt_project="/prod",
        variant="hrrr",
        location_site_map={"loc_a": "wbb", "loc_b": "wbb", "loc_c": "ldf"},
    )


def test_footprint_key_counts_the_selected_receptors_with_a_footprint(monkeypatch):
    _fake_stilt(
        monkeypatch, {Path("/prod"): (["loc_a", "loc_b", "loc_c"], {"hrrr": True})}
    )
    monkeypatch.setattr(_FakeProject, "footprints", {"r0", "r2"})
    obs = _obs(["wbb"], TIMES[:1])
    # r0 and r1 are wbb's receptors (r2 is ldf's, not selected); only r0 has a footprint
    assert pl._footprint_key(_key_config(), obs) == [
        ("settings=hrrr-93278c", 1),
        {"loc_a": "wbb", "loc_b": "wbb", "loc_c": "ldf"},
    ]


def test_footprint_key_without_a_location_site_map_holds_only_the_projects(
    monkeypatch,
):
    # the map matched from the site config adds nothing, so those keys do not move
    _fake_stilt(monkeypatch, {Path("/prod"): (["loc_a"], {"hrrr": True})})
    monkeypatch.setattr(
        pl,
        "build_location_site_map",
        lambda ids, site_config: {"loc_a": "wbb"},
    )
    cfg = InversionConfig(cache=False, stilt_project="/prod", variant="hrrr")
    assert pl._footprint_key(cfg, _obs(["wbb"], TIMES[:1])) == [
        ("settings=hrrr-93278c", 1)
    ]


def test_footprint_key_leaves_out_a_project_with_no_matching_sims(monkeypatch):
    _fake_stilt(monkeypatch, {Path("/prod"): (["multi_cccccccccc"], {"hrrr": True})})
    cfg = _key_config()
    # only the map is left in the key
    assert pl._footprint_key(cfg, _obs(["wbb"], TIMES[:1])) == [cfg.location_site_map]


def test_a_run_opens_each_project_once(monkeypatch):
    # the Jacobian's key, the MDM's key and the Jacobian itself ask the same thing
    import stilt

    _fake_stilt(monkeypatch, {Path("/prod"): (["loc_a"], {"hrrr": True})})
    make = stilt.Project
    opened = []
    monkeypatch.setattr(
        stilt, "Project", lambda path: opened.append(path) or make(path)
    )
    config, obs = _key_config(), _obs(["wbb"], TIMES[:1])

    def ask():
        return pl._footprint_key(config, obs), pl._footprint_key(config, obs)

    alone = ask()
    pl._project_jacobian(config, Path("/prod"), {"wbb"})
    assert len(opened) == 3
    opened.clear()
    with one_run():
        assert ask() == alone
        pl._project_jacobian(config, Path("/prod"), {"wbb"})
        # other locations are another selection
        pl._footprint_key(config, _obs(["ldf"], TIMES[:1]))
    assert len(opened) == 2


def test_jacobian_cache_key_follows_the_footprints(tmp_path, monkeypatch):
    # issue #30: simulations run after a Jacobian was cached must rebuild it
    _fake_stilt(monkeypatch, {Path("/prod"): (["loc_a"], {"hrrr": True})})
    monkeypatch.setattr(_FakeProject, "footprints", set())
    obs = _obs(["wbb"], TIMES[:1])

    def files():
        return sorted(tmp_path.glob(".fips/*/forward_operator/*.pkl"))

    def build():
        return pl.get_flux_jacobian(_key_config(cache=str(tmp_path)), obs)

    build()
    build()  # an unchanged project: the same key, read from the cache
    assert len(files()) == 1
    assert len(_FakeProject.calls) == 1

    monkeypatch.setattr(_FakeProject, "footprints", {"r0"})  # its footprint is run
    build()
    assert len(files()) == 2
    assert len(_FakeProject.calls) == 2

    # rerun with other settings (a new met crop): the same count, another folder
    monkeypatch.setattr(_FakeProject, "folder", "settings=hrrr-0c1d2e")
    build()
    assert len(files()) == 3


def _swapped_maps(cache):
    """Two configs that select the same receptors and name them the other way round."""
    kwargs = dict(cache=cache, stilt_project="/prod", variant="hrrr")
    one = InversionConfig(location_site_map={"loc_a": "wbb", "loc_b": "ldf"}, **kwargs)
    other = InversionConfig(
        location_site_map={"loc_a": "ldf", "loc_b": "wbb"}, **kwargs
    )
    return one, other


def test_jacobian_cache_key_follows_the_location_site_map(tmp_path, monkeypatch):
    # the Jacobian's rows are named through the map: a Jacobian cached under one map
    # must not be read under another that selects the same receptors
    _fake_stilt(monkeypatch, {Path("/prod"): (["loc_a", "loc_b"], {"hrrr": True})})
    obs = _obs(["wbb", "ldf"], TIMES[:1].repeat(2))
    one, other = _swapped_maps(str(tmp_path))

    H = pl.get_flux_jacobian(one, obs)
    pl.get_flux_jacobian(one, obs)  # the same map: read from the cache
    assert len(_FakeProject.calls) == 1
    H_other = pl.get_flux_jacobian(other, obs)
    assert len(_FakeProject.calls) == 2
    assert len(sorted(tmp_path.glob(".fips/*/forward_operator/*.pkl"))) == 2

    def row(operator, location):
        labels = list(operator.rows.select("concentration"))
        i = [label[0] for label in labels].index(location)
        return operator.sparse()[[i]].toarray()[0, 0]

    # loc_a is receptor r0 (row value 1) and loc_b is r1 (2): the rows follow the map
    assert (row(H, "wbb"), row(H, "ldf")) == (1.0, 2.0)
    assert (row(H_other, "wbb"), row(H_other, "ldf")) == (2.0, 1.0)


def test_mdm_cache_key_follows_the_location_site_map(tmp_path, monkeypatch):
    import slv.inversion.mdm as mdm

    _fake_stilt(monkeypatch, {Path("/prod"): (["loc_a", "loc_b"], {"hrrr": True})})
    monkeypatch.setattr(
        mdm, "multiplicative_scale", lambda obs, *a, **k: np.ones(len(obs))
    )
    monkeypatch.setattr(mdm, "per_obs_std", lambda config, obs, src: np.ones(len(obs)))
    obs = _obs(["wbb", "ldf"], TIMES[:1].repeat(2))
    one, other = _swapped_maps(str(tmp_path))

    for config in (one, other):
        mdm.get_modeldata_mismatch(
            config,
            obs,
            prior=None,
            jacobian=None,
            constant=None,
            obs_sites=pd.Index(["wbb", "ldf"]),
        )
    assert len(sorted(tmp_path.glob(".fips/*/modeldata_mismatch/*.pkl"))) == 2


def test_mdm_cache_key_follows_the_footprints(tmp_path, monkeypatch):
    # a multiplicative MDM term scales with the Jacobian's rows, so it keys on them too
    import slv.inversion.mdm as mdm

    _fake_stilt(monkeypatch, {Path("/prod"): (["loc_a", "loc_b"], {"hrrr": True})})
    monkeypatch.setattr(_FakeProject, "footprints", {"r0"})
    monkeypatch.setattr(
        mdm, "multiplicative_scale", lambda obs, *a, **k: np.ones(len(obs))
    )
    monkeypatch.setattr(mdm, "per_obs_std", lambda config, obs, src: np.ones(len(obs)))
    obs = _obs(["wbb", "wbb"], TIMES)

    def build():
        return mdm.get_modeldata_mismatch(
            _key_config(cache=str(tmp_path)),
            obs,
            prior=None,
            jacobian=None,
            constant=None,
            obs_sites=pd.Index(["wbb", "wbb"]),
        )

    def files():
        return sorted(tmp_path.glob(".fips/*/modeldata_mismatch/*.pkl"))

    build()
    build()
    assert len(files()) == 1
    monkeypatch.setattr(_FakeProject, "footprints", {"r0", "r1"})
    build()
    assert len(files()) == 2


# --------------------------------------------------------------------------- project_jacobian


def _stilt_jacobian(data, receptors, empty=(), missing=()):
    from scipy import sparse

    columns = pd.MultiIndex.from_product(
        [TIMES, [-111.95, -111.85], [40.65]], names=["time", "lon", "lat"]
    )
    return Jacobian(
        sparse.csr_matrix(np.asarray(data, dtype=float).reshape(-1, len(columns))),
        pd.Index(receptors, name="receptor"),
        columns,
        list(empty),
        list(missing),
    )


def test_project_jacobian_labels_rows_by_location_and_time():
    sel = pd.DataFrame(
        {
            "receptor": ["r0", "r1", "r2"],
            "variant": "hrrr",
            "time": TIMES[[0, 0, 1]],
            "location": ["loc_a", "multi_aaaaaaaaaa", "loc_a"],
        }
    )
    J = _stilt_jacobian(
        [[1, 0, 0, 2], [0, 1e-20, 0, 0], [0, 3, 0, 0]], ["r0", "r1", "r2"]
    )
    project = SimpleNamespace(jacobian=lambda *a, **k: J)
    H = pl.project_jacobian(
        project, sel, None, None, location_mapper={"loc_a": "wbb"}, sparse=False
    )
    df = frame(H)
    assert list(df.index) == [
        ("wbb", TIMES[0]),
        ("multi_aaaaaaaaaa", TIMES[0]),
        ("wbb", TIMES[1]),
    ]
    assert df.index.names == ["obs_location", "obs_time"]
    assert df.columns.names == ["lon", "lat", "time"]
    assert df.loc[("wbb", TIMES[0]), (-111.95, 40.65, TIMES[0])] == 1
    assert df.loc[("wbb", TIMES[0]), (-111.85, 40.65, TIMES[1])] == 2
    assert df.loc[("wbb", TIMES[1]), (-111.85, 40.65, TIMES[0])] == 3
    # r1 is below the threshold everywhere: a footprint that saw nothing, a row of zeros
    assert (df.loc[("multi_aaaaaaaaaa", TIMES[0])] == 0).all()


def test_project_jacobian_gives_an_empty_footprint_a_zero_row(capsys):
    # r1's footprint is empty (its particles left the domain): a real zero, so a row of
    # zeros. r2 was never run: no row, and build_problem drops its obs.
    sel = pd.DataFrame(
        {
            "receptor": ["r0", "r1", "r2"],
            "variant": "hrrr",
            "time": pd.date_range(TIMES[0], periods=3, freq="h"),
            "location": "loc_a",
        }
    )
    J = _stilt_jacobian([[1, 0, 0, 2]], ["r0"], empty=["r1"], missing=["r2"])
    project = SimpleNamespace(jacobian=lambda *a, **k: J)
    H = pl.project_jacobian(
        project, sel, None, None, location_mapper={"loc_a": "wbb"}, sparse=False
    )
    out = capsys.readouterr().out
    assert "1 receptors have no footprint yet" in out
    assert "1 receptors have an empty footprint" in out
    df = frame(H)
    assert list(df.index.get_level_values("obs_time")) == list(sel["time"][:2])
    np.testing.assert_array_equal(df.to_numpy(), [[1, 0, 0, 2], [0, 0, 0, 0]])


def test_project_jacobian_stays_sparse():
    sel = pd.DataFrame(
        {"receptor": ["r0"], "variant": "hrrr", "time": TIMES[:1], "location": ["a"]}
    )
    J = _stilt_jacobian([[1, 0, 0, 0]], ["r0"])
    H = pl.project_jacobian(
        SimpleNamespace(jacobian=lambda *a, **k: J), sel, None, None
    )
    assert isinstance(H.data, SparseOperator)
    assert H.dense().sum() == 1


def test_project_jacobian_with_no_footprint_is_none():
    sel = pd.DataFrame(
        {"receptor": ["r0"], "variant": "hrrr", "time": TIMES[:1], "location": ["a"]}
    )
    J = _stilt_jacobian([], [], missing=["r0"])
    project = SimpleNamespace(jacobian=lambda *a, **k: J)
    assert pl.project_jacobian(project, sel, None, None) is None


def test_prior_components_cache_keys_have_a_revision():
    # a prior cached when a monthly inventory's later years held its last month (and the
    # prior error and MDM built from it) must not be read as the new one; the Jacobian
    # holds no prior values and keeps its key
    from slv.inversion.cache import DEFAULT_COMPONENT_REVISIONS

    for component in ("prior", "prior_error"):
        assert DEFAULT_COMPONENT_REVISIONS[component] == 2
    assert DEFAULT_COMPONENT_REVISIONS["modeldata_mismatch"] >= 2


def test_mdm_cache_key_has_a_revision_for_the_count_after_the_drops():
    # an MDM cached when min_obs_per_interval was counted before the obs without a
    # background or footprint were dropped has labels the problem no longer has
    from slv.inversion.cache import DEFAULT_COMPONENT_REVISIONS

    assert DEFAULT_COMPONENT_REVISIONS["modeldata_mismatch"] >= 3


def test_mdm_cache_key_has_a_revision_for_the_prior_scale_labels():
    # an MDM cached when scale_on="prior" gave a zero error for labels that differ in the
    # last digit must not be read as the new one
    from slv.inversion.cache import DEFAULT_COMPONENT_REVISIONS

    assert DEFAULT_COMPONENT_REVISIONS["modeldata_mismatch"] >= 4
