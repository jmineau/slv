"""Tests for the packaged point sources."""

from slv.emissions.point_sources import _load_points


def test_every_category_has_its_own_marker():
    from slv.basemap import POINT_SOURCES

    categories = set(_load_points()["category"])
    assert categories <= set(POINT_SOURCES)  # lpg used to fall back to the default dot
    assert len({POINT_SOURCES[c][0] for c in categories}) == len(categories)


def test_names_are_spelled_right():
    names = _load_points()["name"]
    assert "Northrop Grumman Industry" in set(names)
    assert not names.str.contains("Grummand|Northrup").any()
