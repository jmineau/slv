"""Tests for the packaged point sources."""

from slv.emissions.point_sources import _load_points


def test_every_category_has_its_own_marker():
    from slv.emissions.point_sources import markers

    categories = set(_load_points()["category"])
    assert categories <= set(markers)  # lpg used to fall back to the default dot
    assert len({markers[c] for c in categories}) == len(categories)


def test_names_are_spelled_right():
    names = _load_points()["name"]
    assert "Northrop Grumman Industry" in set(names)
    assert not names.str.contains("Grummand|Northrup").any()
