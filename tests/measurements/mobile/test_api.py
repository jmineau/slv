"""The public API of slv.measurements.mobile is the workflow; the steps stay in their modules."""

import re
from pathlib import Path

import slv.measurements.mobile as mobile

WORKFLOW = {
    "build_dwell_releases",
    "build_network_transects",
    "build_trax_obs",
    "build_trax_releases",
    "build_trax_transects",
    "classify_location",
    "find_dwells",
    "find_segment_crossings",
    "load_network_transects",
    "load_transects",
    "load_trax_fixes",
    "load_trax_network_points",
    "load_trax_obs",
    "merge_with_gps",
    "read_trax_gps",
    "trax_receptor_observations",
}


def test_all_is_the_workflow():
    assert set(mobile.__all__) == WORKFLOW
    assert len(mobile.__all__) == len(WORKFLOW)
    assert all(hasattr(mobile, n) for n in mobile.__all__)


def test_the_imports_the_docs_show_work():
    text = (Path(__file__).parents[3] / "docs" / "guides" / "trax.rst").read_text()
    imports = re.findall(r"from slv\.measurements\.mobile\S* import \([^)]*\)", text)
    assert imports
    for statement in imports:
        exec(statement, {})
