"""The public API of slv.measurements.mobile is the workflow; the steps stay in their modules."""

import importlib
import re
from pathlib import Path

import pytest

import slv.measurements.mobile as mobile

WORKFLOW = {
    "build_dwell_receptors",
    "build_network_transects",
    "build_trax_obs",
    "build_trax_receptors",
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

# What the package re-exported before it was narrowed, by the module that owns each name.
STEPS = {
    "calibration": (
        "CAL_SOURCES apply_epoch_offset epoch_offset_column filter_cal_source "
        "load_trax_epoch_offsets load_trax_uncalibrated_windows select_uncalibrated"
    ),
    "gps": (
        "HOREL_POST_PILOT clock_checked_days fill_gps_gaps_with_horel "
        "lin_clock_offset_by_day merge_with_gps read_horel_cr1000 read_lin_gps "
        "read_trax_gps sort_by_time"
    ),
    "location": (
        "LOCATION_SETS STATES classify_location filter_location label_observations "
        "label_trax_location location_features state_intervals"
    ),
    "network": (
        "UTM12 filter_near_routes get_geodf load_depot_footprint load_storage_polygons "
        "load_trax_lines load_trax_points storage_locations"
    ),
    "obs": "build_trax_obs load_trax_fixes load_trax_obs",
    "qc": (
        "DROPOUT_CH4_PPM DROPOUT_WINDOW_MIN LOW_PRESSURE_BAND PRESSURE_BAND SLOPE_TOL "
        "apply_dropout_rule apply_low_pressure_rule apply_pressure_rule "
        "apply_slope_guard dropout_times recover_hot_rows"
    ),
    "receptor_obs": (
        "CROSSING_STATES DWELL_STATES inlet_lag_seconds trax_receptor_observations"
    ),
    "receptors": (
        "LINE_LETTERS RECEPTOR_COLUMNS build_dwell_receptors build_trax_receptors "
        "filter_receptor_hours find_dwells find_segment_crossings label_dwell_site "
        "load_trax_network_points release_points"
    ),
    "transects": (
        "TRANSECT_LINES assign_lines build_network_transects build_trax_transects "
        "load_network_transects load_transects"
    ),
}
OWNED = [(m, n) for m, names in STEPS.items() for n in names.split()]


def test_all_is_the_workflow():
    assert set(mobile.__all__) == WORKFLOW
    assert len(mobile.__all__) == len(WORKFLOW)
    assert all(hasattr(mobile, n) for n in mobile.__all__)


@pytest.mark.parametrize(("module", "name"), OWNED)
def test_every_step_is_importable_from_its_module(module, name):
    owner = importlib.import_module(f"slv.measurements.mobile.{module}")
    assert hasattr(owner, name)


def test_the_workflow_is_the_owners_object():
    for module, names in STEPS.items():
        owner = importlib.import_module(f"slv.measurements.mobile.{module}")
        for name in names.split():
            if name in WORKFLOW:
                assert getattr(mobile, name) is getattr(owner, name)


def test_the_imports_the_docs_show_work():
    text = (Path(__file__).parents[3] / "docs" / "guides" / "trax.rst").read_text()
    imports = re.findall(r"from slv\.measurements\.mobile\S* import \([^)]*\)", text)
    assert imports
    for statement in imports:
        exec(statement, {})
