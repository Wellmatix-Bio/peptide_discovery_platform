"""The label rule shared by Modules D and F, and the measured-against-predicted comparison."""

import pytest

from food.e_validation.reconcile import compare
from food.shared.labels import weakest


def test_a_figure_takes_the_weakest_label_of_its_inputs():
    assert weakest("MEASURED", "ASSUMED") == "ASSUMED" and weakest("MEASURED", "MEASURED") == "MEASURED"
    assert weakest("ASSUMED", "PREDICTED") == "PREDICTED" and weakest("MEASURED", None) == "UNKNOWN" and weakest("MEASURED", "UNKNOWN", "ASSUMED") == "UNKNOWN"


def test_a_measured_8_against_a_predicted_5_076_is_flagged_and_a_measured_5_5_is_not():
    error, relative, flag = compare(8, 5.076)
    assert error == pytest.approx(2.924) and relative == pytest.approx(0.3655, abs=1e-4) and flag is True
    error, relative, flag = compare(5.5, 5.076)
    assert error == pytest.approx(0.424) and relative == pytest.approx(0.0771, abs=1e-4) and flag is False
    assert compare(0, 5) == (-5, None, None) and compare(None, 5) == (None, None, None) and compare(5, None) == (None, None, None)
