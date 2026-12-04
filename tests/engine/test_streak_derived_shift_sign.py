"""A rate -> rate hop whose validated shift disagrees with the measured streak tries the shift the streak
implies, and adopts it if it validates. A streak's angle is a line, not a direction (StreakMeasurement
keeps it in [0, 180)), and the frame gap is taken as an absolute value, so the implied shift can point
either way along the streak. Only one way was tried. On MDP data the tried shift was the exact negation
of the true one on every hop looked at, it never validated, and the hop kept a wrong shift that had: a
hop validated (-74, 103) at correlation 0.61 and tried (-39.6, 33.7), where the true shift was about
(43, -35); the chain behind it lost its WCS.

The other way along the line is a second guess at the same streak, so it is adopted only when it validates
better than the shift the search validated. The streak's own direction keeps its rule (validated, and at
least 0.8x the search's correlation): adopting the other way on that rule replaced a correct shift (0.649)
with one a streak measured 30% short implied (0.635), and the chain behind it went 16" wrong.
"""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pytest
import test_prod_stability_guards as frames

from senpai.core.config import get_config, initialize_config
from senpai.engine.detection.streak import rate_rate
from senpai.engine.models.senpai import FrameShift
from senpai.engine.models.streak_measurement import StreakMeasurement

EXPOSURE_S, GAP_S = 2.0, 10.0


@pytest.fixture(scope="module", autouse=True)
def _config() -> None:
    initialize_config(frames.CONFIG_DIR / "burr.yaml")
    get_config().plotting.debug = False


def _pair():
    np.random.seed(1234)
    a = frames._rate_frame(0, datetime(2024, 1, 1, 0, 0, 0), exptime=EXPOSURE_S, seed=3)
    b = frames._rate_frame(1, datetime(2024, 1, 1, 0, 0, int(GAP_S)), exptime=EXPOSURE_S, seed=4)
    a.starfield = frames._solved_sidereal_frame(0, datetime(2024, 1, 1, 0, 0, 0), exptime=EXPOSURE_S).starfield
    return a, b


def _hop(monkeypatch, true_shift_from_first, true_validates=True, true_correlation=0.95):
    """Run one hop. The search's first try validates (a wrong shift, correlation 0.6). The true shift,
    chosen from that first try, validates at ``true_correlation`` and nothing else does. The measured streak lies along
    the true shift's line, with the length that implies its magnitude."""
    state = {}

    def validate(target, source, shift_x, shift_y, catalog_stars, trial=1, *args, **kwargs):
        shift = np.array([float(shift_x), float(shift_y)])
        if "first" not in state:
            state["first"] = shift
            state["true"] = true_shift_from_first(shift)
            return True, 0.6, None, (0.0, 0.0)
        if true_validates and np.linalg.norm(shift - state["true"]) < 2.0:
            return True, true_correlation, None, (0.0, 0.0)
        return False, 0.1, None, (0.0, 0.0)

    def streak(*args, **kwargs):
        true = state["true"]
        angle = np.degrees(np.arctan2(true[1], true[0]))
        length = np.linalg.norm(true) / GAP_S * EXPOSURE_S
        return StreakMeasurement(rotation=angle, length=length, fwhm=4.0), 4.0

    monkeypatch.setattr(rate_rate, "validate_proposed_shift", validate)
    monkeypatch.setattr(rate_rate, "extract_streak_dims_robust", lambda *a, **k: (None, None, 4.0))
    monkeypatch.setattr(rate_rate, "refine_robust_streak", streak)
    a, b = _pair()
    shift = FrameShift(source_index=0, target_index=1)
    rate_rate.solve_rate_from_rate(a, b, shift)
    return shift, state


def _perpendicular(sign_of_y):
    """The first try turned 90 degrees, pointing to negative or positive y."""

    def make(first):
        turned = np.array([-first[1], first[0]])
        return turned if np.sign(turned[1]) == sign_of_y else -turned

    return make


def test_a_true_shift_pointing_against_the_streak_angle_is_found(monkeypatch):
    # negative y: the streak's angle in [0, 180) points the other way along the line
    shift, state = _hop(monkeypatch, _perpendicular(-1))
    assert (shift.x_shift, shift.y_shift) == pytest.approx((state["true"][0] - 1, state["true"][1] - 1), abs=0.5)


def test_a_true_shift_along_the_streak_angle_is_still_found(monkeypatch):
    shift, state = _hop(monkeypatch, _perpendicular(+1))
    assert (shift.x_shift, shift.y_shift) == pytest.approx((state["true"][0] - 1, state["true"][1] - 1), abs=0.5)


def test_when_neither_way_validates_the_hop_keeps_its_validated_shift(monkeypatch):
    shift, state = _hop(monkeypatch, _perpendicular(-1), true_validates=False)
    assert (shift.x_shift, shift.y_shift) == pytest.approx((state["first"][0] - 1, state["first"][1] - 1), abs=0.5)


def test_the_other_way_along_the_streak_must_validate_better_than_the_searched_shift(monkeypatch):
    # validated, and above 0.8x the search's 0.6, but below it
    shift, state = _hop(monkeypatch, _perpendicular(-1), true_correlation=0.55)
    assert (shift.x_shift, shift.y_shift) == pytest.approx((state["first"][0] - 1, state["first"][1] - 1), abs=0.5)


def test_the_streaks_own_direction_keeps_its_rule(monkeypatch):
    # as before: validated and above 0.8x the search's correlation is enough
    shift, state = _hop(monkeypatch, _perpendicular(+1), true_correlation=0.55)
    assert (shift.x_shift, shift.y_shift) == pytest.approx((state["true"][0] - 1, state["true"][1] - 1), abs=0.5)
