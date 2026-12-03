"""A rate-to-rate shift search removes each correlation peak that failed validation, so the next try is a
new peak.

remove_streak_at_point_robust grows the region to remove from the peak, at thresholds set between the
lowest and highest values of a window around it. Near the centre of the cross-correlation, where the
search masks out the zero-shift peak, that masked peak is usually the window's highest value. Scaled to
it, the peak that failed sat below every threshold and nothing was removed: the next try found the same
peak and failed it again, until the budget ran out. On the simulated clouds benchmark one hop proposed
the same wrong shift ten times while the true one, 32 px away, was never tried.

The search now asks for the thresholds to be scaled to the peak itself when the window's range would
remove nothing. A removal the window's range already makes is unchanged: scaling every removal to its
peak made them larger, and a larger removal took part of the true peak beside a failed one.
"""

from __future__ import annotations

import numpy as np

from senpai.engine.detection.streak.masking import remove_streak_at_point_robust

SHAPE = (201, 201)
CENTRE = (100, 100)


def _cc(peaks):
    """A smooth cross-correlation surface: Gaussian peaks ((y, x), height, sigma) on a gentle floor."""
    yy, xx = np.mgrid[0 : SHAPE[0], 0 : SHAPE[1]]
    img = np.full(SHAPE, 0.1)
    for (py, px), height, sigma in peaks:
        img += height * np.exp(-0.5 * ((yy - py) ** 2 + (xx - px) ** 2) / sigma**2)
    return img


def _removed(before, after):
    return before != after


def test_a_peak_beside_a_much_brighter_one_is_removed_when_the_search_asks():
    beside = (CENTRE[0], CENTRE[1] + 7)
    img = _cc([(CENTRE, 20.0, 3.0), (beside, 1.0, 3.0)])
    before = img.copy()
    after, info = remove_streak_at_point_robust(img, beside, box_size=37, pad_size=1, scale_to_peak_if_empty=True)
    assert info["num_pixels"] > 0
    assert _removed(before, after)[beside]


def test_the_next_maximum_away_from_the_brighter_peak_is_a_different_peak():
    """What the search does next: mask the centre, take the maximum. It must not be the same peak, nor
    its shoulder."""
    beside = (CENTRE[0], CENTRE[1] + 7)
    far = (CENTRE[0] + 32, CENTRE[1] + 1)
    img = _cc([(CENTRE, 20.0, 3.0), (beside, 1.0, 3.0), (far, 0.9, 3.0)])
    after, _ = remove_streak_at_point_robust(img, beside, box_size=37, pad_size=1, scale_to_peak_if_empty=True)
    search = after.copy()
    search[CENTRE[0] - 5 : CENTRE[0] + 5, CENTRE[1] - 5 : CENTRE[1] + 5] = search.min()
    assert np.unravel_index(np.argmax(search), SHAPE) == far


def test_a_removal_the_windows_range_already_makes_is_unchanged():
    """A failed peak at half the window's highest value is removed at the window's scale, as before; the
    fallback must not grow that removal, which took part of a true peak beside it on the benchmark."""
    beside = (CENTRE[0], CENTRE[1] + 9)
    img = _cc([(CENTRE, 2.0, 3.0), (beside, 1.0, 3.0), ((CENTRE[0] + 12, CENTRE[1] + 14), 0.7, 3.0)])
    as_before, info_before = remove_streak_at_point_robust(img.copy(), beside, box_size=37, pad_size=1)
    asked, info_asked = remove_streak_at_point_robust(img.copy(), beside, box_size=37, pad_size=1, scale_to_peak_if_empty=True)
    assert info_before["num_pixels"] > 0, "the test needs a removal the window's range makes"
    assert np.array_equal(asked, as_before)
    assert info_asked == info_before


def test_without_the_request_a_peak_beside_a_brighter_one_is_left_as_before():
    """The sidereal-to-rate hop does not ask: its removal starts from a centroid, not a maximum."""
    beside = (CENTRE[0], CENTRE[1] + 7)
    img = _cc([(CENTRE, 20.0, 3.0), (beside, 1.0, 3.0)])
    after, info = remove_streak_at_point_robust(img.copy(), beside, box_size=37, pad_size=1)
    assert info["num_pixels"] == 0
    assert np.array_equal(after, img)


def test_an_isolated_peak_is_removed_and_a_distant_one_kept():
    here, there = (60, 60), (140, 150)
    img = _cc([(here, 1.0, 3.0), (there, 0.8, 3.0)])
    before = img.copy()
    after, info = remove_streak_at_point_robust(img, here, box_size=20, pad_size=1, scale_to_peak_if_empty=True)
    changed = _removed(before, after)
    assert changed[here]
    assert not changed[there]
    assert not changed[here[0] + 25 :, :].any()  # nothing outside the window around the peak


def test_a_flat_window_removes_nothing():
    img = np.full(SHAPE, 0.5)
    after, info = remove_streak_at_point_robust(img.copy(), CENTRE, box_size=10, scale_to_peak_if_empty=True)
    assert info["num_pixels"] == 0
    assert np.array_equal(after, img)

