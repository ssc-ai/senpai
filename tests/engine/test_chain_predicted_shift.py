"""A rate -> rate hop the search cannot solve is retried at the shift the accepted chain predicts.

Under rate tracking the stars drift at a nearly constant rate, so once a few rate -> rate hops are
accepted, the next hop's shift is known to within the chain-consistency gate's tolerance. The search
did not use that: a hop whose correlation peaks all failed validation was given up (or, above a
correlation of 0.7, continued on its best unvalidated peak), and a hop that validated a wrong peak was
rejected by the gate, which could only try the negated shift. Either way the frames behind the hop lost
their WCS, even when the search's own first peak, or a validator control beside it, sat on the shift the
chain predicts. On the simulated clouds benchmark that lost frames that 2.9.2 had solved.

The prediction is tried only in those two cases, refined against the stars like a correlation peak, and
accepted only if it validates; when a validator control beside it scored higher and agrees with the
chain, validation runs once more centred on that control.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest
import test_prod_stability_guards as frames

from senpai.core.config import ChainGateConfig, get_config, initialize_config
from senpai.engine.detection.streak import rate_rate
from senpai.engine.detection.streak.frame_shift import chain_prior
from senpai.engine.detection.streak.rate_rate import ChainPrior
from senpai.engine.models.metadata import StreakMetadata
from senpai.engine.models.senpai import FrameShift

T0 = datetime(2024, 1, 1, 0, 0, 0)
PRIOR_TRIALS = (91, 92)


@pytest.fixture(scope="module", autouse=True)
def _config() -> None:
    initialize_config(frames.CONFIG_DIR / "burr.yaml")
    get_config().plotting.debug = False


# -- the prediction ------------------------------------------------------------------------------


def _run(shifts):
    """Sidereal frame 0, then rate frames 1-4 every 3.1 s."""
    by_index = {0: frames._solved_sidereal_frame(0, T0, exptime=2.0)}
    for i in range(1, 5):
        by_index[i] = frames._rate_frame(i, T0 + timedelta(seconds=3.1 * i), exptime=2.0, with_streaks=False)
    return SimpleNamespace(frame_shifts=shifts, get_frame_by_index=by_index.__getitem__)


def _accepted(source, target, x, y):
    return FrameShift(source_index=source, target_index=target, x_shift=x, y_shift=y, processed=True, is_valid=True)


def test_the_default_is_on():
    assert ChainGateConfig().retry_predicted_shift is True


def test_the_prediction_is_the_median_rate_to_rate_drift_times_the_gap():
    # the anchor hop (0 -> 1) is not drift and is left out, as the gate leaves it out
    hops = [_accepted(0, 1, 5.0, 0.0), _accepted(1, 2, 31.0, 0.0), _accepted(2, 3, 31.0, 3.1)]
    prior = chain_prior(_run(hops), FrameShift(source_index=3, target_index=4))
    assert prior.n_hops == 2
    assert prior.shift == pytest.approx((31.0, 1.55))
    # the gate's tolerance, max(0.5 x |median rate|, 3 px/s), over this hop's 3.1 s
    assert prior.tolerance_px == pytest.approx(max(0.5 * np.hypot(10.0, 0.5), 3.0) * 3.1)


def test_a_hop_back_in_time_is_predicted_with_the_sign_of_its_gap():
    hops = [_accepted(3, 2, -31.0, 0.0), _accepted(2, 1, -31.0, 0.0)]
    prior = chain_prior(_run(hops), FrameShift(source_index=4, target_index=3))
    assert prior.shift == pytest.approx((-31.0, 0.0))


def test_no_prediction_without_an_accepted_rate_to_rate_hop_or_for_a_hop_that_is_not_one():
    # one hop predicts, but only to rescue a failed search (test_chain_prior_one_hop.py)
    assert chain_prior(_run([_accepted(0, 1, 5.0, 0.0)]), FrameShift(source_index=1, target_index=2)) is None
    two_hops = [_accepted(1, 2, 31.0, 0.0), _accepted(2, 3, 31.0, 0.0)]
    assert chain_prior(_run(two_hops), FrameShift(source_index=0, target_index=4)) is None  # not rate -> rate


def test_no_prediction_when_switched_off(monkeypatch):
    monkeypatch.setattr(get_config().chain_gate, "retry_predicted_shift", False)
    hops = [_accepted(1, 2, 31.0, 0.0), _accepted(2, 3, 31.0, 0.0)]
    assert chain_prior(_run(hops), FrameShift(source_index=3, target_index=4)) is None


def test_consistency_is_the_gates():
    prior = ChainPrior(shift=(31.0, 0.0), tolerance_px=15.5, n_hops=2)
    assert prior.consistent(31.0, 0.0)
    assert prior.consistent(40.0, 12.0)  # 15 px off
    assert not prior.consistent(31.0, 16.0)  # 16 px off
    assert not prior.consistent(-5.0, 0.0)  # within tolerance, but the drift reversed


# -- the solver ----------------------------------------------------------------------------------


def _pair():
    np.random.seed(1234)
    a = frames._rate_frame(0, T0, exptime=2.0, seed=3)
    b = frames._rate_frame(1, T0 + timedelta(seconds=10), exptime=2.0, seed=4)
    a.starfield = frames._solved_sidereal_frame(0, T0, exptime=2.0).starfield
    # a rate -> rate hop starts from a frame whose streak was measured on the hop before it
    angle = np.deg2rad(30.0)
    a.streak = StreakMetadata(pixel_length=40.0, sine_angle=np.sin(angle), cosine_angle=np.cos(angle), fwhm=3.0)
    return a, b


class Validator:
    """Stands in for validate_proposed_shift. Search tries get ``search`` verdicts in order (then fail);
    prediction tries (trials 91 and 92) are judged by ``prior``; everything else fails."""

    def __init__(self, search, prior=None):
        self.search, self.prior, self.calls = list(search), prior, []

    def __call__(self, target, source, shift_x, shift_y, catalog_stars, trial=1, *args, details=None, **kw):
        shift = np.array([shift_x, shift_y], dtype=float)
        self.calls.append((trial, shift))
        if trial in PRIOR_TRIALS and self.prior is not None:
            valid, corr, best = self.prior(trial, shift)
        elif trial not in PRIOR_TRIALS and trial < 90 and self.search:
            (valid, corr), best = self.search.pop(0), None
        else:
            valid, corr, best = False, 0.0, None
        if details is not None and best is not None:
            details.update(best_shift=tuple(best), best_correlation=corr + 0.1, best_is_proposed=False)
        return valid, corr, None, (0.0, 0.0)

    def search_shifts(self):
        return [s for t, s in self.calls if t < 90]

    def prior_shifts(self):
        return [s for t, s in self.calls if t in PRIOR_TRIALS]


@pytest.fixture
def solve(monkeypatch):
    """Run solve_rate_from_rate with a stand-in validator, a budget of 3 tries and the star-based
    refinement switched off, so every shift tried is exactly the one proposed."""
    monkeypatch.setattr(get_config().validation, "max_shift_trials", 3, raising=False)
    monkeypatch.setattr(rate_rate, "refine_correlation_shift_by_global_shift", lambda a, b, s, shift: np.asarray(shift, float))

    def run(validator, prior):
        monkeypatch.setattr(rate_rate, "validate_proposed_shift", validator)
        a, b = _pair()
        shift = FrameShift(source_index=0, target_index=1)
        rate_rate.solve_rate_from_rate(a, b, shift, chain_prior=prior)
        return shift

    return run


PRIOR = ChainPrior(shift=(30.0, -20.0), tolerance_px=15.0, n_hops=4)
PREDICTED = np.array(PRIOR.shift) + 1.0  # the solver's convention: FrameShift stores it less one pixel


def test_a_search_that_failed_takes_the_prediction_when_it_validates(solve):
    v = Validator([(False, 0.3)] * 3, prior=lambda t, s: (True, 0.9, None))
    shift = solve(v, PRIOR)
    assert shift.is_valid is True
    assert (shift.x_shift, shift.y_shift) == pytest.approx(PRIOR.shift)
    assert len(v.prior_shifts()) == 1


def test_without_a_prediction_the_failed_search_is_given_up_as_before(solve):
    shift = solve(Validator([(False, 0.3)] * 3), None)
    assert shift.is_valid is False


def test_a_prediction_that_fails_leaves_the_hop_given_up(solve):
    v = Validator([(False, 0.3)] * 3, prior=lambda t, s: (False, 0.4, None))
    shift = solve(v, PRIOR)
    assert shift.is_valid is False


def test_validation_is_rerun_on_a_better_control_beside_the_prediction(solve):
    beside = PREDICTED + np.array([4.0, 1.0])

    def prior(trial, s):
        if trial == 91:
            return False, 0.85, beside
        return bool(np.allclose(s, beside)), 0.97, None

    v = Validator([(False, 0.3)] * 3, prior=prior)
    shift = solve(v, PRIOR)
    assert shift.is_valid is True
    assert (shift.x_shift, shift.y_shift) == pytest.approx(tuple(beside - 1.0))
    assert [tuple(s) for s in v.prior_shifts()] == [tuple(PREDICTED), tuple(beside)]


def test_validation_is_not_rerun_on_a_control_the_chain_contradicts(solve):
    far = PREDICTED + np.array([20.0, 0.0])
    v = Validator([(False, 0.3)] * 3, prior=lambda t, s: (False, 0.85, far))
    shift = solve(v, PRIOR)
    assert shift.is_valid is False
    assert len(v.prior_shifts()) == 1


def test_a_validated_shift_the_chain_agrees_with_is_kept_and_the_prediction_not_tried(solve):
    first = Validator([(True, 0.9)])
    found = solve(first, None)
    agreeing = ChainPrior(shift=(found.x_shift + 3.0, found.y_shift), tolerance_px=10.0, n_hops=4)
    v = Validator([(True, 0.9)], prior=lambda t, s: (True, 0.99, None))
    shift = solve(v, agreeing)
    assert (shift.x_shift, shift.y_shift) == pytest.approx((found.x_shift, found.y_shift))
    assert v.prior_shifts() == []


def test_a_validated_shift_the_chain_contradicts_is_replaced_by_a_prediction_that_validates(solve):
    found = solve(Validator([(True, 0.9)]), None)
    elsewhere = ChainPrior(shift=(found.x_shift + 40.0, found.y_shift - 40.0), tolerance_px=10.0, n_hops=4)
    shift = solve(Validator([(True, 0.9)], prior=lambda t, s: (True, 0.95, None)), elsewhere)
    assert shift.is_valid is True
    assert (shift.x_shift, shift.y_shift) == pytest.approx(elsewhere.shift)


def test_when_the_prediction_fails_a_contradicted_shift_is_left_for_the_gate(solve):
    found = solve(Validator([(True, 0.9)]), None)
    elsewhere = ChainPrior(shift=(found.x_shift + 40.0, found.y_shift - 40.0), tolerance_px=10.0, n_hops=4)
    shift = solve(Validator([(True, 0.9)], prior=lambda t, s: (False, 0.4, None)), elsewhere)
    assert (shift.x_shift, shift.y_shift) == pytest.approx((found.x_shift, found.y_shift))


def test_an_unvalidated_fallback_the_chain_contradicts_is_replaced_by_a_prediction_that_validates(solve):
    # no try validates, the best scores above 0.7: before, the hop continued on that peak
    found = solve(Validator([(False, 0.8), (False, 0.75), (False, 0.72)]), None)
    elsewhere = ChainPrior(shift=(found.x_shift + 40.0, found.y_shift - 40.0), tolerance_px=10.0, n_hops=4)
    v = Validator([(False, 0.8), (False, 0.75), (False, 0.72)], prior=lambda t, s: (True, 0.95, None))
    shift = solve(v, elsewhere)
    assert (shift.x_shift, shift.y_shift) == pytest.approx(elsewhere.shift)
