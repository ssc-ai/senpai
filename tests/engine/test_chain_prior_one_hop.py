"""A rate -> rate hop whose search validated nothing is retried at the shift one accepted hop predicts.

The chain-predicted retry waited for the chain-consistency gate's own history, two accepted rate -> rate
hops. The second rate -> rate hop of a collection had only one, and was given up when its search failed,
even though that one hop predicts it: on MDP data a hop exhausted 25 tries without proposing the true
shift, while the hop before it had validated (87, -91) and the true shift was (86, -90). The frames behind
it lost their WCS, and the collection its observations.

One hop is weaker evidence than the gate's history: it may itself be wrong. On another MDP collection the
first rate -> rate hop validated a wrong shift and the next hop then validated the true one. So below the
gate's history the prediction only rescues a hop whose search validated nothing. It never replaces a
validated shift; that still waits for the gate's history.
"""

from __future__ import annotations

import numpy as np
import pytest
import test_chain_predicted_shift as b2

from senpai.core.config import ChainGateConfig, get_config
from senpai.engine.detection.streak.frame_shift import chain_prior
from senpai.engine.detection.streak.rate_rate import ChainPrior
from senpai.engine.models.senpai import FrameShift

solve = b2.solve
_config = b2._config

ONE_HOP = ChainPrior(shift=(30.0, -20.0), tolerance_px=15.0, n_hops=1)


def test_one_accepted_hop_is_enough_by_default():
    assert ChainGateConfig().retry_min_history_hops == 1


def test_one_accepted_rate_to_rate_hop_predicts_the_next():
    hops = [b2._accepted(0, 1, 5.0, 0.0), b2._accepted(1, 2, 31.0, 0.0)]
    prior = chain_prior(b2._run(hops), FrameShift(source_index=2, target_index=3))
    assert prior.n_hops == 1
    assert prior.shift == pytest.approx((31.0, 0.0))


def test_the_anchor_hop_alone_predicts_nothing():
    hops = [b2._accepted(0, 1, 5.0, 0.0)]
    assert chain_prior(b2._run(hops), FrameShift(source_index=1, target_index=2)) is None


def test_asking_for_two_hops_restores_the_gates_history(monkeypatch):
    monkeypatch.setattr(get_config().chain_gate, "retry_min_history_hops", 2)
    hops = [b2._accepted(1, 2, 31.0, 0.0)]
    assert chain_prior(b2._run(hops), FrameShift(source_index=2, target_index=3)) is None


def test_a_search_that_validated_nothing_takes_a_one_hop_prediction_that_validates(solve):
    v = b2.Validator([(False, 0.3)] * 3, prior=lambda t, s: (True, 0.9, None))
    shift = solve(v, ONE_HOP)
    assert shift.is_valid is True
    assert (shift.x_shift, shift.y_shift) == pytest.approx(ONE_HOP.shift)


def test_an_unvalidated_fallback_is_replaced_by_a_one_hop_prediction_that_validates(solve):
    found = solve(b2.Validator([(False, 0.8), (False, 0.75), (False, 0.72)]), None)
    elsewhere = ChainPrior(shift=(found.x_shift + 40.0, found.y_shift - 40.0), tolerance_px=10.0, n_hops=1)
    v = b2.Validator([(False, 0.8), (False, 0.75), (False, 0.72)], prior=lambda t, s: (True, 0.95, None))
    shift = solve(v, elsewhere)
    assert (shift.x_shift, shift.y_shift) == pytest.approx(elsewhere.shift)


def test_a_validated_shift_a_one_hop_prediction_contradicts_is_kept_and_the_prediction_not_tried(solve):
    found = solve(b2.Validator([(True, 0.9)]), None)
    elsewhere = ChainPrior(shift=(found.x_shift + 40.0, found.y_shift - 40.0), tolerance_px=10.0, n_hops=1)
    v = b2.Validator([(True, 0.9)], prior=lambda t, s: (True, 0.95, None))
    shift = solve(v, elsewhere)
    assert (shift.x_shift, shift.y_shift) == pytest.approx((found.x_shift, found.y_shift))
    assert v.prior_shifts() == []


def test_with_the_gates_history_a_contradicted_validated_shift_is_still_replaced(solve):
    found = solve(b2.Validator([(True, 0.9)]), None)
    elsewhere = ChainPrior(shift=(found.x_shift + 40.0, found.y_shift - 40.0), tolerance_px=10.0, n_hops=2)
    shift = solve(b2.Validator([(True, 0.9)], prior=lambda t, s: (True, 0.95, None)), elsewhere)
    assert (shift.x_shift, shift.y_shift) == pytest.approx(elsewhere.shift)
    assert not np.allclose((shift.x_shift, shift.y_shift), (found.x_shift, found.y_shift))
