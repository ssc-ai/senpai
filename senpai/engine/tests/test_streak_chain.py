"""Chain-derived drift rates for streak reconciliation.

Only rate-to-rate hops drift at the steady tracking rate. A sidereal-to-rate hop spans the change of
tracking mode, so its shift over its time gap is not a drift rate (the chain-consistency gate in
frame_shift.py exempts those hops for the same reason). Counted as one, it can overrule a correct
streak length: at the anchor frame it is the only hop in the chain.
"""

from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest

from senpai.engine.utils.streak_chain import chain_drift_rates, reconcile_streak_with_chain

T0 = datetime(2026, 1, 1, 0, 0, 0)


def _frame(index, seconds, streak=None):
    return SimpleNamespace(
        index=index,
        timestamp=T0 + timedelta(seconds=seconds),
        frame_metadata=SimpleNamespace(exposure_time_seconds=3.0),
        streak=streak,
    )


def _shift(source, target, x, y):
    return SimpleNamespace(source_index=source, target_index=target, x_shift=x, y_shift=y,
                           processed=True, is_valid=True)


def _run(shifts):
    # a sidereal frame 6 at t=0, then rate frames 5, 4, 3 every 3.1 s; the stars drift at 16 px/s
    sidereal = [_frame(6, 0.0)]
    rate = [_frame(5, -3.1), _frame(4, -6.2), _frame(3, -9.3)]
    return SimpleNamespace(sidereal_frames=sidereal, rate_track_frames=rate, frame_shifts=shifts)


# the anchor hop's shift spans the change of tracking mode: 27.3 px over 3.1 s reads as 8.8 px/s
ANCHOR = _shift(6, 5, -27.3, 0.0)
RATE_HOPS = [_shift(5, 4, 49.6, 0.0), _shift(4, 3, 49.6, 0.0)]


def test_rate_hops_are_counted():
    rates = chain_drift_rates(_run(RATE_HOPS))
    assert len(rates) == 2
    for x, y in rates:
        assert x == pytest.approx(-16.0)
        assert y == pytest.approx(0.0)


def test_sidereal_to_rate_hop_is_not_a_drift_rate():
    rates = chain_drift_rates(_run([ANCHOR] + RATE_HOPS))
    assert len(rates) == 2
    assert all(x == pytest.approx(-16.0) for x, _ in rates)


def test_rate_to_sidereal_hop_is_not_a_drift_rate():
    back = _shift(5, 6, 27.3, 0.0)
    assert chain_drift_rates(_run([back])) == []


def test_anchor_streak_is_left_alone_while_only_the_anchor_hop_is_solved():
    # a correct 48 px streak (16 px/s x 3 s) must not be cut to the 8.8 px/s the anchor hop implies
    streak = SimpleNamespace(pixel_length=48.0, fwhm=5.0, cosine_angle=1.0, sine_angle=0.0)
    run = _run([ANCHOR])
    anchor = run.rate_track_frames[0]
    anchor.streak = streak
    assert reconcile_streak_with_chain(anchor, chain_drift_rates(run)) is None
    assert streak.pixel_length == 48.0


def test_a_degenerate_streak_is_still_reconciled_from_rate_hops():
    # the reconcile's purpose stands: a blob fit (length == fwhm) takes the chain's geometry
    streak = SimpleNamespace(pixel_length=5.0, fwhm=5.0, cosine_angle=1.0, sine_angle=0.0)
    run = _run([ANCHOR] + RATE_HOPS)
    frame = run.rate_track_frames[2]
    frame.streak = streak
    assert reconcile_streak_with_chain(frame, chain_drift_rates(run)) is not None
    assert streak.pixel_length == pytest.approx(48.0)
