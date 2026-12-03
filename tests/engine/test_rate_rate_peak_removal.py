"""The rate -> rate search asks for each failed peak's removal to fall back to the peak's own scale.

Without it, a failed peak beside the masked zero-shift peak was removed at the window's scale, nothing
was removed, and the next try proposed the same peak (senpai/engine/tests/test_peak_removal.py covers
the removal itself).
"""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pytest
import test_prod_stability_guards as frames

from senpai.core.config import get_config, initialize_config
from senpai.engine.detection.streak import rate_rate
from senpai.engine.models.senpai import FrameShift


@pytest.fixture(scope="module", autouse=True)
def _config() -> None:
    initialize_config(frames.CONFIG_DIR / "burr.yaml")
    get_config().plotting.debug = False


def test_every_removal_after_a_failed_try_asks_for_the_fallback(monkeypatch):
    calls = []
    removal = rate_rate.remove_streak_at_point_robust

    def spy(image, start_point, *args, **kwargs):
        calls.append(kwargs)
        return removal(image, start_point, *args, **kwargs)

    monkeypatch.setattr(rate_rate, "remove_streak_at_point_robust", spy)
    monkeypatch.setattr(rate_rate, "validate_proposed_shift", lambda *a, **k: (False, 0.1, None, (0.0, 0.0)))
    monkeypatch.setattr(get_config().validation, "max_shift_trials", 3, raising=False)
    np.random.seed(1234)
    a = frames._rate_frame(0, datetime(2024, 1, 1, 0, 0, 0), exptime=2.0, seed=3)
    b = frames._rate_frame(1, datetime(2024, 1, 1, 0, 0, 10), exptime=2.0, seed=4)
    a.starfield = frames._solved_sidereal_frame(0, datetime(2024, 1, 1, 0, 0, 0), exptime=2.0).starfield

    rate_rate.solve_rate_from_rate(a, b, FrameShift(source_index=0, target_index=1))

    assert len(calls) == 3
    assert all(c.get("scale_to_peak_if_empty") is True for c in calls)
