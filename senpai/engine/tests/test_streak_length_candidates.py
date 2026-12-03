"""Tests for the anchor-hop streak-length candidates and the WCS score that chooses among them.

The score is the offset between where a WCS puts each star and where the star's trail actually is
in the image. These tests draw trails with a known midpoint and check that the measurement finds
it, whatever the trail length, and that the choice logic picks the lowest score.
"""

from __future__ import annotations

import numpy as np
import pytest

from senpai.core.config import get_config, initialize_config
from senpai.core.constants import CONFIG_DIR
from senpai.engine.detection.streak import length_candidates as lc
from senpai.engine.models.streak_measurement import StreakMeasurement
from senpai.engine.processing import streak_candidates as sc


@pytest.fixture(scope="module", autouse=True)
def _config():
    initialize_config(CONFIG_DIR / "burr.yaml")


def _draw_trails(shape, midpoints, length, angle_deg, sigma=1.1, flux=4000.0, noise=3.0, seed=0):
    """A frame of Gaussian-profile trails of the given length centred on ``midpoints``."""
    rng = np.random.default_rng(seed)
    img = rng.normal(100.0, noise, size=shape)
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]
    u = np.array([np.cos(np.deg2rad(angle_deg)), np.sin(np.deg2rad(angle_deg))])
    for mx, my in midpoints:
        dx, dy = xx - mx, yy - my
        along = dx * u[0] + dy * u[1]
        across = -dx * u[1] + dy * u[0]
        # flat along the trail, Gaussian ends and Gaussian across
        half = length / 2.0
        a = np.clip(np.abs(along) - half, 0, None)
        img += flux / length * np.exp(-0.5 * (a / sigma) ** 2) * np.exp(-0.5 * (across / sigma) ** 2)
    return img


MIDS = [(150.0, 160.0), (360.0, 140.0), (250.0, 300.0), (130.0, 380.0), (380.0, 370.0), (260.0, 470.0)]


@pytest.mark.parametrize("length", [85.0, 40.0, 5.0])
def test_trail_residuals_find_the_trail_midpoint(length):
    angle = 83.0
    img = _draw_trails((620, 520), MIDS, length, angle)
    exact = lc.trail_residuals(img, np.array(MIDS), angle, 0.75 * 93 + 10, fwhm_px=2.6)
    assert exact.n == len(MIDS)
    assert np.all(np.abs(exact.along) < 0.4)
    assert np.all(np.abs(exact.across) < 0.3)
    assert exact.median_px < 0.4


def test_trail_residuals_report_an_along_track_offset():
    angle = 83.0
    img = _draw_trails((620, 520), MIDS, 85.0, angle)
    u = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
    predicted = np.array(MIDS) + 7.0 * u  # a WCS 7 px along the trails
    res = lc.trail_residuals(img, predicted, angle, 0.75 * 93 + 10, fwhm_px=2.6)
    assert res.n == len(MIDS)
    np.testing.assert_allclose(res.along, -7.0, atol=0.5)
    assert res.median_px == pytest.approx(7.0, abs=0.5)


def test_trail_residuals_skip_faint_and_edge_positions():
    img = _draw_trails((560, 520), [(250.0, 300.0)], 85.0, 83.0, flux=40.0)  # buried in noise
    res = lc.trail_residuals(img, np.array([[250.0, 300.0], [5.0, 5.0]]), 83.0, 80.0, fwhm_px=2.6)
    assert res.n == 0
    assert res.median_px == float("inf")


class _Inputs(lc.AnchorInputs):
    """AnchorInputs with estimates injected instead of computed from frames."""

    def __init__(self, cache):
        super().__init__(
            sidereal_frame=None, rate_frame=None, rate_data=np.zeros((2, 2)),
            sidereal_data=np.zeros((2, 2)), pixel_fwhm=2.5,
        )
        self._cache.update(cache)


def test_unknown_estimator_is_a_configuration_error():
    with pytest.raises(ValueError, match="Unknown streak length estimator"):
        lc.build_candidates(["image", "nope"], _Inputs({"image": None}))


def test_header_candidate_takes_its_orientation_from_the_image():
    inputs = _Inputs(
        {
            "image": StreakMeasurement(rotation=83.3, length=47.0, fwhm=5.0),
            # a header whose RA-rate sign convention mirrors the angle
            "header": StreakMeasurement(rotation=97.0, length=87.9),
        }
    )
    cands = lc.build_candidates(["image", "header"], inputs)
    assert [c.name for c in cands] == ["image", "header"]
    assert cands[1].measurement.length == pytest.approx(87.9)
    assert cands[1].measurement.rotation == pytest.approx(83.3)
    assert cands[1].measurement.fwhm == pytest.approx(2.5)  # the anchor's PSF


def test_without_an_image_extraction_the_header_takes_the_seeded_orientation():
    inputs = _Inputs(
        {
            "image": None,  # the unseeded extraction refused its candidates
            "header": StreakMeasurement(rotation=97.0, length=87.9),  # mirrored angle
            "image_seeded": StreakMeasurement(rotation=83.3, length=81.0, fwhm=4.0),
            "cross_correlation": None,
        }
    )
    cands = lc.build_candidates(["image", "header", "cross_correlation", "image_seeded"], inputs)
    assert [c.name for c in cands] == ["header", "image_seeded"]
    assert cands[0].measurement.rotation == pytest.approx(83.3)


def test_the_validated_shift_direction_orients_the_header_before_weaker_sources():
    inputs = _Inputs(
        {
            "image": None,
            "header": StreakMeasurement(rotation=110.3, length=28.0),  # mirrored by the RA-rate sign
            "image_seeded": StreakMeasurement(rotation=60.0, length=20.0),
            "cross_correlation": None,
        }
    )
    inputs.rotation_hint = 47.6  # the previous path's star-validated shift direction
    cands = lc.build_candidates(["header"], inputs)
    assert cands[0].measurement.rotation == pytest.approx(47.6)


def test_estimates_that_duplicate_the_previous_path_are_not_tried_again():
    inputs = _Inputs({"header": StreakMeasurement(rotation=83.0, length=86.0), "image": None})
    inputs.rotation_hint = 83.0
    legacy = lc.StreakCandidate("image", StreakMeasurement(rotation=83.0, length=84.0, fwhm=3.0))
    assert lc.build_candidates(["header"], inputs, existing=[legacy]) == []


def test_near_duplicate_candidates_are_tried_once_and_missing_ones_skipped():
    inputs = _Inputs(
        {
            "image": StreakMeasurement(rotation=83.0, length=84.0, fwhm=3.0),
            "header": StreakMeasurement(rotation=83.0, length=86.0),  # within 5% of image
            "cross_correlation": None,
        }
    )
    cands = lc.build_candidates(["image", "header", "cross_correlation"], inputs)
    assert [c.name for c in cands] == ["image"]


def test_registered_estimators_include_the_defaults():
    assert {"image", "header", "cross_correlation", "image_seeded"} <= set(lc.ESTIMATORS)


def test_new_estimators_can_be_registered():
    @lc.register_estimator("fixed_test_length")
    def _fixed(inputs):
        return StreakMeasurement(rotation=10.0, length=33.0)

    try:
        cands = lc.build_candidates(["fixed_test_length"], _Inputs({}))
        assert cands[0].measurement.length == pytest.approx(33.0)
    finally:
        lc.ESTIMATORS.pop("fixed_test_length")


def _trial(name, scores, n=10):
    t = sc._Trial(
        candidate=lc.StreakCandidate(name, StreakMeasurement(rotation=0.0, length=10.0)),
        legacy=(name == "image"),  # "image" is the previous code path
    )
    t.residuals = lc.TrailResiduals(along=np.full(n, scores), across=np.zeros(n))
    return t


def _pick(trials):
    return sc._pick(trials, min_stars=5, max_score_px=10.0)


def test_pick_lowest_score_with_ties_to_the_earlier_candidate():
    trials = [_trial("image", 6.8), _trial("header", 0.40), _trial("cross_correlation", 0.42)]
    assert _pick(trials).candidate.name == "header"
    trials = [_trial("image", 6.8), _trial("header", 0.42), _trial("cross_correlation", 0.40)]
    assert _pick(trials).candidate.name == "header"  # tie within 0.05 px
    trials = [_trial("image", 0.41), _trial("header", 0.40)]
    assert _pick(trials).candidate.name == "image"  # a tie stays with the previous path


def _pick_margin(trials, min_gain=0.15):
    return sc._pick(trials, min_stars=5, max_score_px=10.0, min_gain=min_gain)


def test_without_a_margin_any_lower_score_outside_the_tie_replaces_the_previous_path():
    # a real MDP hop: 1.978 against 2.209 on 28 trails each
    assert _pick([_trial("image", 2.209, n=28), _trial("header", 1.978, n=28)]).candidate.name == "header"


def test_a_challenger_that_barely_beats_the_previous_path_does_not_replace_it():
    # real MDP hops the challenger won by 10-12% and lost frames downstream (2 and 5 observations)
    assert _pick_margin([_trial("image", 2.209, n=28), _trial("header", 1.978, n=28)]).candidate.name == "image"
    assert _pick_margin([_trial("image", 2.707, n=13), _trial("header", 2.382, n=10)]).candidate.name == "image"


def test_a_challenger_that_clearly_beats_the_previous_path_replaces_it():
    # a reported simulated collect, 27% better: its last rate frame went from 0.43 to 0.08 arcsec
    assert (
        _pick_margin([_trial("image", 1.642, n=11), _trial("image_seeded", 1.192, n=11)]).candidate.name
        == "image_seeded"
    )
    # exactly at the margin counts as clearing it
    assert _pick_margin([_trial("image", 2.0, n=20), _trial("header", 1.7, n=20)]).candidate.name == "header"
    # an MDP hop with 3 trails on the previous path at 26 px: no margin question
    assert _pick_margin([_trial("image", 26.06, n=3), _trial("header", 2.83, n=31)]).candidate.name == "header"


def test_the_margin_does_not_apply_when_the_previous_path_measured_nothing():
    assert _pick_margin([_trial("image", 0.0, n=0), _trial("header", 1.21)]).candidate.name == "header"
    assert _pick_margin([_trial("header", 1.21), _trial("image_seeded", 1.35)]).candidate.name == "header"


def test_the_tie_tolerance_still_holds_on_a_small_previous_score():
    # 15% of 0.2 px is inside the 0.05 px tie
    assert _pick_margin([_trial("image", 0.20), _trial("header", 0.16)]).candidate.name == "image"
    assert _pick_margin([_trial("image", 0.20), _trial("header", 0.14)]).candidate.name == "header"


def test_default_margin_is_fifteen_percent():
    assert get_config().streak.length_candidate_min_gain == pytest.approx(0.15)


def test_a_challenger_needs_enough_measured_trails():
    trials = [_trial("image", 3.0), _trial("header", 0.2, n=2)]
    assert _pick(trials).candidate.name == "image"


def test_the_previous_path_competes_on_however_few_trails_it_has():
    # real MDP hops. 20 arcsec observations on 4 trails, a 1.53 px challenger on 5:
    assert _pick([_trial("image", 4.10, n=4), _trial("header", 1.53, n=5)]).candidate.name == "header"
    # 37.6 px on 2 trails against 2.59 px on 31:
    assert _pick([_trial("image", 37.62, n=2), _trial("header", 2.59, n=31)]).candidate.name == "header"
    # the previous path scores better on 4 trails than the challenger on 6: it is kept
    assert _pick([_trial("image", 2.67, n=4), _trial("header", 2.91, n=6)]).candidate.name == "image"


def test_scores_beyond_the_ceiling_do_not_rank():
    # real hops where both are wrong: the lower of two such scores is not a better WCS
    assert _pick([_trial("image", 26.53, n=8), _trial("header", 22.83, n=7)]).candidate.name == "image"
    assert _pick([_trial("image", 58.31, n=4), _trial("image_seeded", 49.53, n=6)]).candidate.name == "image"
    # still ranked below it: 10.8 px on the previous path, 3.28 px on the challenger
    assert _pick([_trial("image", 10.81, n=20), _trial("header", 3.28, n=20)]).candidate.name == "header"


def test_with_nothing_to_compare_against_the_best_eligible_challenger_is_used():
    # the previous path did not solve: it is absent from the solved trials
    assert _pick([_trial("header", 1.21), _trial("image_seeded", 1.35)]).candidate.name == "header"
    assert _pick([_trial("header", 15.16)]) is None
    # it solved, but none of its trails could be measured
    assert _pick([_trial("image", 0.0, n=0), _trial("header", 1.21)]).candidate.name == "header"
    assert _pick([_trial("image", 0.0, n=0), _trial("header", 15.16)]).candidate.name == "image"


def test_challengers_with_too_few_trails_are_never_used_on_their_own():
    # the previous path did not solve, and the only scores rest on one trail each (a real hop)
    assert _pick([_trial("header", 5.87, n=1), _trial("image_seeded", 4.39, n=1)]) is None
    assert _pick([_trial("image_seeded", 0.35, n=3)]) is None


def test_trial_run_presents_the_trial_hop_and_frame_as_the_loop_will_see_them():
    from types import SimpleNamespace

    from senpai.engine.models.senpai import FrameShift

    real_target = SimpleNamespace(index=8, label="real")
    other = SimpleNamespace(index=7, label="other")
    sidereal = SimpleNamespace(index=9, label="sidereal")
    real_hop = FrameShift(source_index=9, target_index=8)  # not yet solved in the real run
    earlier = FrameShift(source_index=8, target_index=7, x_shift=1.0, y_shift=2.0, processed=True)
    run = SimpleNamespace(
        rate_track_frames=[other, real_target], sidereal_frames=[sidereal], frame_shifts=[earlier, real_hop],
        get_frame_by_index=lambda i: {7: other, 8: real_target, 9: sidereal}[i],
    )
    copy_target = SimpleNamespace(index=8, label="copy")
    trial_hop = FrameShift(source_index=9, target_index=8, x_shift=6.0, y_shift=-19.0, processed=True)
    view = sc._TrialRun(run, copy_target, trial_hop)
    assert view.get_frame_by_index(8) is copy_target
    assert view.get_frame_by_index(9) is sidereal
    assert [f.label for f in view.rate_track_frames] == ["other", "copy"]
    assert view.frame_shifts == [earlier, trial_hop]
    assert view.frame_shifts[1] is trial_hop
    assert run.frame_shifts[1] is real_hop  # the real run is untouched


def test_keeping_a_trial_solve_equals_solving_the_hop_again():
    import copy
    from types import SimpleNamespace

    from senpai.engine.models.senpai import FrameShift

    sidereal = SimpleNamespace(index=9, seeing=SimpleNamespace(fwhm=2.1))

    def fake_solve(source, frame, hop):  # what the sidereal-to-rate solver writes
        frame.streak = SimpleNamespace(pixel_length=83.0, use_variable_kernel=False)
        frame.pixel_track_rate_per_second = 41.5
        frame.seeing = source.seeing
        hop.x_shift, hop.y_shift, hop.processed, hop.is_valid = 6.0, -19.0, True, True

    def new_target():
        return SimpleNamespace(index=8, streak=None, pixel_track_rate_per_second=None, seeing=None, starfield="wcs")

    direct, direct_hop = new_target(), FrameShift(source_index=9, target_index=8)
    fake_solve(sidereal, direct, direct_hop)

    real, real_hop = new_target(), FrameShift(source_index=9, target_index=8)
    run = SimpleNamespace(get_frame_by_index=lambda i: {8: real, 9: sidereal}[i])
    trial_frame, trial_hop = copy.deepcopy(real), real_hop.model_copy(deep=True)
    before = dict(vars(trial_frame))
    fake_solve(sidereal, trial_frame, trial_hop)
    solved = sc._snapshot_solved(sc._TrialRun(run, trial_frame, trial_hop), trial_frame, trial_hop, before)
    # the trial goes on: chain reconciliation and refinement change its copies
    trial_frame.streak.pixel_length = 70.0
    trial_frame.streak.use_variable_kernel = True
    trial_hop.x_shift = 5.5

    sc._adopt(run, real_hop, solved)
    assert set(solved.frame_fields) == {"streak", "pixel_track_rate_per_second", "seeing"}
    assert real_hop == direct_hop
    assert vars(real.streak) == vars(direct.streak)
    assert real.pixel_track_rate_per_second == direct.pixel_track_rate_per_second
    assert real.seeing is sidereal.seeing  # shared with the anchor, as a real solve leaves it
    assert real.starfield == "wcs"  # what the solve did not touch is left alone


def test_the_hop_is_solved_again_only_when_no_trial_solve_can_be_kept(monkeypatch):
    from senpai.engine.models.senpai import FrameShift

    solves, kept = [], []
    monkeypatch.setattr(sc, "solve_shift", lambda run, hop, streak_override=None: solves.append(streak_override))
    monkeypatch.setattr(sc, "_adopt", lambda run, hop, solved: kept.append(solved))
    hop = FrameShift(source_index=9, target_index=8)
    m = StreakMeasurement(rotation=0.0, length=40.0)
    solved = sc._SolvedHop(frame_fields={}, shift=hop)

    def choose(override, trial):
        monkeypatch.setattr(sc, "_choose_anchor_trial", lambda run, h: (override, trial))
        sc.solve_anchor_hop(None, hop)

    # the previous path stands, or failed with nothing credible to replace it: its trial is kept,
    # so a failing search over every cross-correlation peak is not run a second time
    choose(None, sc._Trial(candidate=lc.StreakCandidate("image", m), legacy=True, solved=solved))
    # a challenger wins: its trial is kept
    choose(m, sc._Trial(candidate=lc.StreakCandidate("header", m), solved=solved))
    assert solves == [] and kept == [solved, solved]
    # the previous path's trial raised before it could record a solve: solved as before
    choose(None, sc._Trial(candidate=lc.StreakCandidate("image", m), legacy=True))
    # no trials ran (not an anchor hop, or nothing differed from the previous path)
    choose(None, None)
    assert solves == [None, None] and len(kept) == 2


def test_axial_mean_wraps_at_180():
    assert sc._axial_mean([179.0, 1.0]) == pytest.approx(0.0, abs=1e-6) or sc._axial_mean(
        [179.0, 1.0]
    ) == pytest.approx(180.0, abs=1e-6)
    assert sc._axial_mean([80.0, 86.0]) == pytest.approx(83.0, abs=1e-6)


def test_default_config_tries_header_and_image():
    names = get_config().streak.length_candidates
    assert names[0] == "image"
    assert "header" in names


# -- the projection the score measures against ----------------------------------------------------


def _map(distorted: bool):
    """A 512 x 512 TAN map, with or without a SIP distortion of about 1 px at (455, 455)."""
    from astropy.wcs import WCS, Sip

    w = WCS(naxis=2)
    w.wcs.crpix = [256.5, 256.5]
    w.wcs.crval = [123.0, 10.0]
    w.wcs.cd = [[-1.0e-4, 0.0], [0.0, 1.0e-4]]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    if distorted:
        w.wcs.ctype = ["RA---TAN-SIP", "DEC--TAN-SIP"]
        a, b = np.zeros((3, 3)), np.zeros((3, 3))
        a[2, 0], a[1, 1] = 1.5e-5, 0.5e-5
        b[0, 2], b[1, 1] = 1.0e-5, 0.5e-5
        w.sip = Sip(a, b, None, None, w.wcs.crpix)
    from senpai.engine.models.astrometry import WCSModel

    return WCSModel.from_astropy_wcs(w, image_shape=(512, 512))


@pytest.mark.parametrize("distorted", [False, True])
def test_the_score_measures_trails_where_the_full_map_puts_the_stars(monkeypatch, distorted):
    from types import SimpleNamespace

    from senpai.engine.models.starfield import StarInSpace
    from senpai.engine.utils.wcs_ops import existing_stars_from_wcs

    model = _map(distorted)
    where = np.array([[455.0, 455.0], [100.0, 300.0], [256.0, 256.0]])
    sky = model.to_astropy_wcs().all_pix2world(where, 0)
    if distorted:  # the distortion is real: the core-only projection misses (455, 455) by more than half a pixel
        assert np.hypot(*(model.to_astropy_wcs().wcs_world2pix(sky, 0)[0] - where[0])) > 0.5

    measured_at = []

    def measure(image, xy, *args, **kwargs):
        measured_at.append(np.asarray(xy, dtype=float))
        return lc.TrailResiduals(along=np.array([]), across=np.array([]))

    monkeypatch.setattr(sc, "_scoring_stars", lambda *args, **kwargs: sky)
    monkeypatch.setattr(sc, "trail_residuals", measure)
    frame = SimpleNamespace(frame=SimpleNamespace(data=np.zeros((512, 512))), starfield=SimpleNamespace(wcs=model))
    candidate = lc.StreakCandidate("image", StreakMeasurement(rotation=30.0, length=20.0))
    sc._score([sc._Trial(candidate=candidate, frame=frame)], [candidate], fwhm=2.0, min_stars=5)

    # where the rest of the pipeline puts the same stars (catalog projection)
    catalog = existing_stars_from_wcs(model, [StarInSpace(ra=r, dec=d, x=0.0, y=0.0) for r, d in sky])
    assert measured_at[0] == pytest.approx(np.array([[s.x, s.y] for s in catalog]), abs=1e-3)
    assert measured_at[0] == pytest.approx(where, abs=1e-3)
