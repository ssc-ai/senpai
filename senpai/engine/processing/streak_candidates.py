"""Choose the rate-frame streak for a sidereal-to-rate anchor hop by the WCS each candidate gives.

For each distinct candidate streak (``senpai.engine.detection.streak.length_candidates``), the hop
is solved and the rate frame's WCS refined on a copy of the frame, exactly as the collect loop then
does for real. Each refined WCS is measured against the star trails in the image: the same catalog
stars, the same window, the same measurement for every candidate, so no candidate's length enters the
measurement. The score is over the trails the measurement finds where that WCS puts the stars, so two
candidates' scores need not rest on the same stars: a WCS that misplaces a star can lose its trail.
The lowest median residual wins and is handed to the real solve.

Why not the refit's own residual: the refit measures each star with the candidate's own kernel,
so a candidate whose star positions are wrong in the same way for every star fits them well and
reports a small residual. The trail measurement does not use the candidate's length at all.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import time
from dataclasses import dataclass

import numpy as np

from senpai.core.config import get_config
from senpai.engine.detection.streak.frame_shift import enforce_chain_consistency, solve_shift
from senpai.engine.detection.streak.length_candidates import (
    AnchorInputs,
    StreakCandidate,
    TrailResiduals,
    build_candidates,
    image_estimate,
    trail_residuals,
)
from senpai.engine.detection.streak.rate_sidereal import prepare_anchor_data
from senpai.engine.models.senpai import FrameShift, RateTrackFrame, SenpaiRun, SiderealFrame
from senpai.engine.models.streak_measurement import StreakMeasurement
from senpai.engine.utils.propagate_wcs import (
    refine_wcs_by_kernel_convolution,
    shift_wcs_by_pixel_shift,
)
from senpai.engine.utils.wcs_ops import world_to_pixel

logger = logging.getLogger(__name__)

# Stars used to score a WCS: the brightest isolated ones, up to this many.
SCORE_MAX_STARS = 40
# A star is not scored if another catalog star within this many magnitudes of it could put
# flux on the same profile.
SCORE_ISOLATION_DMAG = 1.5
# Candidates whose scores differ by less than this (px) are tied; the earlier one is kept.
SCORE_TIE_PX = 0.05


@dataclass
class _SolvedHop:
    """The hop and the rate-frame fields exactly as ``solve_shift`` left them in a trial."""

    frame_fields: dict
    shift: FrameShift


@dataclass
class _Trial:
    candidate: StreakCandidate
    frame: RateTrackFrame | None = None
    shift: FrameShift | None = None
    residuals: TrailResiduals | None = None
    failure: str | None = None
    legacy: bool = False  # solved with no override: the previous code path
    solved: _SolvedHop | None = None  # None when solve_shift itself raised


class _TrialRun:
    """The run as the collect loop will see it once this hop is solved with a candidate.

    The target frame is the trial's copy and the hop is the trial's copy, so everything the loop
    does between solving the hop and refining it (the chain gate, and the chain reconciliation that
    reads the accepted hops' drift rates, including this one) sees what it will see for real. A
    trial that skipped that would score a streak the real run then replaces: on one simulated
    collect the reconciliation turned a chosen 35 px streak into 19.3 px.
    """

    def __init__(self, run: SenpaiRun, target_copy: RateTrackFrame, shift_copy: FrameShift):
        self._run = run
        self._target = target_copy
        self._shift = shift_copy

    def get_frame_by_index(self, index: int):
        if index == self._target.index:
            return self._target
        return self._run.get_frame_by_index(index)

    @property
    def rate_track_frames(self):
        return [self._target if f.index == self._target.index else f for f in self._run.rate_track_frames]

    @property
    def sidereal_frames(self):
        return self._run.sidereal_frames

    @property
    def frame_shifts(self):
        same = lambda s: (s.source_index, s.target_index) == (self._shift.source_index, self._shift.target_index)
        shifts = [self._shift if same(s) else s for s in self._run.frame_shifts]
        if not any(s is self._shift for s in shifts):
            shifts.append(self._shift)
        return shifts


def solve_anchor_hop(senpai_run: SenpaiRun, frame_shift: FrameShift) -> None:
    """Solve one hop of the chain, choosing the rate-frame streak on a sidereal-to-rate hop.

    Any other hop is solved as before. On a sidereal-to-rate hop the configured estimates are
    tried (see the module docstring), and the hop is left exactly as the chosen trial's solve left
    it, instead of being solved again. That includes the previous path when it stands, and when it
    failed with no credible alternative: its search is the costly one (up to
    ``validation.max_shift_trials`` cross-correlation peaks), and solving it a second time took one
    MDP collect from 231 s to 361 s.
    """
    override, trial = _choose_anchor_trial(senpai_run, frame_shift)
    if trial is not None and trial.solved is not None:
        logger.info(
            "Anchor hop %d->%d: keeping the solve of streak candidate %s",
            frame_shift.source_index, frame_shift.target_index, trial.candidate.name,
        )
        _adopt(senpai_run, frame_shift, trial.solved)
        return
    solve_shift(senpai_run, frame_shift, streak_override=override)


def _choose_anchor_trial(
    senpai_run: SenpaiRun, frame_shift: FrameShift
) -> tuple[StreakMeasurement | None, _Trial | None]:
    """The streak to solve the hop with (None: the previous path) and the trial already solved with it.

    ``image`` in the configured list stands for the previous code path itself (solve with no
    override: the unseeded extraction and, when it measures nothing, its own fallbacks), so the
    previous result is always one of the outcomes compared. No trial is returned, and the hop is
    solved as before, when it is not sidereal-to-rate, when ``image`` is the only estimator, and
    when no other estimate differs from what the previous path uses (no trials run then).
    """
    started = time.perf_counter()
    config = get_config()
    names = list(config.streak.length_candidates)
    source = senpai_run.get_frame_by_index(frame_shift.source_index)
    target = senpai_run.get_frame_by_index(frame_shift.target_index)
    if not (isinstance(source, SiderealFrame) and isinstance(target, RateTrackFrame)):
        return None, None
    if names == ["image"]:
        return None, None
    if (
        source.starfield is None
        or source.starfield.detection_metadata is None
        or source.starfield.wcs_metadata is None
    ):
        return None, None  # the solver reports the missing anchor itself

    pixel_fwhm = source.starfield.detection_metadata.pixel_fwhm
    sidereal_data, rate_data, _ = prepare_anchor_data(source, target)
    inputs = AnchorInputs(
        sidereal_frame=source,
        rate_frame=target,
        rate_data=rate_data,
        sidereal_data=sidereal_data,
        pixel_fwhm=pixel_fwhm,
    )
    with_legacy = "image" in names
    others = [n for n in names if n != "image"]
    image = image_estimate(inputs) if with_legacy else None
    legacy: _Trial | None = None
    if with_legacy and image is None:
        # The extraction measured nothing, so the previous path falls back on its own. Solve it
        # first: its star-validated streak direction orients the length-only estimates.
        legacy = _run_trial(senpai_run, frame_shift, target, _LEGACY_PLACEHOLDER, override=None)
        if legacy.failure is None:
            inputs.rotation_hint = legacy.candidate.measurement.rotation
    existing = []
    if with_legacy:
        geometry = image if image is not None else (
            legacy.candidate.measurement if legacy is not None and legacy.failure is None else None
        )
        if geometry is not None:
            existing = [StreakCandidate("image", geometry)]
    candidates = build_candidates(others, inputs, existing)
    if not candidates:
        # nothing differs from the previous path: no trials needed, unless the previous path
        # was already solved above to orient the estimates
        return None, legacy
    if not with_legacy and len(candidates) == 1:
        return candidates[0].measurement, None  # the configuration excludes the previous path

    trials = []
    if with_legacy:
        trials.append(legacy if legacy is not None else _run_trial(
            senpai_run, frame_shift, target, StreakCandidate("image", image), override=None
        ))
    trials += [_run_trial(senpai_run, frame_shift, target, c, override=c.measurement) for c in candidates]
    previous = next((t for t in trials if t.legacy), None)
    solved = [t for t in trials if t.failure is None]
    if not solved:
        logger.warning(
            "Anchor hop %d->%d: no streak candidate solved the hop; keeping the previous path",
            frame_shift.source_index, frame_shift.target_index,
        )
        return None, previous

    _score(solved, [t.candidate for t in solved], pixel_fwhm, config.streak.length_candidate_min_stars)
    s = config.streak
    chosen = _pick(
        solved, s.length_candidate_min_stars, s.length_candidate_max_score_px, s.length_candidate_min_gain
    )
    _log_choice(frame_shift, trials, chosen, _frame_name(target), time.perf_counter() - started)
    if chosen is None or chosen.legacy:
        return None, previous  # the previous path stands, solved or failed exactly as in its trial
    return chosen.candidate.measurement, chosen


# Stands in for the previous path's streak until its trial has solved and recorded the real one.
_LEGACY_PLACEHOLDER = StreakCandidate("image", StreakMeasurement(rotation=float("nan"), length=float("nan")))


def _run_trial(
    senpai_run: SenpaiRun,
    frame_shift: FrameShift,
    target: RateTrackFrame,
    cand: StreakCandidate,
    override: StreakMeasurement | None,
) -> _Trial:
    """Solve and refine the hop on copies. ``override=None`` is the previous code path."""
    trial = _Trial(
        candidate=cand, frame=copy.deepcopy(target), shift=frame_shift.model_copy(deep=True),
        legacy=override is None,
    )
    run = _TrialRun(senpai_run, trial.frame, trial.shift)
    logger.info(
        "Anchor hop %d->%d: trying streak candidate %s%s",
        frame_shift.source_index, frame_shift.target_index, cand.name,
        " (the previous path, no override)" if override is None
        else f" ({cand.measurement.length:.1f} px, {cand.measurement.rotation:.1f} deg)",
    )
    try:
        # The same sequence the collect loop runs for the hop, on the trial's view of the run.
        before = dict(vars(trial.frame))
        solve_shift(run, trial.shift, streak_override=override)
        trial.solved = _snapshot_solved(run, trial.frame, trial.shift, before)
        enforce_chain_consistency(run, trial.shift)
        if not (trial.shift.processed and trial.shift.is_valid):
            trial.failure = trial.shift.error_message or "shift not validated"
            return trial
        if override is None and trial.frame.streak is not None:
            # Record the streak the previous path actually solved with (its extraction, or the
            # shift-derived fallback), before the chain reconciliation below may replace it.
            st = trial.frame.streak
            trial.candidate = StreakCandidate(
                cand.name,
                StreakMeasurement(rotation=float(st.degree_angle()), length=float(st.pixel_length), fwhm=st.fwhm),
            )
        shift_wcs_by_pixel_shift(run, trial.shift)
        _reconcile_like_collect(run, trial.frame)
        refine_wcs_by_kernel_convolution(trial.frame)
    except Exception as exc:  # a candidate that breaks the solve is simply not chosen
        logger.warning("Streak candidate %s failed: %s", cand.name, exc)
        trial.failure = f"{type(exc).__name__}: {exc}"
    return trial


def _snapshot_solved(run, frame: RateTrackFrame, shift: FrameShift, before: dict) -> _SolvedHop:
    """Record what ``solve_shift`` changed on the trial's frame and hop, before the trial goes on.

    The solve is deterministic (its random controls are seeded from the frame pair and the shift),
    so this is exactly what solving the real hop with the same streak would produce. A field is
    recorded when the solve assigned it. It is copied, because the trial's refinement goes on to
    change the frame, unless the solve took the very object from the source frame (the anchor's
    seeing): that stays shared, as a real solve leaves it.
    """
    source = run.get_frame_by_index(shift.source_index)
    fields = {}
    for name, value in vars(frame).items():
        if name in before and value is before[name]:
            continue
        fields[name] = value if value is getattr(source, name, None) else copy.deepcopy(value)
    return _SolvedHop(frame_fields=fields, shift=shift.model_copy(deep=True))


def _adopt(senpai_run: SenpaiRun, frame_shift: FrameShift, solved: _SolvedHop) -> None:
    """Put a trial's solved hop into the real run in place of solving it again."""
    target = senpai_run.get_frame_by_index(frame_shift.target_index)
    for name, value in solved.frame_fields.items():
        setattr(target, name, value)
    for name in type(frame_shift).model_fields:
        setattr(frame_shift, name, getattr(solved.shift, name))


def _reconcile_like_collect(senpai_run: SenpaiRun, frame: RateTrackFrame) -> None:
    """Apply the same chain reconciliation the collect loop applies before refining."""
    config = get_config()
    if not config.streak.reconcile_with_chain:
        return
    from senpai.engine.utils.streak_chain import chain_drift_rates, reconcile_streak_with_chain

    reconcile_streak_with_chain(
        frame,
        chain_drift_rates(senpai_run),
        config.streak.reconcile_length_tolerance,
        config.streak.reconcile_angle_tolerance_deg,
    )


def _score(
    trials: list[_Trial], candidates: list[StreakCandidate], fwhm: float, min_stars: int
) -> None:
    """Measure every trial's WCS against the trails of one common list of catalog stars.

    Which of those trails a trial measures depends on where its WCS puts the stars (a trail too faint
    or off the frame there is skipped), so the trials' scores can rest on different subsets.

    The trails are measured along the direction of the trials' star-validated shifts (the solver's
    own source of the streak direction), not along the candidates' angles: one wrong candidate
    angle in an average tilts the profile off the ends of long trails for every candidate.
    """
    shifts = [
        np.rad2deg(np.arctan2(t.shift.y_shift, t.shift.x_shift))
        for t in trials
        if t.shift is not None and t.shift.x_shift is not None and t.shift.y_shift is not None
    ]
    rotation = _axial_mean(shifts) if shifts else _axial_mean([c.measurement.rotation for c in candidates])
    max_length = max(c.measurement.length for c in candidates)
    shape = trials[0].frame.frame.data.shape
    half_window = float(
        np.clip(0.75 * max_length + 4.0 * fwhm, 6.0 * fwhm, 0.25 * min(shape))
    )
    stars = _scoring_stars(trials[0].frame, rotation, half_window, fwhm)
    if len(stars) == 0:
        for t in trials:
            t.residuals = TrailResiduals(along=np.array([]), across=np.array([]))
        return
    for t in trials:
        # the same projection as the catalog stars everywhere else in senpai, SIP included
        xy = world_to_pixel(t.frame.starfield.wcs, stars)
        t.residuals = trail_residuals(t.frame.frame.data, xy, rotation, half_window, fwhm)


def _scoring_stars(frame: RateTrackFrame, rotation: float, half_window: float, fwhm: float):
    """(ra, dec) of the brightest catalog stars whose trails cannot overlap a comparable star's."""
    catalog = [s for s in (frame.starfield.catalog_stars or []) if s.magnitude is not None]
    if not catalog:
        return np.empty((0, 2))
    catalog.sort(key=lambda s: s.magnitude)
    xy = np.array([[s.x, s.y] for s in catalog], dtype=float)
    mag = np.array([s.magnitude for s in catalog], dtype=float)
    theta = np.deg2rad(rotation)
    u = np.array([np.cos(theta), np.sin(theta)])
    v = np.array([-u[1], u[0]])
    chosen = []
    for i in range(len(catalog)):
        d = xy - xy[i]
        along, across = np.abs(d @ u), np.abs(d @ v)
        near = (along < 2 * half_window) & (across < 3 * fwhm) & (mag < mag[i] + SCORE_ISOLATION_DMAG)
        near[i] = False
        if near.any():
            continue
        chosen.append((catalog[i].ra, catalog[i].dec))
        if len(chosen) >= SCORE_MAX_STARS:
            break
    return np.array(chosen, dtype=float)


def _pick(
    trials: list[_Trial], min_stars: int, max_score_px: float = float("inf"), min_gain: float = 0.0
) -> _Trial | None:
    """Choose among the solved trials: the lowest score wins, ties stay with the previous path.

    - A challenger is eligible with at least ``min_stars`` measured trails and a score of at most
      ``max_score_px``. Above that the measurement no longer ranks WCSs: the nearest trail to a
      prediction 20 px off may be another star's, and choosing the lower of two such scores (22.8
      against 26.5 px on one simulated collect) made the frames worse against truth.
    - The best eligible challenger replaces the previous path if it scores lower by more than the
      tie tolerance and by at least ``min_gain`` of the previous path's score. The previous path's
      score counts however few trails it rests on: a few-trail score is noisy, but the challenger
      still has to beat it on ``min_stars`` trails, and a previous path 20-80 px off with only 2-4
      measurable trails is common on real collects.
    - Why a relative margin: a different streak changes every hop chained after this one, so a
      choice the score barely separates can lose whole frames downstream. Of the seven MDP
      collects that lost observations to a challenger, five had been won by less than 15% (1.978
      against 2.209 px, 2.382 against 2.707 px), and only one collect a challenger improved was
      that close.
    - The previous path did not solve, or none of its trails could be measured: the best eligible
      challenger is used, with no margin to beat.

    Returns the previous path's trial (or None when it did not solve) when no challenger qualifies,
    so the hop is then solved exactly as before.
    """
    legacy = next((t for t in trials if t.legacy), None)
    eligible = [
        t for t in trials
        if not t.legacy and t.residuals is not None and t.residuals.n >= min_stars
        and t.residuals.median_px <= max_score_px
    ]
    if not eligible:
        return legacy
    best_score = min(t.residuals.median_px for t in eligible)
    best = next(t for t in eligible if t.residuals.median_px <= best_score + SCORE_TIE_PX)
    measured_previous = legacy is not None and legacy.residuals is not None and legacy.residuals.n > 0
    if measured_previous:
        previous = legacy.residuals.median_px
        score = best.residuals.median_px
        if score >= previous - SCORE_TIE_PX or score > previous * (1.0 - min_gain):
            return legacy
    return best


def _frame_name(frame: RateTrackFrame) -> str | None:
    path = getattr(frame.frame, "file_path", None)
    if path:
        return os.path.basename(path)
    return frame.frame.header.get("ORCHCOMM") if frame.frame.header is not None else None


def _log_choice(
    frame_shift: FrameShift, trials: list[_Trial], chosen: _Trial | None, frame: str | None, seconds: float
) -> None:
    chosen_name = chosen.candidate.name if chosen is not None else "image (no credible candidate)"
    rows = []
    for t in trials:
        m = t.candidate.measurement
        row = {"name": t.candidate.name, "length_px": _num(m.length), "rotation_deg": _num(m.rotation)}
        if t.legacy:
            row["previous_path"] = True
        if t.failure is not None:
            row["failure"] = t.failure
        elif t.residuals is not None:
            row.update(
                n_stars=t.residuals.n,
                median_px=None if t.residuals.n == 0 else round(t.residuals.median_px, 3),
                along_px=None if t.residuals.n == 0 else round(float(np.median(t.residuals.along)), 3),
                across_px=None if t.residuals.n == 0 else round(float(np.median(t.residuals.across)), 3),
                wcs_status=str(getattr(t.frame.starfield.wcs_status, "value", t.frame.starfield.wcs_status)),
            )
        rows.append(row)
    logger.info(
        "Anchor hop %d->%d: streak candidate %s chosen (%s)",
        frame_shift.source_index, frame_shift.target_index, chosen_name,
        "; ".join(
            f"{r['name']} {r['length_px']}px: "
            + (r["failure"] if "failure" in r else f"{r.get('median_px')} px on {r.get('n_stars')} stars")
            for r in rows
        ),
    )
    # One machine-readable line per hop, for evaluation.
    logger.info(
        "STREAK_CANDIDATES %s",
        json.dumps(
            {
                "frame": frame,
                "seconds": round(seconds, 2),
                "source": frame_shift.source_index,
                "target": frame_shift.target_index,
                "chosen": chosen_name,
                "candidates": rows,
            }
        ),
    )


def _num(x: float) -> float | None:
    return round(float(x), 2) if x is not None and np.isfinite(x) else None


def _axial_mean(angles_deg: list[float]) -> float:
    """Mean of axial angles (0 == 180), in [0, 180)."""
    z = np.mean(np.exp(2j * np.deg2rad(np.asarray(angles_deg, dtype=float))))
    return float(np.rad2deg(np.angle(z)) / 2.0) % 180.0
