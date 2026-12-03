"""Candidate streak lengths for the sidereal-to-rate anchor hop, and the star-trail measurement
used to choose among them.

The anchor hop is the one place the rate-frame streak is measured with no prior. The matched-filter
seed in ``extract_streak_dims_robust`` takes the strongest response in the frame, and when the star
trails are long in pixels that is the rate-tracked target: a bright point at boresight. The seed is
then the shortest kernel tried, the cutout built from it truncates every trail, and the truncated
length becomes the kernel the WCS refinement convolves with. The refined WCS lands several pixels
along the trails (measured on a 0.53"/px simulated sensor: 12 px seed, 47 px measured for 85 px
trails, the frame's WCS 3.9" off).

So the hop no longer trusts one estimate. Estimators below each propose a streak geometry; the
caller solves the shift and refines the WCS once per distinct candidate and keeps the WCS that sits
best on the star trails in the image (``trail_residuals``), measured the same way for every
candidate.

Estimators are registered by name and the list to try is ``config.streak.length_candidates``. An
estimator returns a ``StreakMeasurement`` or None; a rotation of NaN asks for the orientation the
pixels give (``_empirical_rotation``), which is reliable even when a length is not: the truncated
measurement above still read 83.3 deg for an 83 deg trail.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import map_coordinates

from senpai.engine.detection.streak.extraction import (
    cross_corr,
    extract_streak_dims_robust,
    extract_streak_from_metadata,
    refine_robust_streak,
    streak_parameters_from_xcorr,
)
from senpai.engine.models.streak_measurement import StreakMeasurement

logger = logging.getLogger(__name__)

# Two candidates closer than this are the same candidate: solving the hop twice for them buys nothing.
DUPLICATE_LENGTH_FRACTION = 0.05
DUPLICATE_ROTATION_DEG = 3.0


@dataclass
class AnchorInputs:
    """What every estimator may use, prepared once per anchor hop.

    ``rate_data`` and ``sidereal_data`` are prepared exactly as ``solve_rate_from_sidereal``
    prepares them for the cross-correlation, so an estimator sees the pixels the solver sees.
    """

    sidereal_frame: object
    rate_frame: object
    rate_data: np.ndarray
    sidereal_data: np.ndarray
    pixel_fwhm: float
    # The trail direction the hop's star-validated shift gave when solved the previous way (the
    # legacy trial). Used for length-only estimates when the image extraction measured nothing.
    rotation_hint: float | None = None
    _cache: dict = field(default_factory=dict)

    def cached(self, name: str, compute: Callable[[], StreakMeasurement | None]):
        """Compute an estimate once per hop; other estimators may build on it."""
        if name not in self._cache:
            try:
                self._cache[name] = compute()
            except Exception as exc:  # an estimator that cannot run proposes nothing
                logger.warning("Streak estimator %s failed: %s", name, exc)
                self._cache[name] = None
        return self._cache[name]


@dataclass(frozen=True)
class StreakCandidate:
    """One proposed rate-frame streak geometry and the estimator it came from."""

    name: str
    measurement: StreakMeasurement


StreakEstimator = Callable[[AnchorInputs], StreakMeasurement | None]
ESTIMATORS: dict[str, StreakEstimator] = {}


def register_estimator(name: str) -> Callable[[StreakEstimator], StreakEstimator]:
    """Register a streak-length estimator under ``name`` (decorator)."""

    def wrap(fn: StreakEstimator) -> StreakEstimator:
        ESTIMATORS[name] = fn
        return fn

    return wrap


def _image(inputs: AnchorInputs) -> StreakMeasurement | None:
    """The unseeded robust extraction: the anchor hop's previous (and only) estimate."""

    def compute():
        measurement, psf, _ = extract_streak_dims_robust(
            inputs.rate_data, n_streaks=5, rotation=None, length=None, fwhm=inputs.pixel_fwhm
        )
        if measurement is None:
            return None
        refined, _ = refine_robust_streak(psf, measurement, frame_index=inputs.rate_frame.index)
        return refined

    return inputs.cached("image", compute)


def _header(inputs: AnchorInputs) -> StreakMeasurement | None:
    """Commanded track rate x exposure / plate scale, from the frame headers and the anchor WCS."""

    def compute():
        return extract_streak_from_metadata(
            inputs.rate_frame.frame_metadata,
            plate_scale_arcsec=inputs.sidereal_frame.starfield.wcs_metadata.x_ifov_arcsec,
            wcs_model=inputs.sidereal_frame.starfield.wcs,
        )

    return inputs.cached("header", compute)


@register_estimator("image")
def image_estimate(inputs: AnchorInputs) -> StreakMeasurement | None:
    """Empirical: the streak measured from the rate frame with no prior."""
    return _image(inputs)


@register_estimator("header")
def header_estimate(inputs: AnchorInputs) -> StreakMeasurement | None:
    """From the field of view and exposure: track rate x exposure / plate scale.

    Only the LENGTH is proposed. The orientation the headers imply depends on the sign convention
    of the track-rate cards, which is not consistent across sensors (one simulator writes the RA
    rate with the opposite sign to the fielded sensors, mirroring the angle), so the orientation is
    taken from the image measurement when there is one.
    """
    measured = _header(inputs)
    if measured is None:
        return None
    rotation = _empirical_rotation(inputs)
    return StreakMeasurement(
        rotation=measured.rotation if rotation is None else rotation, length=measured.length
    )


@register_estimator("image_seeded")
def image_seeded_estimate(inputs: AnchorInputs) -> StreakMeasurement | None:
    """Empirical, seeded with the header length: the robust extraction given a prior.

    The unseeded extraction sizes its cutout from its own seed; with the commanded length as the
    seed, the cutout holds the whole trail and the length is measured rather than assumed.
    """
    header = _header(inputs)
    if header is None:
        return None

    def compute():
        image = _image(inputs)
        measurement, psf, _ = extract_streak_dims_robust(
            inputs.rate_data,
            n_streaks=5,
            # only a seed: the extraction measures the angle itself
            rotation=image.rotation if image is not None
            else inputs.rotation_hint if inputs.rotation_hint is not None
            else header.rotation,
            length=header.length,
            fwhm=inputs.pixel_fwhm,
        )
        if measurement is None:
            return None
        refined, _ = refine_robust_streak(psf, measurement, frame_index=inputs.rate_frame.index)
        return refined

    return inputs.cached("image_seeded", compute)


@register_estimator("cross_correlation")
def cross_correlation_estimate(inputs: AnchorInputs) -> StreakMeasurement | None:
    """Empirical: the trail the sidereal x rate cross-correlation draws (point stars x trails)."""

    def compute():
        cc = cross_corr(inputs.sidereal_data, inputs.rate_data)
        # The trail is only measurable once the correlation is confined to where the shift can
        # be: unmasked, the measurement reads a peak near the centre (5.8-6.4 px for 85 px trails).
        # Confine it the way the solver does for a header-derived prior.
        radius = _header_shift_radius(inputs)
        if radius is not None:
            cy, cx = cc.shape[0] // 2, cc.shape[1] // 2
            y, x = np.ogrid[-cy : cc.shape[0] - cy, -cx : cc.shape[1] - cx]
            cc[x * x + y * y > radius * radius] = np.min(cc)
        measured, _ = streak_parameters_from_xcorr(
            cc,
            plate_scale_arcsec=inputs.sidereal_frame.starfield.wcs_metadata.x_ifov_arcsec,
            seeing_fwhm_pixels=inputs.pixel_fwhm,
        )
        return measured

    return inputs.cached("cross_correlation", compute)


def _header_shift_radius(inputs: AnchorInputs) -> float | None:
    """3x the shift the header track rate implies between the two exposures, as the solver uses."""
    header = _header(inputs)
    if header is None or header.length <= 10:
        return None
    rate_exp = float(inputs.rate_frame.frame.header.get("EXPTIME", 1))
    sid_exp = float(inputs.sidereal_frame.frame.header.get("EXPTIME", 1))
    gap = abs((inputs.sidereal_frame.timestamp - inputs.rate_frame.timestamp).total_seconds())
    return 3.0 * header.length / rate_exp * (gap + 0.5 * sid_exp + 0.5 * rate_exp)


def _empirical_rotation(inputs: AnchorInputs) -> float | None:
    """The trail orientation from the pixels: the image extraction, else the direction of the
    star-validated shift (``rotation_hint``), else the seeded extraction, else the
    cross-correlation. None if none of them gave one."""
    image = _image(inputs)
    if image is not None and np.isfinite(image.rotation):
        return float(image.rotation)
    if inputs.rotation_hint is not None and np.isfinite(inputs.rotation_hint):
        return float(inputs.rotation_hint)
    for estimate in (ESTIMATORS.get("image_seeded"), ESTIMATORS.get("cross_correlation")):
        if estimate is None:
            continue
        measured = estimate(inputs)
        if measured is not None and measured.rotation is not None and np.isfinite(measured.rotation):
            return float(measured.rotation)
    return None


def build_candidates(
    names: list[str], inputs: AnchorInputs, existing: list[StreakCandidate] = ()
) -> list[StreakCandidate]:
    """Run the named estimators in order and drop near-duplicates (the earlier one is kept).

    Args:
        existing: geometry already being tried (the legacy solve's streak); a new estimate that
            duplicates one of them is not tried again, and they are not returned.

    Raises:
        ValueError: a name that is not a registered estimator (a configuration error).
    """
    unknown = [n for n in names if n not in ESTIMATORS]
    if unknown:
        raise ValueError(
            f"Unknown streak length estimator(s) {unknown}; registered: {sorted(ESTIMATORS)}"
        )
    candidates: list[StreakCandidate] = list(existing)
    for name in names:
        measured = ESTIMATORS[name](inputs)
        if measured is None or not np.isfinite(measured.length) or measured.length <= 0:
            logger.info("Streak candidate %s: no estimate", name)
            continue
        if not np.isfinite(measured.rotation):
            rotation = _empirical_rotation(inputs)
            if rotation is None:
                logger.info("Streak candidate %s: no orientation available", name)
                continue
            measured = StreakMeasurement(rotation=rotation, length=measured.length, fwhm=measured.fwhm)
        if measured.fwhm is None:
            measured = StreakMeasurement(
                rotation=measured.rotation, length=measured.length, fwhm=inputs.pixel_fwhm
            )
        duplicate = next((c for c in candidates if _same(c.measurement, measured)), None)
        if duplicate is not None:
            logger.info(
                "Streak candidate %s (%.1f px, %.1f deg) duplicates %s; not tried separately",
                name, measured.length, measured.rotation, duplicate.name,
            )
            continue
        logger.info(
            "Streak candidate %s: length=%.1f px, rotation=%.1f deg, fwhm=%.1f",
            name, measured.length, measured.rotation, measured.fwhm,
        )
        candidates.append(StreakCandidate(name=name, measurement=measured))
    return candidates[len(existing):]


def _same(a: StreakMeasurement, b: StreakMeasurement) -> bool:
    d_rot = abs(a.rotation - b.rotation) % 180.0
    d_rot = min(d_rot, 180.0 - d_rot)
    return abs(a.length - b.length) <= DUPLICATE_LENGTH_FRACTION * max(a.length, b.length) and (
        d_rot <= DUPLICATE_ROTATION_DEG
    )


# --- Scoring a WCS against the star trails --------------------------------------------------


@dataclass(frozen=True)
class TrailResiduals:
    """Per-star offset of the trail midpoint in the image from where a WCS puts the star (px).

    ``along`` is measured along the trail direction, ``across`` perpendicular to it.
    """

    along: np.ndarray
    across: np.ndarray

    @property
    def n(self) -> int:
        return int(self.along.size)

    @property
    def median_px(self) -> float:
        """The score: median distance between predicted position and trail midpoint."""
        if self.n == 0:
            return float("inf")
        return float(np.median(np.hypot(self.along, self.across)))


def trail_residuals(
    image: np.ndarray,
    positions_xy: np.ndarray,
    rotation_deg: float,
    half_window_px: float,
    fwhm_px: float,
    min_snr: float = 5.0,
) -> TrailResiduals:
    """Measure, for each predicted star position, where the star's trail actually is.

    For each position, the flux profile along the trail direction is sampled over
    ``+-half_window_px`` (averaged across a band one FWHM wide, background from two parallel bands
    a few FWHM to either side). The contiguous above-half-maximum run nearest the prediction is the
    trail; its midpoint gives the along-track offset. The across-track offset is the flux centroid
    of a perpendicular profile through that midpoint.

    The measurement uses no streak length: a candidate's length enters only through the WCS it
    produced, and through which trails that WCS lets this measurement find.

    Args:
        image: the rate frame's pixels.
        positions_xy: (N, 2) predicted (x, y) positions, 0-based pixels.
        rotation_deg: trail orientation in degrees (x axis = 0, axial).
        half_window_px: half-length of the along-track profile; longer than half any candidate trail.
        fwhm_px: point-spread FWHM in pixels.
        min_snr: a profile whose peak is below this many noise sigmas is skipped.

    Returns:
        TrailResiduals for the positions that gave a measurable trail.
    """
    theta = np.deg2rad(rotation_deg)
    u = np.array([np.cos(theta), np.sin(theta)])
    v = np.array([-u[1], u[0]])
    width = max(1, int(round(fwhm_px)))
    across_offsets = np.arange(-width, width + 1)
    bg_offset = max(4.0 * fwhm_px, 6.0)
    s = np.arange(-int(np.ceil(half_window_px)), int(np.ceil(half_window_px)) + 1, dtype=float)
    perp = np.arange(-int(np.ceil(3 * fwhm_px)), int(np.ceil(3 * fwhm_px)) + 1, dtype=float)
    h, w = image.shape
    margin = half_window_px + bg_offset + width + 2

    along_out, across_out = [], []
    for x0, y0 in np.asarray(positions_xy, dtype=float):
        if not (margin <= x0 < w - margin and margin <= y0 < h - margin):
            continue
        p = np.array([x0, y0])

        def band(offset: float) -> np.ndarray:
            pts = p + np.outer(s, u)[:, None, :] + ((across_offsets + offset)[None, :, None] * v)
            vals = map_coordinates(image, [pts[..., 1].ravel(), pts[..., 0].ravel()], order=1)
            return vals.reshape(len(s), len(across_offsets)).mean(axis=1)

        on = band(0.0)
        bg_plus, bg_minus = band(bg_offset), band(-bg_offset)
        bg = 0.5 * (bg_plus + bg_minus)
        prof = on - bg
        # Per-sample noise of one band from the difference of the two background bands (it holds
        # no trail): sigma_band = std(diff) / sqrt(2). The profile is one band minus the mean of
        # two, so its noise is sigma_band * sqrt(1.5).
        diff = bg_plus - bg_minus
        sigma_band = 1.4826 * np.median(np.abs(diff - np.median(diff))) / np.sqrt(2.0)
        noise = sigma_band * np.sqrt(1.5)
        peak = float(np.max(prof))
        if not np.isfinite(peak) or peak <= 0 or (noise > 0 and peak / noise < min_snr):
            continue
        above = prof >= 0.5 * peak
        idx = np.flatnonzero(above)
        runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
        run = min(runs, key=lambda r: 0.0 if s[r[0]] <= 0 <= s[r[-1]] else min(abs(s[r[0]]), abs(s[r[-1]])))
        lo = _crossing(s, prof, run[0], -1, 0.5 * peak)
        hi = _crossing(s, prof, run[-1], +1, 0.5 * peak)
        mid_along = 0.5 * (lo + hi)
        # across-track centroid through the midpoint, averaged over the central half of the run
        half_run = max(1.0, 0.25 * (hi - lo))
        along_samples = np.linspace(mid_along - half_run, mid_along + half_run, 5)
        pts = p + along_samples[:, None, None] * u + perp[None, :, None] * v
        cut = map_coordinates(image, [pts[..., 1].ravel(), pts[..., 0].ravel()], order=1)
        cut = cut.reshape(len(along_samples), len(perp)).mean(axis=0)
        cut = np.clip(cut - np.median(bg), 0, None)
        if cut.sum() <= 0:
            continue
        along_out.append(mid_along)
        across_out.append(float((cut * perp).sum() / cut.sum()))
    return TrailResiduals(along=np.asarray(along_out), across=np.asarray(across_out))


def _crossing(s: np.ndarray, prof: np.ndarray, i: int, step: int, level: float) -> float:
    """Sub-pixel position where the profile crosses ``level`` stepping outward from sample ``i``."""
    j = i + step
    if j < 0 or j >= len(s):
        return float(s[i])
    a, b = prof[i], prof[j]
    if a == b:
        return float(s[i])
    t = (a - level) / (a - b)
    return float(s[i] + t * (s[j] - s[i]))
