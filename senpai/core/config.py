import logging
from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, model_validator

logger = logging.getLogger(__name__)

# Global singleton instance
_config_instance: Optional["AppConfig"] = None


def load_yaml(path: Path) -> dict:
    """Load YAML file into dictionary."""
    try:
        with path.open() as f:
            data = yaml.safe_load(f)
            return data.get("app", {})
    except Exception as e:
        logger.error(f"Failed to load config from {path}: {e}")
        return {}


class LoggingConfig(BaseModel):
    """Logging configuration"""

    level: str = "INFO"

    model_config = ConfigDict(frozen=True)


class PlottingConfig(BaseModel):
    """Plotting configuration"""

    debug: bool = Field(description="Debug Plots")
    review: bool = Field(description="Review Plots")
    photometry: bool = Field(default=False, description="Photometry Plots")
    psfs: bool = Field(
        default=False,
        description="Per-frame empirical PSF plots: a stacked-star PSF panel for "
        "sidereal frames and a stacked-streak panel for rate frames (small, "
        "~<1MB each; separate from the heavy `debug` kernel/CC plots). A little "
        ".npy stamp is saved alongside so the panels regenerate after the fact.",
        validation_alias=AliasChoices("psfs", "streak"),
    )
    paper_ready: bool = Field(
        default=False,
        description="Also emit a title-less '<name>_clean.<ext>' copy of each saved "
        "figure (PSF panels + night calibration/observability plots), for dropping "
        "into a paper where the caption replaces the on-figure title. The normal "
        "titled figure is still written.",
    )


class FastSolveConfig(BaseModel):
    """Native fast-solve tier settings (solver_mode 'tetra3'/'chain'); never read by 'dotnet'."""

    mirror_dir: str | None = Field(
        default=None,
        description="Local Gaia mirror directory (the T0 refine catalog; see astroeasy.catalog.mirror)",
    )
    tetra3_db_path: str | None = Field(
        default=None,
        description="tetra3 pattern database (.npz) for the T1 lost-in-space matcher",
    )
    sensor_profile: str | None = Field(
        default=None,
        description="Sensor profile YAML (measured geometry + acceptance-gate thresholds)",
    )


class AstrometryConfig(BaseModel):
    """Astrometry(.net) configuration"""

    pipeline_mode: Literal["full", "detect_solve", "detect"] = Field(
        default="full",
        description="How much of the sidereal pipeline to run. 'full' = detect -> solve -> "
        "refine -> catalog -> catalog FWHM, followed by the downstream collect passes "
        "(the default; unchanged behavior). 'detect_solve' = detect + plate solve, then "
        "stop: the frame keeps a WCS (and so a plate scale, via wcs_metadata) but skips "
        "WCS refinement, the catalog query, catalog FWHM, and photometry. 'detect' = "
        "point-source detection only, no solve attempted. Both reduced modes report the "
        "detection-stage FWHM in detection_metadata.pixel_fwhm and fwhm_stats, and leave "
        "starfield.fit False -- which is what keeps every downstream collect pass skipped. "
        "Intended for a dedicated SENPAI instance that only needs fast per-frame FWHM "
        "(e.g. autofocus sweeps); reduced modes cover sidereal frames only.",
    )
    solver_mode: Literal["dotnet", "tetra3", "chain"] = Field(
        default="dotnet",
        description="Plate-solve engine: 'dotnet' = astrometry.net via astroeasy (the original "
        "path), 'tetra3' = native catalog tiers only (T0 refine + T1 pattern match, no "
        "astrometry.net required), 'chain' = full escalation cascade (native tiers first, "
        "astrometry.net backstop)",
    )
    fast_solve: FastSolveConfig = Field(
        default_factory=FastSolveConfig,
        description="Settings for the native fast-solve tiers (only read when solver_mode != 'dotnet')",
    )
    indices_series: str = Field(
        description="Indices series (5200/5200_LITE/5200_SENPAI/4100/5200_LITE_4100/4200/CUSTOM)"
    )
    indices_path: str = Field(description="Local indices path")
    max_sources: int = Field(description="Maximum number of sources to solve for")
    min_sources_for_attempt: int = Field(description="Minimum number of sources to attempt astrometry")
    min_width_degrees: float = Field(description="Minimum width in degrees")
    max_width_degrees: float = Field(description="Maximum width in degrees")
    cpulimit_seconds: int = Field(description="CPU limit in seconds")
    docker_image: str | None = Field(description="Docker image name")
    reduce_field_by_radius: float | None = Field(
        default=None,
        description="Reduce field to sources within this radius as % of image circle (null=full field, 1.0=circle contained by width/height)",
    )
    tweak_order: int = Field(
        default=3,
        description="SIP polynomial order for astrometry.net solve-field (2-5, higher for extreme pincushion distortion)",
    )
    sip_refit_order: int = Field(
        default=7,
        description="SIP order for post-solve refit using catalog stars (3-9, higher for extreme/complex distortion patterns)",
    )
    sip_refit_enabled: bool = Field(
        default=True,
        description="Enable SIP refit after initial solve using catalog stars for better edge distortion fitting",
    )
    verify_solution: bool = Field(
        default=True,
        description="Run astrometry.net's verify/re-tweak step after a solve (astroeasy "
        "`verify_solution`). It re-fits the solution against the deepest index covering the field, "
        "which usually tightens it; the reference-star list is the solve's either way. Set false "
        "to keep the solve's own, unverified solution.",
    )


class StarCatalogConfig(BaseModel):
    """Star catalog configuration"""

    type: str = Field(description="Star catalog type")
    path: Optional[str] = Field(
        default=None,
        description="Star catalog path (required for local catalogs like SSTRC7, not needed for online catalogs like SDSS)",
    )
    faint_limit: float | None = Field(
        default=18.0,
        description="Default faint magnitude limit for online catalogs (e.g., Gaia G); "
        "set to None to use the service default.",
    )
    max_stars_per_frame: int | None = Field(
        default=None,
        description="Cap on catalog stars returned per frame for callers that "
        "request the full catalog (max_stars=None). Applied as a magnitude-"
        "stratified subsample so completeness statistics survive; bounds the "
        "per-frame memory/CPU on dense galactic-plane fields (a 74k-star field "
        "needed ~30 GB/worker uncapped). None = unbounded.",
    )

    @model_validator(mode="after")
    def validate_catalog_config(self):
        """Validate that path is provided for local catalogs but not required for online catalogs."""
        # Online catalogs don't need a path
        if self.type in ["sdss", "gaia"]:
            return self  # Path can be None for online catalogs

        # Local catalogs require a path (gaia_local = trimmed Gaia mirror dir)
        if self.type in ["sstrc7", "gaia_local"] and self.path is None:
            raise ValueError(f"path is required for catalog type '{self.type}'")

        return self


class RuntimeConfig(BaseModel):
    """CLI runtime configuration"""

    run_id: str = Field(default="senpai", description="Run identifier")
    output_dir: str = Field(default=".", description="Output directory")
    save_processed_fits: bool = Field(
        default=True,
        description="Write per-frame *_processed.fits next to the results. "
        "Needed for decoupled replotting, but ~260 MB/frame on 8k sensors "
        "(~94% of a night's output) — full-night runs disable it via "
        "`senpai-burr night --no-processed-fits`.",
    )

    model_config = ConfigDict(frozen=False)  # Allow updates to Runtime config


class DetectionConfig(BaseModel):
    """Detection configuration"""

    detect: bool = Field(default=False, description="Detect point sources")
    detect_streaks: bool = Field(default=True, description="Run streak detection when detect=True")
    snr_threshold: float = Field(default=3.0, description="SNR threshold")
    verbose: bool = Field(default=False, description="Verbose mode")
    streak_correlation_radius_fwhm: float = Field(
        default=5.0, description="Match radius for cross-frame streak correlation, in FWHM units"
    )
    streak_angle_tolerance_deg: float = Field(
        default=15.0, description="Angle tolerance for cross-frame streak matching"
    )
    measure_hfr: bool = Field(
        default=False,
        description=(
            "Also measure the median half-flux radius of sidereal detections "
            "(DetectionMetadata.pixel_hfr). Costs one extra segmentation pass, "
            "~0.15-0.5 s per 5 Mpix frame. Off by default; always on in "
            "pipeline_mode 'detect', which is what focus sweeps request."
        ),
    )


class VariableKernelConfig(BaseModel):
    """Configuration for variable streak kernels driven by WCS distortion."""

    enable: bool = Field(
        default=False,
        description="Enable variable streak kernels for rate-track refinement when distortion is high",
    )
    angle_thresh_deg: float = Field(
        default=1.0,
        description="Minimum max_angle_variation_deg required to enable variable kernels",
    )
    length_thresh_fraction: float = Field(
        default=0.05,
        description="Minimum max_length_variation_fraction required to enable variable kernels",
    )
    diagnostics_max_stars: int = Field(
        default=16,
        description="Maximum number of stars to use for variable-kernel diagnostics plots",
    )
    diagnostics_grid_nx: int = Field(
        default=4,
        description="Number of grid points in x for kernel diagnostic mosaics",
    )
    diagnostics_grid_ny: int = Field(
        default=4,
        description="Number of grid points in y for kernel diagnostic mosaics",
    )


class StreakDetectionConfig(BaseModel):
    """Configuration for streak-specific detection options."""

    variable_kernel: VariableKernelConfig = Field(
        default_factory=VariableKernelConfig,
        description="Variable-kernel configuration for streak WCS refinement",
    )
    symmetric_border_removal: bool = Field(
        default=True,
        description="When removing border-crossing streaks before the rate-rate "
        "cross-correlation, also fill the counterpart region (blob translated by "
        "±expected drift) in the OTHER frame. Deleting a streak from only one "
        "frame breaks its correlation pair and lets a mis-pair of two different "
        "stars win the CC peak — the proven cause of reversed/aliased shifts. "
        "Falls back to per-frame removal when no drift estimate exists.",
    )
    reconcile_with_chain: bool = Field(
        default=True,
        description="Overrule a degenerate or deviant per-frame streak model "
        "(length==fwhm blob fits, lengths off by >reconcile_length_tolerance, "
        "axes misaligned with the drift) with chain-derived geometry "
        "(drift rate x exposure along the drift axis) once hops are solved",
    )
    reconcile_length_tolerance: float = Field(
        default=0.5,
        description="Fractional disagreement with rate x exposure beyond which "
        "the extracted streak length is replaced",
    )
    reconcile_angle_tolerance_deg: float = Field(
        default=25.0,
        description="Misalignment between streak axis and drift axis beyond "
        "which the extracted angle is replaced",
    )
    length_candidates: list[str] = Field(
        default=["image", "header", "image_seeded"],
        description="Streak-length estimators tried on the sidereal-to-rate anchor hop, in "
        "order. Each distinct estimate is used to solve the hop and refine the rate frame's "
        "WCS, and the WCS that sits best on the star trails in the image is kept (ties go to "
        "the earlier estimator). Registered estimators: 'image' (measured from the rate frame, "
        "no prior), 'header' (track rate x exposure / plate scale), 'cross_correlation' (the "
        "trail in the sidereal x rate cross-correlation), 'image_seeded' (measured from the "
        "rate frame with the header length as its seed). ['image'] alone is the previous "
        "behaviour: one unseeded extraction, no comparison. 'cross_correlation' is registered "
        "but not in the default: confined only by the header-derived search radius (wider than "
        "the frame on the case it was built for), it read 5.8-6.4 px for 85 px trails and its "
        "shift never validated.",
    )
    length_candidate_min_stars: int = Field(
        default=5,
        description="Fewest measured star trails for a candidate to replace the previous path. "
        "The previous path's own score counts however few trails it rests on.",
    )
    length_candidate_min_gain: float = Field(
        default=0.15,
        ge=0.0,
        lt=1.0,
        description="Fraction by which a candidate's trail score must beat the previous path's "
        "for the candidate to replace it, when the previous path's trails could be measured. A "
        "different streak changes every hop chained after this one, so a choice the score barely "
        "separates can lose whole frames: on MDP, five of the seven collects that lost "
        "observations to a candidate had chosen it by less than 15%.",
    )
    length_candidate_max_score_px: float = Field(
        default=10.0,
        description="Highest trail score (px) at which a candidate can replace the previous "
        "path. Above it the measurement no longer ranks WCSs. On MDP and simulated collects, "
        "frames that still produced correlated observations scored up to ~5 px, and every "
        "candidate scoring 15 px or more was wrong.",
    )


class ValidationConfig(BaseModel):
    """Configuration for box-based shift validation in rate tracking"""

    box_size: int = Field(
        default=11,
        description="Box size (pixels) around each star for lightweight validation",
    )
    n_random_trials: int = Field(default=8, description="Number of random shifts to test against proposed shift")
    random_radius_pixels: int = Field(default=40, description="Radius (pixels) for random shift generation")

    # Validation thresholds
    min_correlation_ratio: float = Field(
        default=0.98,
        description="Proposed shift must be within this ratio of best correlation (0.98 = within 2%)",
    )
    min_absolute_correlation: float = Field(
        default=0.6, description="Minimum absolute correlation required for validation"
    )
    lenient_absolute_correlation: float = Field(
        default=0.55,
        description="Lenient absolute correlation threshold when correlation ratio >= 0.93 (for cases with few stars)",
    )
    fewer_stars_correlation_ratio: float = Field(
        default=0.985,
        description="Stricter correlation ratio required when the proposed shift has "
        "fewer matched stars than the best trial. Was a hardcoded 0.99, which "
        "razor-thin-rejected correct shifts (ratio ~0.987) and fell through to a "
        "flipped shift; 0.985 keeps mild extra strictness over the base ratio.",
    )
    noise_correlation_ratio: float = Field(
        default=0.99,
        description="Strict correlation ratio required when >=3 random trials beat "
        "the proposed shift's star count (strong noise-correlation signal).",
    )
    noise_min_absolute_correlation: float = Field(
        default=0.70,
        description="Strict absolute-correlation floor for the same noise-signal case.",
    )
    max_validation_stars: int = Field(default=50, description="Maximum number of stars to use for validation")
    max_shift_trials: int = Field(
        default=10,
        ge=1,
        description="Shift candidates (cross-correlation peaks) each frame-to-frame search tries, "
        "sidereal->rate and rate->rate, before giving up on the hop. The correct shift can sit "
        "behind a sign-flipped decoy and side-lobes of peaks already tried, so a hop that fails "
        "at 10 can succeed with more; a failed hop takes the WCS of the frames after it.",
    )
    test_negated_shift: bool = Field(
        default=True,
        description="Also correlate the negated shift; reject the proposed shift if its "
        "negation correlates better (guards against the rate-rate direction ambiguity)",
    )
    negated_rejection_ratio: float = Field(
        default=1.05,
        description="Reject the proposed shift when corr(-shift) > ratio * corr(shift) "
        "and the shift is larger than a few pixels",
    )


class WCSValidationConfig(BaseModel):
    """Absolute post-refinement WCS validation.

    Tests for real star flux at the pixel positions the refined WCS predicts
    for the brightest catalog stars, against a random-position null and an
    offset control grid. Catches WCS solutions that are internally consistent
    but globally wrong (e.g. poisoned by a bad frame-to-frame shift), which
    the relative fallback-based checks cannot see.
    """

    enable: bool = Field(default=True, description="Run absolute WCS validation after refinement")
    n_stars: int = Field(default=30, description="Brightest in-bounds catalog stars to test")
    min_stars: int = Field(
        default=8,
        description="Minimum testable stars for a verdict; below this the result is indeterminate",
    )
    n_random: int = Field(default=500, description="Random positions for the null distribution")
    significance_percentile: float = Field(
        default=99.0, description="Null percentile a star's flux must exceed to count as significant"
    )
    min_frac_significant: float = Field(
        default=0.12,
        description="Minimum fraction of significant stars for the WCS to pass. "
        "Calibrated on the 2024 tako calsat set: genuinely poisoned WCS frames "
        "score <=0.04 and correct ones >=0.16 even under heavy moonlight.",
    )
    control_margin: float = Field(
        default=0.10,
        description="Pass additionally requires frac_significant >= control fraction + this margin",
    )
    control_offset_px: int = Field(
        default=300, description="Pixel offset applied to predictions for the control grid"
    )
    background_block_px: int = Field(
        default=32, description="Block size for the coarse median background model"
    )


class ChainGateConfig(BaseModel):
    """Consistency gate for the frame-to-frame shift chain.

    Under rate tracking the star drift rate (shift / time gap) is nearly
    constant across an observation, so a solved hop whose rate reverses
    direction or deviates grossly from the accepted-chain median is almost
    certainly a mis-solve. One such hop silently poisons the WCS of every
    frame chained beyond it.
    """

    enable: bool = Field(default=True, description="Enable the shift-chain consistency gate")
    min_history_hops: int = Field(
        default=2, description="Accepted rate-rate hops required before the gate activates"
    )
    max_rate_deviation_fraction: float = Field(
        default=0.5,
        description="Reject a hop whose drift rate deviates from the chain median by more than "
        "this fraction of the median magnitude",
    )
    min_rate_deviation_px_s: float = Field(
        default=3.0, description="Absolute deviation floor (px/s) so slow chains aren't over-gated"
    )
    retry_predicted_shift: bool = Field(
        default=True,
        description="When a rate-rate search finds no validated shift, or ends on one the chain "
        "contradicts, try the shift the accepted chain predicts (validated like any other)",
    )
    retry_min_history_hops: int = Field(
        default=1,
        description="Accepted rate-rate hops required before a hop whose search validated nothing is "
        "retried at the shift the chain predicts. Below min_history_hops the prediction never replaces "
        "a validated shift",
    )


class ExposureTimeConfig(BaseModel):
    """Configuration for exposure time header keys"""

    exposure_time_keys: list[str] = Field(default_factory=list, description="FITS header keys for exposure time")


class ObservationTimeConfig(BaseModel):
    """Configuration for observation time header keys"""

    observation_time_keys: list[str] = Field(default_factory=list, description="FITS header keys for observation time")
    format: str = Field(
        default="iso",
        description="Time format (supported: 'iso', or use datetime format code '%Y-%m-%dT%H:%M:%S.%f' or similar)",
    )


class SiteConfig(BaseModel):
    """Configuration for observatory site header keys"""

    site_latitude_keys: list[str] = Field(default_factory=list, description="FITS header keys for site latitude")
    site_longitude_keys: list[str] = Field(default_factory=list, description="FITS header keys for site longitude")
    site_altitude_keys: list[str] = Field(default_factory=list, description="FITS header keys for site altitude")
    positional_format: str = Field(
        default="sexagesimal",
        description="Format for positional values (supported: 'sexagesimal', 'float')",
    )
    positional_unit: str = Field(default="degrees", description="Unit for positional values")
    altitude_unit: str = Field(default="kilometers", description="Unit for altitude")


class PointingConfig(BaseModel):
    """Configuration for telescope pointing header keys"""

    boresight_azimuth_keys: list[str] = Field(
        default_factory=list, description="FITS header keys for boresight azimuth"
    )
    boresight_altitude_keys: list[str] = Field(
        default_factory=list, description="FITS header keys for boresight altitude"
    )
    ra_dec_format: str = Field(
        default="sexagesimal",
        description="Format for RA and DEC (supported: 'sexagesimal', 'float')",
    )
    ra_units: str = Field(default="hours", description="Unit for RA (supported: 'hours', 'degrees')")
    dec_units: str = Field(default="degrees", description="Unit for DEC")
    target_ra_keys: list[str] = Field(default_factory=list, description="FITS header keys for target RA")
    target_dec_keys: list[str] = Field(default_factory=list, description="FITS header keys for target DEC")


class TrackingConfig(BaseModel):
    """Configuration for telescope tracking header keys"""

    track_ra_rate_keys: list[str] = Field(default_factory=list, description="FITS header keys for RA tracking rate")
    track_dec_rate_keys: list[str] = Field(default_factory=list, description="FITS header keys for DEC tracking rate")
    track_ra_rate_unit: str = Field(default="arcseconds/second", description="Unit for RA tracking rate")
    track_dec_rate_unit: str = Field(default="arcseconds/second", description="Unit for DEC tracking rate")
    track_mode_keys: list[str] = Field(default_factory=list, description="FITS header keys for tracking mode")
    data_fallback_enabled: bool = Field(
        default=True,
        description="When a frame has no usable TRKMODE, look at the pixels (round "
        "sources -> sidereal, streaked+aligned -> rate) to settle sidereal-vs-rate. "
        "Only runs when the header can't decide, so it costs nothing on metadata-tagged "
        "frames; set false to fall back to rate magnitude alone.",
    )
    sidereal_rate_threshold_arcsec_per_second: float = Field(
        default=1.0,
        description="When classifying by RA/DEC rate magnitude (no TRKMODE), |rate| at or "
        "below this is treated as sidereal, above as rate.",
    )


class HeadersConfig(BaseModel):
    """Configuration for FITS header mappings"""

    exposure_time: ExposureTimeConfig = Field(
        default_factory=ExposureTimeConfig,
        description="Exposure time header configuration",
    )
    observation_time: ObservationTimeConfig = Field(
        default_factory=ObservationTimeConfig,
        description="Observation time header configuration",
    )
    site: SiteConfig = Field(default_factory=SiteConfig, description="Site header configuration")
    pointing: PointingConfig = Field(default_factory=PointingConfig, description="Pointing header configuration")
    tracking: TrackingConfig = Field(default_factory=TrackingConfig, description="Tracking header configuration")
    filter_keys: list[str] = Field(
        default=["FILTER", "FILTER1", "INSFILTE"],
        description="FITS header keys for observation filter",
    )


class PhotometryConfig(BaseModel):
    """Configuration for photometry measurements.

    Single source of truth for all photometry knobs — the engine
    (senpai.engine.photometry.utils) uses this class directly.
    """

    # Aperture photometry: fixed aperture size as multiple of FWHM
    aperture_radius_factor: float = Field(default=2.0, description="Aperture radius as multiple of FWHM")

    # Background annulus
    bg_inner_factor: float = Field(default=3.0, description="Background inner radius as multiple of FWHM")
    bg_outer_factor: float = Field(default=5.0, description="Background outer radius as multiple of FWHM")

    # Quality thresholds
    min_snr: float = Field(default=3.0, description="Minimum signal-to-noise ratio for the quality flag")
    max_crowding: float = Field(default=0.3, description="Maximum crowding factor for the quality flag")

    # Crowding / blending control for calibration stars. Used when selecting
    # stars for zero point and limiting magnitude, to avoid blended sources.
    isolation_radius_factor: float = Field(
        default=2.0, description="Isolation radius in units of photometric aperture radius"
    )
    isolation_delta_mag: float = Field(
        default=2.0, description="Minimum magnitude difference for a 'much brighter' neighbor"
    )

    # Limiting magnitude estimation
    limiting_snr: float = Field(
        default=3.0,
        description="SNR threshold used when estimating limiting magnitude (e.g., 3 or 5).",
    )
    limiting_completeness_fraction: float = Field(
        default=0.5,
        description="Completeness fraction for limiting magnitude (e.g., 0.5 for 50% of catalog stars above limiting_snr).",
    )
    completeness_isolate: bool = Field(
        default=True,
        description="Drop catalog stars blended with brighter neighbors from the completeness curve",
    )

    # Zero-point star selection. The ZP must come from well-measured stars only:
    # a faint catalog tail (where forced photometry latches onto neighbour flux /
    # trails and reports a spurious SNR floor) biases the median ZP up by ~1 mag.
    zp_min_snr: float = Field(default=20.0, description="Only stars at/above this SNR contribute to the zero point")
    zp_max_crowding: float = Field(default=0.2, description="...and below this crowding factor")
    zp_sigma_clip: float = Field(default=3.0, description="Sigma-clip threshold on the per-star ZP values")
    zp_min_stars: int = Field(default=8, description="Need at least this many stars to trust the high-SNR cut")

    # Uncertainty estimation
    include_read_noise: bool = Field(default=True, description="Include read noise in uncertainty")
    read_noise: float = Field(default=5.0, description="Read noise in electrons")
    gain: float = Field(default=1.0, description="Gain in electrons per ADU")

    # Magnitude selection for open band observations
    preferred_filters: list[str] = Field(
        default=["Johnson_V", "Johnson_R", "Sloan_r", "Gaia_G", "Sloan_g", "Johnson_B"],
        description="Preferred filters in order of preference",
    )

    # Multi-band calibration
    target_bands: list[str] = Field(
        default=["Johnson_V", "Sloan_r", "Gaia_G"],
        description="Target photometric bands for multi-band zero point calibration",
    )
    color_index_bands: tuple[str, str] = Field(
        default=("Gaia_BP", "Gaia_RP"),
        description="Bands forming the color index for color-term corrections",
    )
    enable_color_terms: bool = Field(
        default=True,
        description="Enable color term corrections in multi-band calibration",
    )


class CalibrationsConfig(BaseModel):
    """Configuration for calibration frames (flats, darks, etc.)"""

    master_flats_dir: str | None = Field(default=None, description="Directory containing master flat files")
    master_darks_dir: str | None = Field(default=None, description="Directory containing master dark files")
    auto_apply_flats: bool = Field(
        default=False,
        description="Automatically apply master flats during preprocessing",
    )
    auto_apply_darks: bool = Field(
        default=False,
        description="Automatically apply master darks during preprocessing",
    )
    dark_matching_headers: list[str] = Field(
        default=["XBINNING", "EXPTIME"],
        description="FITS header keywords that must match for dark frames (exposure time is handled separately)",
    )
    flat_matching_headers: list[str] = Field(
        default=["XBINNING", "FILTER"],
        description="FITS header keywords that must match for flat frames",
    )
    max_dark_exposure_ratio: float = Field(
        default=2.0,
        description="Maximum ratio between image and dark exposure times for automatic scaling",
    )

    # Preprocessing steps configuration
    auto_remove_row_median: bool = Field(
        default=True,
        description="Automatically remove row medians during preprocessing",
    )
    auto_remove_column_median: bool = Field(
        default=True,
        description="Automatically remove column medians during preprocessing",
    )
    auto_subtract_background: bool = Field(
        default=True,
        description="Automatically subtract background during preprocessing",
    )

    # Background subtraction parameters
    background_box_size: int = Field(default=20, description="Box size for background estimation")
    background_filter_size: int = Field(default=3, description="Filter size for background estimation")
    background_exclude_percentile: float = Field(
        default=50.0, description="Percentile to exclude in background estimation"
    )
    background_sigma: float = Field(default=3.0, description="Sigma for background estimation")
    background_maxiters: int = Field(default=10, description="Maximum iterations for background estimation")

    # Image scaling configuration
    auto_scale_images: bool = Field(default=False, description="Automatically scale images to optimize FWHM")
    scaling_method: str = Field(
        default="block_median",
        description="Scaling method: 'block_median' (fast + hot pixel removal) or 'blur_decimate' (better photometry)",
    )
    target_fwhm: float = Field(default=3.0, description="Target FWHM in pixels after scaling")
    oversample_threshold: float = Field(default=4.0, description="Only scale images if FWHM > this threshold")


class AppConfig(BaseModel):
    """Application configuration"""

    version: str = Field(description="Application version")
    debug: bool = Field(default=False, description="Debug mode")
    logging: LoggingConfig = Field(default_factory=LoggingConfig, description="Logging configuration")
    astrometry: AstrometryConfig = Field(default_factory=AstrometryConfig, description="Astrometry configuration")
    star_catalog: StarCatalogConfig = Field(default_factory=StarCatalogConfig, description="Star catalog configuration")
    plotting: PlottingConfig = Field(default_factory=PlottingConfig, description="Plotting configuration")
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig, description="Runtime configuration options")
    detection: DetectionConfig = Field(default_factory=DetectionConfig, description="Detection configuration")
    streak: StreakDetectionConfig = Field(
        default_factory=StreakDetectionConfig,
        description="Streak detection and tracking configuration",
    )
    validation: ValidationConfig = Field(default_factory=ValidationConfig, description="Validation configuration")
    wcs_validation: WCSValidationConfig = Field(
        default_factory=WCSValidationConfig,
        description="Absolute post-refinement WCS validation configuration",
    )
    chain_gate: ChainGateConfig = Field(
        default_factory=ChainGateConfig,
        description="Frame-shift chain consistency gate configuration",
    )
    headers: HeadersConfig = Field(default_factory=HeadersConfig, description="FITS header mapping configuration")
    photometry: PhotometryConfig = Field(default_factory=PhotometryConfig, description="Photometry configuration")
    calibrations: CalibrationsConfig = Field(
        default_factory=CalibrationsConfig,
        description="Calibration frames configuration",
    )

    model_config = ConfigDict(frozen=True)


def get_config() -> AppConfig:
    """Get the global config instance.

    Returns:
        AppConfig: The global configuration instance. If not initialized,
        loads the default development configuration.
    """
    global _config_instance

    if _config_instance is None:
        raise RuntimeError("Config not initialized")

    return _config_instance


def initialize_config(config_path: Path) -> AppConfig:
    """Initialize the global config instance.

    Args:
        config_path: Path to override config YAML.

    Returns:
        AppConfig: Configuration instance
    """
    global _config_instance

    # Load base config
    logger.info(f"Loading configuration from {config_path}")
    config_data = load_yaml(config_path)

    # Create and validate config
    try:
        config = AppConfig(**config_data)
    except Exception as e:
        logger.error(f"Configuration validation failed: {e}")
        raise

    # Set the singleton instance
    _config_instance = config
    return config


def get_or_initialize_config(config_path: Path | None = None) -> AppConfig:
    """Get a loaded config, if none, load config_path or LOCAL_OVERRIDE

    Args:
        AppConfig: Configuration instance

    Returns:
        AppConfig: Configuration instance
    """
    try:
        config = get_config()
    except RuntimeError:
        if config_path:
            config = initialize_config(config_path)
        else:
            from senpai.core.constants import LOCAL_APP_CONFIG_OVERRIDE

            logger.info(f"No config intialized, using {LOCAL_APP_CONFIG_OVERRIDE}")
            config = initialize_config(LOCAL_APP_CONFIG_OVERRIDE)

    return config
