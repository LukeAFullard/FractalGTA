"""High-level production scaling workflow pairing REML-Bochner GP with Regularized SF."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np

from .beta_inference import BetaEstimate, estimate_beta
from .psd_models import DEFAULT_CONVEX_KAPPA
from .regularized_sf import estimate_regularized_sf
from .reml_bochner_gp import DEFAULT_MIN_JUMP, estimate_reml_bochner_gp
from .types import DAYS_PER_YEAR, BilinearScalingResult, prepare_series


@dataclass(frozen=True)
class ScalingAssessment:
    """Combined primary (REML-Bochner GP) and cross-check (Regularized SF) scaling assessment.

    Attributes
    ----------
    primary : BilinearScalingResult
        Result from ``estimate_reml_bochner_gp`` (Gaussian or Student-t IRLS).
    cross_check : BilinearScalingResult or None
        Optional result from ``estimate_regularized_sf``, or ``None`` if disabled
        or skipped due to insufficient empirical lag pairs.
    selected_model : str
        Topology chosen by ``primary`` (``"single"``, ``"convex"``, or ``"concave"``).
    beta_single : float
        Single-power-law spectral slope from ``primary``.
    beta_low : float
        Low-frequency scaling exponent from ``primary``.
    beta_high : float
        High-frequency scaling exponent from ``primary``.
    f_break_yr : float or None
        Break frequency in ``yr^-1`` (``1 / period`` units) when bilinear, else ``None``.
    period_break_yr : float or None
        Break period in years (``period`` units) when bilinear, else ``None``.
    kozlowski_ratio : float or None
        Baseline-to-break ratio ``T / P_b`` when bilinear, else ``None``.
    break_resolvable : bool
        Whether ``T / P_b >= 5.0`` and ``f_b <= 0.4 * f_nyq``.
    nugget_fraction : float or None
        Estimated high-frequency / measurement nugget variance share from ``primary``.
    delta_evidence : float
        Laplace log Bayes factor favoring bilinear over single ``1/f^beta`` from ``primary``.
    topology_agreement : bool or None
        ``True`` if ``primary.selected_model == cross_check.selected_model``, else ``False``,
        or ``None`` if ``cross_check is None``.
    beta_single_diff : float or None
        Single-slope difference ``primary.beta_single - cross_check.beta_single``,
        or ``None`` if ``cross_check is None``.
    confidence : str
        Automated triage tier: ``"high"``, ``"moderate"``, or ``"low"``.
    notes : tuple of str
        Diagnostic notes explaining short-span limits, break resolvability, outlier
        weights, or cross-estimator disagreements.
    beta : BetaEstimate or None
        Single-slope beta from ``estimate_beta``: profile MLE, 95% likelihood-ratio interval,
        posterior and ``status``. When present, ``beta_single`` (and ``beta_low`` /
        ``beta_high`` if no break is selected) is its MLE, and ``confidence`` is capped by
        ``beta.status``.
    """

    primary: BilinearScalingResult
    cross_check: BilinearScalingResult | None
    selected_model: str
    beta_single: float
    beta_low: float
    beta_high: float
    f_break_yr: float | None
    period_break_yr: float | None
    kozlowski_ratio: float | None
    break_resolvable: bool
    nugget_fraction: float | None
    delta_evidence: float
    topology_agreement: bool | None
    beta_single_diff: float | None
    confidence: str
    notes: tuple[str, ...]
    beta: BetaEstimate | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary of the primary, cross-check, and triage fields."""
        return {
            "primary": self.primary.to_dict(),
            "cross_check": None if self.cross_check is None else self.cross_check.to_dict(),
            "selected_model": self.selected_model,
            "beta_single": float(self.beta_single),
            "beta_low": float(self.beta_low),
            "beta_high": float(self.beta_high),
            "f_break_yr": None if self.f_break_yr is None else float(self.f_break_yr),
            "period_break_yr": None if self.period_break_yr is None else float(self.period_break_yr),
            "kozlowski_ratio": None if self.kozlowski_ratio is None else float(self.kozlowski_ratio),
            "break_resolvable": bool(self.break_resolvable),
            "nugget_fraction": None if self.nugget_fraction is None else float(self.nugget_fraction),
            "delta_evidence": float(self.delta_evidence),
            "topology_agreement": self.topology_agreement,
            "beta_single_diff": None if self.beta_single_diff is None else float(self.beta_single_diff),
            "confidence": self.confidence,
            "notes": list(self.notes),
            "beta": None if self.beta is None else self.beta.to_dict(),
        }

    def summary(self) -> str:
        """Return a concise multi-line report of the primary estimate, cross-check, and triage."""
        lines = []
        if self.beta is not None:
            lines.append(f"Beta        : {self.beta.summary()}")
        lines += [
            f"Primary     : {self.primary.summary()}",
            (
                "Cross-check : disabled/unavailable"
                if self.cross_check is None
                else f"Cross-check : {self.cross_check.summary()}"
            ),
            (
                f"Confidence  : {self.confidence} "
                f"(agreement={self.topology_agreement}, beta_single_diff="
                f"{'n/a' if self.beta_single_diff is None else f'{self.beta_single_diff:+.2f}'})"
            ),
        ]
        if self.notes:
            lines.append("Notes       : " + " | ".join(self.notes))
        return "\n".join(lines)


def _build_triage(
    primary: BilinearScalingResult,
    cross_check: BilinearScalingResult | None,
    span_yr: float,
) -> tuple[bool | None, float | None, str, tuple[str, ...]]:
    """Compute cross-estimator agreement, confidence tier, and diagnostic triage notes."""
    topology_agreement = None if cross_check is None else (primary.selected_model == cross_check.selected_model)
    beta_single_diff = (
        None if cross_check is None else float(primary.beta_single - cross_check.beta_single)
    )

    notes_list: list[str] = []
    if span_yr < 10.0:
        notes_list.append(
            f"Short record span ({span_yr:.1f} yr < 10 yr) limits bilinear break power and widens slope uncertainty."
        )
    if primary.selected_model != "single" and not primary.break_resolvable:
        notes_list.append(
            "Detected break does not satisfy Kozlowski/Nyquist resolvability (T / P_b >= 5 and f_b <= 0.4 * f_nyq)."
        )

    obs_w_min = primary.diagnostics.get("obs_weights_min")
    if obs_w_min is not None and float(obs_w_min) < 0.8:
        notes_list.append(
            f"Student-t IRLS down-weighted extreme residuals (min observation weight = {float(obs_w_min):.3f})."
        )

    if cross_check is not None:
        assert beta_single_diff is not None
        if topology_agreement:
            if abs(beta_single_diff) > 0.35:
                notes_list.append(
                    f"Single-slope offset (GP - SF = {beta_single_diff:+.2f}) likely reflects explicit nugget "
                    "separation in REML-Bochner GP vs. empirical lag floor in Regularized SF."
                )
            if (
                primary.selected_model != "single"
                and primary.f_break_yr is not None
                and cross_check.f_break_yr is not None
                and primary.f_break_yr > 0.0
                and cross_check.f_break_yr > 0.0
            ):
                dec_diff = float(abs(np.log10(primary.f_break_yr / cross_check.f_break_yr)))
                if dec_diff > 0.35:
                    notes_list.append(
                        f"Break-frequency spread across estimators is {dec_diff:.2f} decades "
                        f"(GP f_b={primary.f_break_yr:.2f}/yr vs. SF f_b={cross_check.f_break_yr:.2f}/yr)."
                    )
        else:
            if (
                primary.selected_model == "single"
                and cross_check.selected_model != "single"
                and primary.beta_single >= 1.45
            ):
                notes_list.append(
                    "Regularized SF has elevated false-break rates on steep unbroken spectra (beta >= 1.5) "
                    "due to finite-span lag rollover; prefer REML-Bochner GP."
                )
            else:
                notes_list.append(
                    f"Topology disagreement: GP={primary.selected_model} (logBF={primary.delta_evidence:.2f}) "
                    f"vs. SF={cross_check.selected_model} (deltaBIC={cross_check.delta_evidence:.2f}); "
                    "inspect outliers (robust=True) and empirical PSD."
                )

    confidence = "high"
    if (
        cross_check is None
        or span_yr < 10.0
        or topology_agreement is False
        or (beta_single_diff is not None and abs(beta_single_diff) > 0.40)
        or (primary.selected_model != "single" and not primary.break_resolvable)
    ):
        confidence = "moderate"

    if (
        (span_yr < 5.0 and primary.selected_model != "single")
        or (topology_agreement is False and beta_single_diff is not None and abs(beta_single_diff) > 0.60)
        or (primary.selected_model != "single" and not primary.break_resolvable and topology_agreement is False)
    ):
        confidence = "low"

    return topology_agreement, beta_single_diff, confidence, tuple(notes_list)


def estimate_scaling(
    times: np.ndarray,
    y: np.ndarray,
    *,
    harmonics: int = 2,
    period: float = DAYS_PER_YEAR,
    include_trend: bool = True,
    covariates: np.ndarray | None = None,
    robust: bool = False,
    robust_t_df: float | None = None,
    cross_check: bool = True,
    f_cut_day: float = 0.5,
    max_resolved_modes: int = 520,
    n_fb_grid: int = 7,
    min_jump: float = DEFAULT_MIN_JUMP,
    kappa: float = DEFAULT_CONVEX_KAPPA,
    log_bf_threshold: float = 2.0,
    delta_bic_threshold: float = 4.0,
    irls_iters: int = 2,
    nugget_sd: float | None = None,
    beta_interval: bool = True,
) -> ScalingAssessment:
    """Run REML-Bochner GP paired with an optional Regularized SF cross-check and triage.

    This is the recommended high-level entry point in ``fgta_scaling``. It fits
    continuous-time single and bilinear PSD models directly at irregular observation
    times via ``estimate_reml_bochner_gp`` (optionally enabling tail-thresholded
    Student-t IRLS when ``robust=True`` or ``robust_t_df`` is set), runs
    ``estimate_regularized_sf`` as a fast structural cross-check, and synthesizes
    cross-estimator agreement, confidence tier, and domain warnings.

    Parameters
    ----------
    times : array_like of float, shape (N,)
        Observation timestamps in **days** (need not be sorted; same-day replicates allowed).
    y : array_like of float, shape (N,)
        Observed response series (typically log-transformed concentrations or flows).
    harmonics : int, default=2
        Number of cosine/sine seasonal Fourier harmonics projected out analytically.
    period : float, default=365.25
        Fundamental seasonal period in the same units as ``times`` (days).
    include_trend : bool, default=True
        If ``True``, include a centered linear time trend in the nuisance design.
    covariates : array_like of float, shape (N,) or (N, q), optional
        External nuisance regressors (e.g., ``fgta_stage1.flow_covariates`` output)
        projected out before spectral estimation.
    robust : bool, default=False
        If ``True`` (and ``robust_t_df is None``), uses tail-thresholded Student-t IRLS
        with ``df=4.0`` to protect against storm spikes or impulsive outliers.
    robust_t_df : float or None, default=None
        Explicit positive Student-t degrees of freedom overriding ``robust``.
    cross_check : bool, default=True
        If ``True``, runs ``estimate_regularized_sf`` alongside REML-Bochner GP for
        topology cross-checking (skips gracefully if empirical lag pairs are sparse).
    f_cut_day : float, default=0.5
        Upper frequency cutoff in ``day^-1`` for continuous Bochner integration.
    max_resolved_modes : int, default=520
        Maximum resolved quadrature modes before folding remaining high-frequency
        power into the scalar aliasing tail.
    n_fb_grid : int, default=7
        Number of log-spaced candidate break-frequency nodes swept in REML-GP.
    min_jump : float, default=0.30
        Minimum slope jump ``|beta_high - beta_low|`` enforced in bilinear fits.
    kappa : float, default=4.0
        Smoothness parameter controlling convex softplus bend sharpness.
    log_bf_threshold : float, default=2.0
        Laplace log Bayes factor threshold (``ln B_10``) for GP bilinear selection.
    delta_bic_threshold : float, default=4.0
        Minimum ``BIC_single - BIC_bilinear`` threshold for ``Regularized SF``.
    irls_iters : int, default=2
        Maximum IRLS iterations when Student-t weighting is enabled.
    nugget_sd : float, optional
        Known measurement-error SD of ``y`` passed to ``estimate_beta``.
    beta_interval : bool, default=True
        Run ``estimate_beta`` (recommended). Its MLE replaces the REML-Bochner GP posterior
        mode as ``beta_single``, and its ``status`` caps ``confidence`` ("weak" -> at most
        "moderate", "unresolved" -> "low"). Set False only to reproduce the original output.

    Returns
    -------
    ScalingAssessment
        Frozen dataclass exposing primary GP estimates, optional SF cross-check,
        agreement metrics, ``confidence`` (``"high"``, ``"moderate"``, or ``"low"``),
        diagnostic ``notes``, ``.to_dict()``, and ``.summary()``.

    Raises
    ------
    ValueError
        If ``period <= 0``, ``robust_t_df <= 0``, non-finite inputs exist, or fewer
        than 12 observations / zero time span are supplied.

    Notes
    -----
    When monthly records span ``< 10 yr``, ``beta_single`` remains accurate while
    bilinear detection power is limited. Under monthly cadence, concave breaks
    (``beta_low > beta_high``) also alias strongly above Nyquist (``6 yr^-1``) and
    require sub-monthly sampling to isolate reliably.
    """
    if period <= 0.0 or not np.isfinite(period):
        raise ValueError(f"period must be positive and finite; got {period}")

    if robust_t_df is not None:
        if not np.isfinite(robust_t_df) or float(robust_t_df) <= 0.0:
            raise ValueError(f"robust_t_df must be positive and finite; got {robust_t_df}")
        eff_df: float | None = float(robust_t_df)
    elif robust:
        eff_df = 4.0
    else:
        eff_df = None

    t, vals, cov = prepare_series(times, y, covariates)
    span_yr = float(t[-1] - t[0]) / float(period)

    primary = estimate_reml_bochner_gp(
        t,
        vals,
        harmonics=harmonics,
        period=period,
        include_trend=include_trend,
        covariates=cov,
        f_cut_day=f_cut_day,
        max_resolved_modes=max_resolved_modes,
        n_fb_grid=n_fb_grid,
        min_jump=min_jump,
        kappa=kappa,
        log_bf_threshold=log_bf_threshold,
        robust_t_df=eff_df,
        irls_iters=irls_iters,
    )

    sf_res: BilinearScalingResult | None = None
    extra_notes: list[str] = []
    if cross_check:
        try:
            sf_res = estimate_regularized_sf(
                t,
                vals,
                harmonics=harmonics,
                period=period,
                include_trend=include_trend,
                covariates=cov,
                f_cut_day=f_cut_day,
                delta_bic_threshold=delta_bic_threshold,
                min_slope_jump=min_jump,
                kappa=kappa,
            )
        except ValueError as exc:
            sf_res = None
            extra_notes.append(f"Regularized SF cross-check skipped: {exc}")

    topology_agreement, beta_single_diff, confidence, notes = _build_triage(
        primary, sf_res, span_yr=span_yr
    )
    if extra_notes:
        notes = tuple([*notes, *extra_notes])

    beta_est: BetaEstimate | None = None
    beta_single = primary.beta_single
    beta_low, beta_high = primary.beta_low, primary.beta_high
    if beta_interval:
        beta_est = estimate_beta(t, vals, harmonics=harmonics, period=period, include_trend=include_trend,
                                 covariates=cov, nugget_sd=nugget_sd, robust=eff_df is not None,
                                 f_cut_day=f_cut_day)
        beta_single = beta_est.beta_mle
        if primary.selected_model == "single":
            beta_low = beta_high = beta_single
        lo, hi = beta_est.beta_ci95
        extra = [f"beta 95% likelihood-ratio interval [{lo:.2f}, {hi:.2f}] (status: {beta_est.status}); "
                 f"{beta_est.bounds_statement()}."]
        if beta_est.status == "unresolved":
            extra.append("The record does not determine beta: report the interval, not a point value "
                         "(only a known nugget_sd or a longer / denser record can narrow it).")
            confidence = "low"
        elif beta_est.status == "weak" and confidence == "high":
            confidence = "moderate"
        notes = tuple([*notes, *extra])

    return ScalingAssessment(
        primary=primary,
        cross_check=sf_res,
        selected_model=primary.selected_model,
        beta_single=beta_single,
        beta_low=beta_low,
        beta_high=beta_high,
        f_break_yr=primary.f_break_yr,
        period_break_yr=primary.period_break_yr,
        kozlowski_ratio=primary.kozlowski_ratio,
        break_resolvable=primary.break_resolvable,
        nugget_fraction=primary.nugget_fraction,
        delta_evidence=primary.delta_evidence,
        topology_agreement=topology_agreement,
        beta_single_diff=beta_single_diff,
        confidence=confidence,
        notes=notes,
        beta=beta_est,
    )
