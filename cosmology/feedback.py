"""Baryonic feedback dynamics: suppression and boost of the power spectrum."""

from __future__ import annotations

import numpy as np

from .parameters import CosmologicalParameters
from .density import DensityField


class FeedbackDynamics:
    """Model baryonic feedback effects on the matter power spectrum.

    Baryonic processes (AGN feedback, supernova-driven winds, gas cooling)
    modify the matter power spectrum relative to the dark-matter-only (DMO)
    prediction, primarily at small scales (k ≳ 0.3 h/Mpc).

    This class provides:
    * A parametric suppression/boost model based on the ``bcemu``-style
      hydro-inspired fitting function (Schneider & Teyssier 2015 / Aricò
      et al. 2021 simplified form).
    * Methods to iterate the feedback amplitude to match a target S_8.

    Parameters
    ----------
    params : CosmologicalParameters
    density_field : DensityField
    A_baryon : float
        Overall feedback amplitude.  A_baryon = 0 → no feedback (DMO).
        A_baryon ≈ 3.13 is a typical AGN-feedback value.
    eta_baryon : float
        Ejection efficiency of gas by feedback.  Controls scale of suppression.
    k_feedback : float
        Characteristic scale of feedback in h/Mpc (default 0.5).
    """

    def __init__(
        self,
        params: CosmologicalParameters,
        density_field: DensityField,
        A_baryon: float = 3.13,
        eta_baryon: float = 0.603,
        k_feedback: float = 0.5,
    ) -> None:
        self.params = params
        self.density_field = density_field
        self.A_baryon = A_baryon
        self.eta_baryon = eta_baryon
        self.k_feedback = k_feedback

    # ------------------------------------------------------------------
    # Suppression factor
    # ------------------------------------------------------------------

    def suppression_factor(self, k: np.ndarray, z: float = 0.0) -> np.ndarray:
        """Return P_hydro(k,z) / P_DMO(k,z).

        Uses the simplified Schneider-Teyssier parametric form:

            S(k) = [1 + (k/k_feedback)^2]^{-A_baryon * f_bar}

        with f_bar = Omega_b / Omega_m and an extra scale-dependent boost
        from gas cooling (inner halo).

        Returns an array of the same shape as k.
        """
        f_bar = self.params.Omega_b / self.params.Omega_m
        a = 1.0 / (1.0 + z)

        # Suppression from gas ejection
        x = (k / self.k_feedback) ** 2
        S_eject = (1.0 + x) ** (-self.A_baryon * f_bar * self.eta_baryon)

        # Boost from collapsed gas / cooling (inner halo, scales k > 3 h/Mpc)
        k_cool = 3.0
        boost_amp = 0.3 * f_bar
        S_cool = 1.0 + boost_amp * np.exp(-0.5 * ((k / k_cool) - 1.0) ** 2)

        return S_eject * S_cool

    # ------------------------------------------------------------------
    # Feedback-corrected power spectrum
    # ------------------------------------------------------------------

    def feedback_power(self, z: float = 0.0, nonlinear: bool = True) -> np.ndarray:
        """Return the feedback-corrected power spectrum at redshift z.

        Parameters
        ----------
        z : float
        nonlinear : bool
            If True (default) apply feedback on top of the nonlinear spectrum.
        """
        k = self.density_field.k
        if nonlinear:
            P_base = self.density_field.nonlinear_power(z)
        else:
            P_base = self.density_field.linear_power(z)

        S = self.suppression_factor(k, z)
        return P_base * S

    # ------------------------------------------------------------------
    # Iterate feedback amplitude to match a target sigma_8
    # ------------------------------------------------------------------

    def tune_feedback(
        self,
        target_sigma8: float,
        z: float = 0.0,
        tol: float = 1e-4,
        max_iter: int = 50,
    ) -> float:
        """Adjust ``A_baryon`` so that sigma_8 computed from the feedback
        power spectrum matches ``target_sigma8``.

        Uses a simple bisection over A_baryon in [0, 10].

        Returns
        -------
        float
            The tuned A_baryon value.
        """
        from scipy.optimize import brentq
        from .observables import Observables

        def residual(A: float) -> float:
            self.A_baryon = A
            obs = Observables(self.params, self.density_field, feedback=self)
            return obs.sigma8_feedback(z) - target_sigma8

        # Quick check: if no feedback already matches, return 0
        if abs(residual(0.0)) < tol:
            self.A_baryon = 0.0
            return 0.0

        # Bracket
        lo, hi = 0.0, 10.0
        try:
            A_opt = brentq(residual, lo, hi, xtol=tol, maxiter=max_iter)
        except ValueError:
            # If root not in bracket, pick boundary with smaller residual
            A_opt = lo if abs(residual(lo)) < abs(residual(hi)) else hi

        self.A_baryon = A_opt
        return A_opt
