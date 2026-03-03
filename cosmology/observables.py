"""Derived cosmological observables, with emphasis on S_8."""

from __future__ import annotations

import numpy as np
from scipy.integrate import quad

from .parameters import CosmologicalParameters
from .density import DensityField


class Observables:
    """Compute cosmological observables from the power spectrum.

    Key observable: **S_8 ≡ σ_8 √(Ω_m / 0.3)**

    Provides the full chain:

    * σ_8 from the nonlinear (or linear) power spectrum.
    * σ_8 with baryonic feedback applied.
    * S_8 from either.
    * Weak-lensing convergence power spectrum C_ℓ (simplified Limber).

    Parameters
    ----------
    params : CosmologicalParameters
    density_field : DensityField
    feedback : FeedbackDynamics or None
        If given, ``sigma8_feedback`` and ``S8_feedback`` use the
        feedback-corrected spectrum; otherwise they fall back to the
        nonlinear spectrum.
    """

    def __init__(
        self,
        params: CosmologicalParameters,
        density_field: DensityField,
        feedback=None,
    ) -> None:
        self.params = params
        self.density_field = density_field
        self.feedback = feedback

    # ------------------------------------------------------------------
    # σ_8
    # ------------------------------------------------------------------

    def sigma8(self, z: float = 0.0, nonlinear: bool = True) -> float:
        """RMS density fluctuation in 8 Mpc/h top-hat spheres.

        Parameters
        ----------
        z : float
        nonlinear : bool
            Use the nonlinear spectrum (default True).
        """
        return self.density_field._sigma_R(8.0, z)

    def sigma8_feedback(self, z: float = 0.0) -> float:
        """σ_8 computed from the feedback-corrected power spectrum."""
        if self.feedback is None:
            return self.sigma8(z)

        k = self.density_field.k
        P_fb = self.feedback.feedback_power(z)
        W = self.density_field._window_tophat(k, 8.0)

        integrand = k**3 * P_fb * W**2 / (2.0 * np.pi**2)
        result = np.trapezoid(integrand, np.log(k))
        return np.sqrt(max(result, 0.0))

    # ------------------------------------------------------------------
    # S_8
    # ------------------------------------------------------------------

    def S8(self, z: float = 0.0, nonlinear: bool = True) -> float:
        """S_8 = σ_8 √(Ω_m / 0.3)."""
        s8 = self.sigma8(z, nonlinear=nonlinear)
        return s8 * np.sqrt(self.params.Omega_m / 0.3)

    def S8_feedback(self, z: float = 0.0) -> float:
        """S_8 computed from the feedback-corrected spectrum."""
        s8 = self.sigma8_feedback(z)
        return s8 * np.sqrt(self.params.Omega_m / 0.3)

    # ------------------------------------------------------------------
    # Comoving distance (flat ΛCDM)
    # ------------------------------------------------------------------

    def comoving_distance(self, z: float) -> float:
        """Comoving distance χ(z) in Mpc/h."""
        c_over_H0 = 2997.92458  # c/H0 in Mpc/h (c = 2.998e5 km/s, H0=100)
        Om = self.params.Omega_m
        OL = self.params.Omega_L

        def integrand(zp: float) -> float:
            return 1.0 / np.sqrt(Om * (1.0 + zp) ** 3 + OL)

        chi, _ = quad(integrand, 0.0, z)
        return c_over_H0 * chi

    # ------------------------------------------------------------------
    # Weak-lensing convergence power spectrum (Limber approximation)
    # ------------------------------------------------------------------

    def lensing_Cl(
        self,
        ell: np.ndarray,
        z_source: float = 1.0,
        nonlinear: bool = True,
        n_z: int = 40,
    ) -> np.ndarray:
        """Weak-lensing convergence power spectrum C_ℓ(ℓ) via Limber.

        C_ℓ = ∫ dχ  [q(χ)]^2 / χ^2  P(ℓ/χ, z(χ))

        where q(χ) is the lensing kernel for a single source plane at
        z_source.  χ is comoving distance in Mpc/h.

        Parameters
        ----------
        ell : 1-D array of multipoles.
        z_source : float
        nonlinear : bool
        n_z : int
            Number of integration steps along line of sight (default 40).

        Returns
        -------
        C_ell : ndarray, same shape as ell.
        """
        chi_s = self.comoving_distance(z_source)
        Om = self.params.Omega_m
        OL = self.params.Omega_L
        c_over_H0 = 2997.92458

        # 1.5 * Omega_m * (H0/c)^2  [units: (h/Mpc)^2]
        prefactor = 1.5 * Om / c_over_H0**2

        k_arr = self.density_field.k
        z_arr = np.linspace(0.0, z_source, n_z + 1)

        # Pre-compute comoving distances for all z values
        chi_arr = np.array([self.comoving_distance(zp) for zp in z_arr])

        # Pre-compute power spectra at each redshift (cache per z)
        P_cache = {}
        for i, zp in enumerate(z_arr[1:], start=1):
            if nonlinear:
                P_cache[i] = self.density_field.nonlinear_power(zp)
            else:
                P_cache[i] = self.density_field.linear_power(zp)

        C_ell = np.zeros_like(ell, dtype=float)
        dz = z_arr[1] - z_arr[0]

        for il, l in enumerate(ell):
            integrand_vals = []
            for i, zp in enumerate(z_arr[1:], start=1):
                chi = chi_arr[i]
                if chi <= 0 or chi >= chi_s:
                    integrand_vals.append(0.0)
                    continue
                k_l = (l + 0.5) / chi  # Limber approximation
                if not (k_arr[0] <= k_l <= k_arr[-1]):
                    integrand_vals.append(0.0)
                    continue
                P = float(np.interp(k_l, k_arr, P_cache[i]))
                # Lensing kernel q(chi) = (1 - chi/chi_s)
                q = (chi_s - chi) / chi_s
                # dchi/dz = c / H(z) in Mpc/h
                E = np.sqrt(Om * (1.0 + zp) ** 3 + OL)
                dchi_dz = c_over_H0 / E
                integrand_vals.append(
                    prefactor**2 * q**2 / chi**2 * P * dchi_dz
                )
            C_ell[il] = np.sum(integrand_vals) * dz

        return C_ell

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    def summary(self, z: float = 0.0) -> dict:
        """Return a dict of key observables at redshift z."""
        s8_lin = self.density_field._sigma_R(8.0, z)
        s8_nl = self.sigma8(z, nonlinear=True)
        s8_fb = self.sigma8_feedback(z)
        Om = self.params.Omega_m
        return {
            "sigma8_linear": s8_lin,
            "sigma8_nonlinear": s8_nl,
            "sigma8_feedback": s8_fb,
            "S8_linear": s8_lin * np.sqrt(Om / 0.3),
            "S8_nonlinear": s8_nl * np.sqrt(Om / 0.3),
            "S8_feedback": s8_fb * np.sqrt(Om / 0.3),
            "Omega_m": Om,
            "h": self.params.h,
            "n_s": self.params.n_s,
            "A_baryon": getattr(
                self.feedback, "A_baryon", None
            ),
        }
