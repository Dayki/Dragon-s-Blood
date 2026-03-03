"""Nonlinear density clustering: growth factor and power spectrum."""

from __future__ import annotations

import numpy as np
from scipy.integrate import quad, odeint

from .parameters import CosmologicalParameters


class DensityField:
    """Compute the matter power spectrum including nonlinear clustering.

    The linear power spectrum follows the BBKS transfer function
    (Bardeen et al. 1986) multiplied by a primordial power law.
    Nonlinear corrections use the simplified halofit-like mapping
    of Smith et al. (2003) / Takahashi et al. (2012) reduced to the
    key fitting parameters.

    Parameters
    ----------
    params : CosmologicalParameters
    n_k : int
        Number of logarithmically-spaced wavenumber samples.
    k_min, k_max : float
        Wavenumber range in h/Mpc.
    """

    def __init__(
        self,
        params: CosmologicalParameters,
        n_k: int = 200,
        k_min: float = 1e-4,
        k_max: float = 1e2,
    ) -> None:
        self.params = params
        self.k = np.geomspace(k_min, k_max, n_k)  # h/Mpc

    # ------------------------------------------------------------------
    # Growth factor
    # ------------------------------------------------------------------

    def growth_factor(self, z: float = 0.0) -> float:
        """Linear growth factor D(z) normalised to 1 at z=0.

        Uses the Carroll, Press & Turner (1992) fitting formula for a
        flat ΛCDM universe, which is accurate to ~1%.
        """
        Om = self.params.Omega_m
        OL = self.params.Omega_L

        def _D_unnorm(z_eval: float) -> float:
            a = 1.0 / (1.0 + z_eval)
            Om_a = Om / (Om + OL * a**3)
            OL_a = OL * a**3 / (Om + OL * a**3)
            g_a = (
                2.5
                * Om_a
                / (
                    Om_a ** (4.0 / 7.0)
                    - OL_a
                    + (1.0 + Om_a / 2.0) * (1.0 + OL_a / 70.0)
                )
            )
            # D(a) = a * g(a)  (Carroll, Press & Turner 1992)
            return a * g_a

        D0 = _D_unnorm(0.0)
        return _D_unnorm(z) / D0

    # ------------------------------------------------------------------
    # Transfer function
    # ------------------------------------------------------------------

    def _transfer_function(self, k: np.ndarray) -> np.ndarray:
        """BBKS transfer function (Bardeen et al. 1986)."""
        Om = self.params.Omega_m
        Ob = self.params.Omega_b
        h = self.params.h

        # Effective shape parameter including baryon correction (Sugiyama 1995)
        Gamma = Om * h * np.exp(-Ob - np.sqrt(2.0 * h) * Ob / Om)
        q = k / Gamma  # dimensionless wavenumber

        T = (
            np.log(1.0 + 2.34 * q)
            / (2.34 * q)
            * (
                1.0
                + 3.89 * q
                + (16.1 * q) ** 2
                + (5.46 * q) ** 3
                + (6.71 * q) ** 4
            )
            ** (-0.25)
        )
        return T

    # ------------------------------------------------------------------
    # Linear power spectrum
    # ------------------------------------------------------------------

    def _sigma8_normalisation(self) -> float:
        """Compute the normalisation constant A such that sigma_8 matches
        the target value in ``params.sigma_8``."""
        ns = self.params.n_s

        def integrand(lnk: float) -> float:
            k = np.exp(lnk)
            T = float(self._transfer_function(np.array([k]))[0])
            W = self._window_tophat(k, 8.0)
            return k**3 * (k**ns * T**2) * W**2 / (2.0 * np.pi**2)

        integral, _ = quad(integrand, np.log(1e-4), np.log(1e3))
        return self.params.sigma_8**2 / integral

    def linear_power(self, z: float = 0.0) -> np.ndarray:
        """Linear matter power spectrum P_lin(k, z) in (Mpc/h)^3."""
        ns = self.params.n_s
        T = self._transfer_function(self.k)
        A = self._sigma8_normalisation()
        D = self.growth_factor(z)
        return A * self.k**ns * T**2 * D**2

    # ------------------------------------------------------------------
    # Nonlinear power spectrum (simplified halofit)
    # ------------------------------------------------------------------

    def nonlinear_power(self, z: float = 0.0) -> np.ndarray:
        """Nonlinear matter power spectrum P_nl(k, z) in (Mpc/h)^3.

        Applies the Takahashi et al. (2012) halofit fitting functions
        simplified to two-halo + one-halo contributions.
        """
        P_lin = self.linear_power(z)
        k = self.k

        # Non-linear scale k_sigma: where sigma^2(1/k) = 1
        k_sigma = self._nonlinear_scale(z)

        # Spectral index at k_sigma
        n_eff = self._effective_spectral_index(k_sigma, z)
        C_curv = self._spectral_curvature(k_sigma, z)

        # Takahashi et al. (2012) fitting parameters
        an = 10 ** (1.5222 + 2.8553 * n_eff + 2.3706 * n_eff**2
                     + 0.9903 * n_eff**3 + 0.2250 * n_eff**4
                     - 0.6038 * C_curv)
        bn = 10 ** (-0.5642 + 0.5864 * n_eff + 0.5716 * n_eff**2
                     - 1.5474 * C_curv)
        cn = 10 ** (0.3698 + 2.0404 * n_eff + 0.8161 * n_eff**2
                     + 0.5869 * C_curv)
        gamma_n = 0.1971 - 0.0843 * n_eff + 0.8460 * C_curv
        alpha_n = np.abs(6.0835 + 1.3373 * n_eff - 6.1749 * n_eff**2
                          - 5.5274 * C_curv)
        beta_n = 2.0379 - 0.7354 * n_eff + 0.3157 * n_eff**2 + \
                  1.2490 * n_eff**3 + 0.3980 * n_eff**4 - 0.1682 * C_curv
        mu_n = 0.0
        nu_n = 10 ** (5.2105 + 3.6902 * n_eff)

        Om_z = self._Omega_m_z(z)

        f1 = Om_z ** (-0.0307)
        f2 = Om_z ** (-0.0585)
        f3 = Om_z ** 0.0743

        # Dimensionless power spectra
        Delta2_lin = k**3 * P_lin / (2.0 * np.pi**2)
        y = k / k_sigma

        # Two-halo (quasi-linear) term
        Delta2_Q = Delta2_lin * (
            (1.0 + Delta2_lin) ** beta_n / (1.0 + alpha_n * Delta2_lin)
        ) * np.exp(-y / 4.0 - y**2 / 8.0)

        # One-halo term
        Delta2_H = (
            an * y ** (3.0 * f1)
            / (1.0 + bn * y**f2 + (cn * f3 * y) ** (3.0 - gamma_n))
        ) / (1.0 + mu_n / y + nu_n / y**2)

        Delta2_nl = Delta2_Q + Delta2_H
        return 2.0 * np.pi**2 * Delta2_nl / k**3

    # ------------------------------------------------------------------
    # Helper methods
    # ------------------------------------------------------------------

    def _window_tophat(self, k: float | np.ndarray, R: float) -> np.ndarray:
        """Fourier-space top-hat window function."""
        x = k * R
        return 3.0 * (np.sin(x) - x * np.cos(x)) / x**3

    def _sigma_R(self, R: float, z: float = 0.0) -> float:
        """RMS density fluctuation in a top-hat sphere of radius R (Mpc/h)."""
        def integrand(lnk: float) -> float:
            k = np.exp(lnk)
            Plin = float(np.interp(k, self.k, self.linear_power(z)))
            W = self._window_tophat(k, R)
            return k**3 * Plin * W**2 / (2.0 * np.pi**2)

        result, _ = quad(integrand, np.log(self.k[0]), np.log(self.k[-1]), limit=100)
        return np.sqrt(result)

    def _nonlinear_scale(self, z: float = 0.0) -> float:
        """Return k_sigma where sigma(1/k_sigma) = 1 (h/Mpc)."""
        from scipy.optimize import brentq

        def f(lnk: float) -> float:
            k = np.exp(lnk)
            return self._sigma_R(1.0 / k, z) - 1.0

        # Bracket search – sigma grows with k so find crossing
        try:
            lnk_nl = brentq(f, np.log(1e-2), np.log(1e2), xtol=1e-4)
        except ValueError:
            # Fallback: return the k where sigma is closest to 1
            ks = np.geomspace(1e-2, 1e2, 50)
            sigs = np.array([self._sigma_R(1.0 / k, z) for k in ks])
            lnk_nl = np.log(ks[np.argmin(np.abs(sigs - 1.0))])
        return np.exp(lnk_nl)

    def _effective_spectral_index(self, k_sigma: float, z: float = 0.0) -> float:
        """Effective spectral index n_eff = d ln P_lin / d ln k at k_sigma."""
        dk = 0.01 * k_sigma
        k1 = max(k_sigma - dk, self.k[0])
        k2 = k_sigma + dk
        P1 = float(np.interp(k1, self.k, self.linear_power(z)))
        P2 = float(np.interp(k2, self.k, self.linear_power(z)))
        return (np.log(P2) - np.log(P1)) / (np.log(k2) - np.log(k1)) - 3.0

    def _spectral_curvature(self, k_sigma: float, z: float = 0.0) -> float:
        """Spectral curvature C = d^2 ln P_lin / (d ln k)^2 at k_sigma."""
        dk = 0.05 * k_sigma
        k0 = k_sigma
        k1 = max(k0 - dk, self.k[0])
        k2 = k0 + dk
        P0 = float(np.interp(k0, self.k, self.linear_power(z)))
        P1 = float(np.interp(k1, self.k, self.linear_power(z)))
        P2 = float(np.interp(k2, self.k, self.linear_power(z)))
        dlnk = np.log(k2) - np.log(k1)
        return (np.log(P2) - 2.0 * np.log(P0) + np.log(P1)) / (dlnk / 2.0) ** 2

    def _Omega_m_z(self, z: float) -> float:
        """Matter density parameter at redshift z for flat ΛCDM."""
        a = 1.0 / (1.0 + z)
        Om = self.params.Omega_m
        OL = self.params.Omega_L
        E2 = Om / a**3 + OL
        return Om / (a**3 * E2)
