"""Cross-scale coupling between density perturbation modes."""

from __future__ import annotations

import numpy as np

from .parameters import CosmologicalParameters
from .density import DensityField


class CrossScaleCoupling:
    """Model coupling between large-scale and small-scale density modes.

    In the nonlinear regime, modes on different scales exchange power
    through gravitational mode-mode coupling.  This class implements a
    simplified two-component model:

    1. **Large-scale (two-halo) modulation**: the large-scale tidal field
       boosts or suppresses the small-scale power by a factor that depends
       on the local overdensity variance.

    2. **Squeezed-limit bispectrum coupling**: the leading-order squeezed
       bispectrum F_2 kernel (Fry & Gaztañaga 1993) encodes how a soft
       mode (k_L) modulates a hard mode pair (k_S).

    Parameters
    ----------
    params : CosmologicalParameters
    density_field : DensityField
    k_split : float
        Wavenumber (h/Mpc) separating "large" from "small" scales.
        Default 0.1 h/Mpc (≈ 60 Mpc/h).
    """

    def __init__(
        self,
        params: CosmologicalParameters,
        density_field: DensityField,
        k_split: float = 0.1,
    ) -> None:
        self.params = params
        self.density_field = density_field
        self.k_split = k_split

    # ------------------------------------------------------------------
    # F2 gravitational coupling kernel
    # ------------------------------------------------------------------

    def F2_kernel(self, k1: float, k2: float, cos_theta: float) -> float:
        """Second-order perturbation-theory kernel F_2(k1, k2, θ).

        F_2(k1, k2) = 5/7 + (k1/k2 + k2/k1) * cos_theta / 2
                      + 2/7 * cos_theta^2

        Parameters
        ----------
        k1, k2 : float  (h/Mpc)
        cos_theta : float  cosine of angle between k1 and k2.
        """
        return (
            5.0 / 7.0
            + 0.5 * (k1 / k2 + k2 / k1) * cos_theta
            + 2.0 / 7.0 * cos_theta**2
        )

    # ------------------------------------------------------------------
    # Squeezed-limit coupling: how k_L modulates P(k_S)
    # ------------------------------------------------------------------

    def squeezed_coupling(
        self, k_S: np.ndarray, k_L: float, z: float = 0.0
    ) -> np.ndarray:
        """Fractional change in P(k_S) induced by a soft mode k_L.

        In the squeezed limit (k_L ≪ k_S) the bispectrum gives:
            δP(k_S) / P(k_S) = (68/21 - d ln P_lin(k_S) / d ln k_S) * P_L(k_L)

        where the first factor comes from the tree-level squeezed bispectrum.

        Returns δP(k_S)/P(k_S) as an array aligned with k_S.
        """
        P_lin = self.density_field.linear_power(z)
        P_L = float(np.interp(k_L, self.density_field.k, P_lin))

        # local spectral index at each k_S
        ln_k = np.log(self.density_field.k)
        ln_P = np.log(np.maximum(P_lin, 1e-300))
        n_local = np.gradient(ln_P, ln_k)
        n_S = np.interp(np.log(k_S), ln_k, n_local)

        return (68.0 / 21.0 - n_S) * P_L

    # ------------------------------------------------------------------
    # Coupled power spectrum
    # ------------------------------------------------------------------

    def coupled_power(
        self,
        k_L: float,
        z: float = 0.0,
        nonlinear: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return wavenumbers and the coupling-corrected power spectrum.

        Parameters
        ----------
        k_L : float
            Representative large-scale mode (h/Mpc).
        z : float
            Redshift.
        nonlinear : bool
            If True, use the nonlinear baseline; otherwise linear.

        Returns
        -------
        k : ndarray  (h/Mpc)
        P_coupled : ndarray  ((Mpc/h)^3)
        """
        k = self.density_field.k
        if nonlinear:
            P_base = self.density_field.nonlinear_power(z)
        else:
            P_base = self.density_field.linear_power(z)

        # Only modify small-scale modes (k > k_split)
        mask_small = k > self.k_split
        delta_frac = self.squeezed_coupling(k[mask_small], k_L, z)

        P_coupled = P_base.copy()
        P_coupled[mask_small] *= 1.0 + delta_frac
        return k, P_coupled

    # ------------------------------------------------------------------
    # Mode-coupling matrix (discretised)
    # ------------------------------------------------------------------

    def mode_coupling_matrix(
        self, z: float = 0.0, n_bins: int = 20
    ) -> np.ndarray:
        """Compute a simplified n_bins × n_bins mode-coupling matrix M[i,j].

        M[i,j] represents the fractional power injected into bin i from
        bin j via gravitational coupling, estimated from the F2 kernel
        integrated over angles.

        Returns
        -------
        ndarray of shape (n_bins, n_bins)
        """
        k_bins = np.geomspace(self.density_field.k[0], self.density_field.k[-1], n_bins)
        P_lin = self.density_field.linear_power(z)
        P_interp = np.interp(k_bins, self.density_field.k, P_lin)

        # Angle-averaged F2^2
        cos_vals = np.linspace(-1.0, 1.0, 20)
        M = np.zeros((n_bins, n_bins))
        for i, ki in enumerate(k_bins):
            for j, kj in enumerate(k_bins):
                F2_sq_avg = float(
                    np.mean([self.F2_kernel(ki, kj, c) ** 2 for c in cos_vals])
                )
                M[i, j] = 2.0 * F2_sq_avg * P_interp[j] * k_bins[j] ** 3 / (2.0 * np.pi**2)
        return M
