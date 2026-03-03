"""Cosmological parameter container."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict


@dataclass
class CosmologicalParameters:
    """Standard flat-ΛCDM cosmological parameters.

    Attributes
    ----------
    Omega_m : float
        Total matter density parameter (dimensionless, default Planck 2018).
    Omega_b : float
        Baryon density parameter.
    Omega_L : float
        Dark-energy / cosmological-constant density parameter.
        Derived from flatness if not provided.
    h : float
        Dimensionless Hubble constant (H_0 = 100 h km/s/Mpc).
    sigma_8 : float
        RMS matter fluctuation amplitude in spheres of radius 8 Mpc/h.
    n_s : float
        Scalar spectral index.
    T_cmb : float
        CMB temperature in Kelvin.
    extras : dict
        Any additional model-specific parameters.
    """

    Omega_m: float = 0.3111
    Omega_b: float = 0.0490
    Omega_L: float = field(init=False)
    h: float = 0.6766
    sigma_8: float = 0.8102
    n_s: float = 0.9665
    T_cmb: float = 2.7255
    extras: Dict[str, float] = field(default_factory=dict)

    # Allow caller to override Omega_L explicitly via a keyword argument.
    _Omega_L_override: float = field(default=None, repr=False, compare=False)

    def __init__(
        self,
        Omega_m: float = 0.3111,
        Omega_b: float = 0.0490,
        h: float = 0.6766,
        sigma_8: float = 0.8102,
        n_s: float = 0.9665,
        T_cmb: float = 2.7255,
        Omega_L: float | None = None,
        extras: Dict[str, float] | None = None,
    ) -> None:
        self.Omega_m = Omega_m
        self.Omega_b = Omega_b
        self.h = h
        self.sigma_8 = sigma_8
        self.n_s = n_s
        self.T_cmb = T_cmb
        # Flat universe by default.
        self.Omega_L = (1.0 - Omega_m) if Omega_L is None else Omega_L
        self.extras = extras if extras is not None else {}

    # ------------------------------------------------------------------
    # Derived quantities
    # ------------------------------------------------------------------

    @property
    def Omega_cdm(self) -> float:
        """Cold dark matter density: Omega_cdm = Omega_m - Omega_b."""
        return self.Omega_m - self.Omega_b

    @property
    def H0(self) -> float:
        """Hubble constant in km/s/Mpc."""
        return 100.0 * self.h

    def copy(self, **overrides) -> "CosmologicalParameters":
        """Return a new instance with selected parameters overridden."""
        kwargs = dict(
            Omega_m=self.Omega_m,
            Omega_b=self.Omega_b,
            h=self.h,
            sigma_8=self.sigma_8,
            n_s=self.n_s,
            T_cmb=self.T_cmb,
            Omega_L=self.Omega_L,
            extras=dict(self.extras),
        )
        kwargs.update(overrides)
        return CosmologicalParameters(**kwargs)

    def __repr__(self) -> str:
        return (
            f"CosmologicalParameters("
            f"Omega_m={self.Omega_m}, Omega_b={self.Omega_b}, "
            f"Omega_L={self.Omega_L:.4f}, h={self.h}, "
            f"sigma_8={self.sigma_8}, n_s={self.n_s})"
        )
