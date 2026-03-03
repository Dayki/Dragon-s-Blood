"""Autonomous parameter iteration and refinement agent for S_8 targeting."""

from __future__ import annotations

import copy
import numpy as np
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from .parameters import CosmologicalParameters
from .density import DensityField
from .feedback import FeedbackDynamics
from .observables import Observables


@dataclass
class AgentState:
    """Snapshot of agent state at one iteration."""

    iteration: int
    params: CosmologicalParameters
    S8: float
    S8_feedback: float
    residual: float
    A_baryon: float


class ParameterAgent:
    """Autonomous agent that iterates cosmological parameters to match targets.

    The agent minimises a scalar loss:

        L = Σ_i w_i * (obs_i(θ) - target_i)^2

    over a chosen subset of cosmological and feedback parameters, using a
    simple gradient-free optimiser (Nelder-Mead via scipy, with a robust
    finite-difference fallback).

    Supported target observables
    ----------------------------
    * ``S8``     : S_8 at z=0 from the nonlinear spectrum.
    * ``S8_fb``  : S_8 at z=0 from the feedback-corrected spectrum.
    * ``sigma8`` : σ_8 at z=0 from the nonlinear spectrum.

    Parameters
    ----------
    params : CosmologicalParameters
        Starting cosmological parameters.
    targets : dict
        Mapping of observable name → target value.
        Example: ``{"S8": 0.76, "S8_fb": 0.74}``.
    free_params : list of str
        Names of parameters to optimise.  May include cosmological
        parameters (``"Omega_m"``, ``"sigma_8"``, ``"h"``, ``"n_s"``)
        and feedback parameters (``"A_baryon"``, ``"eta_baryon"``).
    weights : dict or None
        Per-observable weights (default 1 for all).
    feedback_kwargs : dict
        Keyword arguments forwarded to :class:`FeedbackDynamics`.
    n_k : int
        Number of wavenumber samples for :class:`DensityField`.
    verbose : bool
        Print progress at each iteration.
    """

    _COSMO_PARAMS = {"Omega_m", "Omega_b", "h", "sigma_8", "n_s"}
    _FEEDBACK_PARAMS = {"A_baryon", "eta_baryon", "k_feedback"}

    def __init__(
        self,
        params: CosmologicalParameters,
        targets: Dict[str, float],
        free_params: Optional[List[str]] = None,
        weights: Optional[Dict[str, float]] = None,
        feedback_kwargs: Optional[Dict] = None,
        n_k: int = 200,
        verbose: bool = True,
    ) -> None:
        self.params = params.copy()
        self.targets = targets
        self.free_params = free_params or ["sigma_8", "A_baryon"]
        self.weights = weights or {k: 1.0 for k in targets}
        self.feedback_kwargs = feedback_kwargs or {}
        self.n_k = n_k
        self.verbose = verbose

        self.history: List[AgentState] = []
        self._iteration = 0

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_observables(
        self, theta: np.ndarray
    ) -> Tuple[Observables, FeedbackDynamics]:
        """Reconstruct the full model from a parameter vector ``theta``."""
        p = self.params.copy()
        fb_kw = dict(self.feedback_kwargs)

        for name, val in zip(self.free_params, theta):
            if name in self._COSMO_PARAMS:
                setattr(p, name, val)
            else:
                fb_kw[name] = val

        df = DensityField(p, n_k=self.n_k)
        fb = FeedbackDynamics(p, df, **fb_kw)
        obs = Observables(p, df, feedback=fb)
        return obs, fb

    def _loss(self, theta: np.ndarray) -> float:
        """Compute the weighted squared residual loss."""
        obs, _ = self._build_observables(theta)
        loss = 0.0
        obs_map = {
            "S8": lambda: obs.S8(),
            "S8_fb": lambda: obs.S8_feedback(),
            "sigma8": lambda: obs.sigma8(),
        }
        for name, target in self.targets.items():
            if name not in obs_map:
                raise ValueError(f"Unknown target observable: {name!r}")
            val = obs_map[name]()
            w = self.weights.get(name, 1.0)
            loss += w * (val - target) ** 2
        return loss

    def _initial_theta(self) -> np.ndarray:
        """Extract current values for free parameters."""
        theta = []
        fb_kw = dict(self.feedback_kwargs)
        for name in self.free_params:
            if name in self._COSMO_PARAMS:
                theta.append(getattr(self.params, name))
            else:
                theta.append(fb_kw.get(name, 1.0))
        return np.array(theta, dtype=float)

    def _apply_theta(self, theta: np.ndarray) -> None:
        """Write optimised values back to ``self.params`` / ``self.feedback_kwargs``."""
        for name, val in zip(self.free_params, theta):
            if name in self._COSMO_PARAMS:
                setattr(self.params, name, float(val))
            else:
                self.feedback_kwargs[name] = float(val)

    # ------------------------------------------------------------------
    # Optimisation
    # ------------------------------------------------------------------

    def run(
        self,
        max_iter: int = 100,
        tol: float = 1e-6,
        method: str = "Nelder-Mead",
    ) -> "ParameterAgent":
        """Run the optimisation loop.

        Parameters
        ----------
        max_iter : int
            Maximum number of optimiser iterations.
        tol : float
            Convergence tolerance on the loss value.
        method : str
            Scipy optimisation method (default ``"Nelder-Mead"``).

        Returns
        -------
        self  (for chaining)
        """
        from scipy.optimize import minimize

        theta0 = self._initial_theta()
        call_counter = [0]

        def callback(xk: np.ndarray) -> None:
            call_counter[0] += 1
            if self.verbose:
                loss = self._loss(xk)
                print(f"  iter {call_counter[0]:4d} | loss = {loss:.4e} | "
                      + " | ".join(f"{n}={v:.5f}" for n, v in zip(self.free_params, xk)))

        result = minimize(
            self._loss,
            theta0,
            method=method,
            callback=callback,
            options={"maxiter": max_iter, "xatol": tol, "fatol": tol, "disp": False},
        )

        self._apply_theta(result.x)

        # Record final state
        obs, fb = self._build_observables(result.x)
        state = AgentState(
            iteration=call_counter[0],
            params=self.params.copy(),
            S8=obs.S8(),
            S8_feedback=obs.S8_feedback(),
            residual=float(result.fun),
            A_baryon=fb.A_baryon,
        )
        self.history.append(state)

        if self.verbose:
            print(f"\nOptimisation {'converged' if result.success else 'stopped'}.")
            print(f"  Final loss  : {result.fun:.4e}")
            print(f"  S8          : {state.S8:.6f}")
            print(f"  S8 (feedback): {state.S8_feedback:.6f}")
            for name, val in zip(self.free_params, result.x):
                print(f"  {name:15s}: {val:.6f}")

        return self

    # ------------------------------------------------------------------
    # Single-step refinement (for iterative external loops)
    # ------------------------------------------------------------------

    def step(self) -> AgentState:
        """Perform one gradient-free update step (random perturbation + accept
        if loss decreases).  Useful for custom iterative loops.

        Returns
        -------
        AgentState  the state after this step.
        """
        theta = self._initial_theta()
        loss_before = self._loss(theta)

        # Propose: perturb each parameter by ±1 % (relative)
        rng = np.random.default_rng(seed=self._iteration)
        perturb = 1.0 + 0.01 * rng.standard_normal(len(theta))
        theta_new = theta * perturb
        loss_new = self._loss(theta_new)

        if loss_new < loss_before:
            self._apply_theta(theta_new)
            theta = theta_new

        obs, fb = self._build_observables(theta)
        state = AgentState(
            iteration=self._iteration,
            params=self.params.copy(),
            S8=obs.S8(),
            S8_feedback=obs.S8_feedback(),
            residual=float(min(loss_before, loss_new)),
            A_baryon=fb.A_baryon,
        )
        self.history.append(state)
        self._iteration += 1
        return state

    # ------------------------------------------------------------------
    # Results summary
    # ------------------------------------------------------------------

    def best_state(self) -> Optional[AgentState]:
        """Return the AgentState with the smallest residual."""
        if not self.history:
            return None
        return min(self.history, key=lambda s: s.residual)

    def summary(self) -> dict:
        """Return a dict summarising the best achieved state."""
        best = self.best_state()
        if best is None:
            return {}
        return {
            "iterations": best.iteration,
            "S8": best.S8,
            "S8_feedback": best.S8_feedback,
            "residual": best.residual,
            "A_baryon": best.A_baryon,
            "params": best.params,
        }
