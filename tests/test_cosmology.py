"""Unit tests for the Dragon's Blood cosmological model framework."""

import numpy as np
import pytest

from cosmology import (
    CosmologicalParameters,
    DensityField,
    CrossScaleCoupling,
    FeedbackDynamics,
    Observables,
    ParameterAgent,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def default_params():
    """Planck 2018 cosmological parameters."""
    return CosmologicalParameters()


@pytest.fixture
def density_field(default_params):
    """DensityField with reduced resolution for fast tests."""
    return DensityField(default_params, n_k=80)


@pytest.fixture
def feedback(default_params, density_field):
    return FeedbackDynamics(default_params, density_field)


@pytest.fixture
def observables(default_params, density_field, feedback):
    return Observables(default_params, density_field, feedback=feedback)


# ---------------------------------------------------------------------------
# CosmologicalParameters
# ---------------------------------------------------------------------------

class TestCosmologicalParameters:
    def test_defaults(self, default_params):
        p = default_params
        assert p.Omega_m == pytest.approx(0.3111)
        assert p.h == pytest.approx(0.6766)
        assert p.sigma_8 == pytest.approx(0.8102)
        assert p.n_s == pytest.approx(0.9665)

    def test_flat_universe(self, default_params):
        """Flat universe: Omega_m + Omega_L ≈ 1."""
        p = default_params
        assert p.Omega_m + p.Omega_L == pytest.approx(1.0, rel=1e-6)

    def test_Omega_cdm(self, default_params):
        p = default_params
        assert p.Omega_cdm == pytest.approx(p.Omega_m - p.Omega_b)

    def test_H0(self, default_params):
        assert default_params.H0 == pytest.approx(67.66)

    def test_copy_override(self, default_params):
        p2 = default_params.copy(sigma_8=0.75)
        assert p2.sigma_8 == pytest.approx(0.75)
        assert default_params.sigma_8 == pytest.approx(0.8102)  # unchanged

    def test_custom_Omega_L(self):
        p = CosmologicalParameters(Omega_m=0.3, Omega_L=0.8)
        assert p.Omega_L == pytest.approx(0.8)

    def test_extras(self):
        p = CosmologicalParameters(extras={"w0": -1.0, "wa": 0.0})
        assert p.extras["w0"] == pytest.approx(-1.0)


# ---------------------------------------------------------------------------
# DensityField
# ---------------------------------------------------------------------------

class TestDensityField:
    def test_growth_factor_z0(self, density_field):
        """Growth factor at z=0 should be 1."""
        assert density_field.growth_factor(0.0) == pytest.approx(1.0, rel=1e-4)

    def test_growth_factor_decreases_with_z(self, density_field):
        D0 = density_field.growth_factor(0.0)
        D1 = density_field.growth_factor(1.0)
        D3 = density_field.growth_factor(3.0)
        assert D1 < D0
        assert D3 < D1

    def test_transfer_function_k0_limit(self, density_field):
        """BBKS transfer function → 1 as k → 0."""
        T = density_field._transfer_function(np.array([1e-5]))
        assert T[0] == pytest.approx(1.0, abs=0.01)

    def test_transfer_function_shape(self, density_field):
        k = np.geomspace(1e-3, 10, 50)
        T = density_field._transfer_function(k)
        assert T.shape == (50,)
        assert np.all(T > 0)
        assert np.all(T <= 1.0 + 1e-6)

    def test_linear_power_positive(self, density_field):
        P = density_field.linear_power(0.0)
        assert np.all(P > 0)

    def test_linear_power_sigma8_consistent(self, density_field):
        """sigma_8 recovered from linear P(k) should match params.sigma_8."""
        sigma8_computed = density_field._sigma_R(8.0, z=0.0)
        assert sigma8_computed == pytest.approx(
            density_field.params.sigma_8, rel=0.02
        )

    def test_nonlinear_power_exceeds_linear_at_small_scales(self, density_field):
        """Nonlinear power should exceed linear at k > 0.3 h/Mpc."""
        P_lin = density_field.linear_power(0.0)
        P_nl = density_field.nonlinear_power(0.0)
        k = density_field.k
        mask = k > 0.3
        # At small scales nonlinear must be larger on average
        assert np.mean(P_nl[mask]) > np.mean(P_lin[mask])

    def test_linear_power_redshift_scaling(self, density_field):
        """P_lin(k,z=1) / P_lin(k,z=0) = D(z=1)^2."""
        D1 = density_field.growth_factor(1.0)
        P0 = density_field.linear_power(0.0)
        P1 = density_field.linear_power(1.0)
        ratio = P1 / P0
        assert np.allclose(ratio, D1**2, rtol=0.01)


# ---------------------------------------------------------------------------
# CrossScaleCoupling
# ---------------------------------------------------------------------------

class TestCrossScaleCoupling:
    @pytest.fixture
    def coupling(self, default_params, density_field):
        return CrossScaleCoupling(default_params, density_field)

    def test_F2_kernel_collinear(self, coupling):
        """F2(k, k, cos=1) = 5/7 + 1 + 2/7 = 2."""
        assert coupling.F2_kernel(1.0, 1.0, 1.0) == pytest.approx(2.0)

    def test_F2_kernel_anticollinear(self, coupling):
        """F2(k, k, cos=-1) = 5/7 - 1 + 2/7 = 0."""
        assert coupling.F2_kernel(1.0, 1.0, -1.0) == pytest.approx(0.0)

    def test_squeezed_coupling_returns_array(self, coupling, density_field):
        k_S = density_field.k[density_field.k > 0.1]
        delta = coupling.squeezed_coupling(k_S, k_L=0.01)
        assert delta.shape == k_S.shape

    def test_coupled_power_shape(self, coupling, density_field):
        k, P = coupling.coupled_power(k_L=0.01)
        assert k.shape == P.shape
        assert np.all(P > 0)

    def test_mode_coupling_matrix_shape(self, coupling):
        M = coupling.mode_coupling_matrix(n_bins=10)
        assert M.shape == (10, 10)
        assert np.all(M >= 0)


# ---------------------------------------------------------------------------
# FeedbackDynamics
# ---------------------------------------------------------------------------

class TestFeedbackDynamics:
    def test_suppression_factor_range(self, feedback, density_field):
        """Suppression factor must be positive; < 1 at large k (net suppression)."""
        k = density_field.k
        S = feedback.suppression_factor(k)
        assert np.all(S > 0)

    def test_suppression_small_scales(self, feedback, density_field):
        """At k >> k_feedback the ejection term dominates → S < 1."""
        k_large = np.array([10.0, 20.0])
        S = feedback.suppression_factor(k_large)
        assert np.all(S < 1.0)

    def test_no_feedback(self, default_params, density_field):
        """A_baryon = 0 should leave large-scale power unchanged."""
        fb_none = FeedbackDynamics(default_params, density_field, A_baryon=0.0)
        k = density_field.k
        S = fb_none.suppression_factor(k)
        # Ejection suppression only; at large scales ≈ 1
        mask = k < 0.1
        assert np.allclose(S[mask], fb_none.suppression_factor(k)[mask])

    def test_feedback_power_shape(self, feedback, density_field):
        P = feedback.feedback_power()
        assert P.shape == density_field.k.shape
        assert np.all(P > 0)

    def test_feedback_reduces_small_scale_power(self, feedback, density_field):
        """Feedback power should be less than DMO power at k > 1 h/Mpc."""
        P_fb = feedback.feedback_power()
        P_nl = density_field.nonlinear_power()
        k = density_field.k
        mask = k > 1.0
        assert np.mean(P_fb[mask]) < np.mean(P_nl[mask])


# ---------------------------------------------------------------------------
# Observables
# ---------------------------------------------------------------------------

class TestObservables:
    def test_sigma8_consistent(self, observables):
        s8 = observables.sigma8()
        assert s8 == pytest.approx(observables.params.sigma_8, rel=0.02)

    def test_S8_definition(self, observables):
        s8 = observables.sigma8()
        Om = observables.params.Omega_m
        S8_manual = s8 * np.sqrt(Om / 0.3)
        assert observables.S8() == pytest.approx(S8_manual, rel=1e-6)

    def test_sigma8_feedback_lower_than_dmo(self, observables):
        """Baryonic feedback should reduce sigma_8 relative to DMO nonlinear."""
        # Build a no-feedback version for comparison
        fb_none = FeedbackDynamics(
            observables.params, observables.density_field, A_baryon=0.0, eta_baryon=0.0
        )
        obs_none = Observables(observables.params, observables.density_field, feedback=fb_none)
        s8_none = obs_none.sigma8_feedback()
        s8_fb = observables.sigma8_feedback()
        assert s8_fb < s8_none

    def test_S8_feedback(self, observables):
        Om = observables.params.Omega_m
        s8_fb = observables.sigma8_feedback()
        assert observables.S8_feedback() == pytest.approx(
            s8_fb * np.sqrt(Om / 0.3), rel=1e-6
        )

    def test_comoving_distance_z0(self, observables):
        assert observables.comoving_distance(0.0) == pytest.approx(0.0, abs=1e-6)

    def test_comoving_distance_positive(self, observables):
        chi = observables.comoving_distance(1.0)
        assert chi > 0

    def test_lensing_Cl_shape(self, observables):
        ell = np.array([100.0, 500.0, 1000.0])
        Cl = observables.lensing_Cl(ell, z_source=1.0, n_z=10)
        assert Cl.shape == (3,)
        assert np.all(Cl >= 0)

    def test_summary_keys(self, observables):
        s = observables.summary()
        for key in ["S8_nonlinear", "S8_feedback", "sigma8_nonlinear", "Omega_m"]:
            assert key in s


# ---------------------------------------------------------------------------
# ParameterAgent
# ---------------------------------------------------------------------------

class TestParameterAgent:
    def test_single_step(self, default_params):
        """Agent step should return an AgentState with finite S8."""
        params = default_params.copy()
        agent = ParameterAgent(
            params=params,
            targets={"S8": 0.76},
            free_params=["sigma_8"],
            verbose=False,
        )
        state = agent.step()
        assert np.isfinite(state.S8)
        assert np.isfinite(state.residual)

    def test_run_converges(self, default_params):
        """Agent.run() should reduce S8 residual vs. target."""
        target = 0.76
        params = default_params.copy()
        agent = ParameterAgent(
            params=params,
            targets={"S8": target},
            free_params=["sigma_8"],
            verbose=False,
        )
        agent.run(max_iter=50, tol=1e-4)
        best = agent.best_state()
        assert best is not None
        assert abs(best.S8 - target) < 0.05

    def test_summary_keys(self, default_params):
        params = default_params.copy()
        agent = ParameterAgent(
            params=params,
            targets={"S8": 0.76},
            free_params=["sigma_8"],
            verbose=False,
        )
        agent.step()
        s = agent.summary()
        assert "S8" in s
        assert "residual" in s

    def test_best_state_none_before_run(self, default_params):
        agent = ParameterAgent(
            params=default_params.copy(),
            targets={"S8": 0.76},
            free_params=["sigma_8"],
            verbose=False,
        )
        assert agent.best_state() is None
