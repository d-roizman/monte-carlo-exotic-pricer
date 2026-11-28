"""Unit tests for Black-Scholes and Heston stochastic simulators."""

import time
import numpy as np

from src.black_scholes import bs_price
from src.models import (
    HestonParams,
    heston_price,
    simulate_black_scholes,
    simulate_heston,
)


def test_bs_simulation_martingale_and_european_call() -> None:
    S0, K, T, r, q, sigma = 100.0, 105.0, 1.0, 0.04, 0.01, 0.20
    paths = simulate_black_scholes(
        S0, T, r, sigma, n_paths=100_000, n_steps=50, q=q, antithetic=True, seed=42
    )
    assert paths.shape == (100_000, 51)
    assert np.all(paths[:, 0] == S0)
    assert np.all(paths > 0.0)

    # Martingale property: E[e^{-(r-q)T} S_T] = S0
    discounted_mean = np.exp(-(r - q) * T) * np.mean(paths[:, -1])
    assert np.isclose(discounted_mean, S0, rtol=2e-3)

    # Agreement with analytical Black-Scholes call price
    mc_call = np.exp(-r * T) * np.mean(np.maximum(paths[:, -1] - K, 0.0))
    exact_call = bs_price(S0, K, T, r, sigma, option_type="call", q=q)
    assert abs(mc_call - exact_call) < 0.05


def test_heston_reduces_to_black_scholes_when_xi_zero() -> None:
    S0, K, T, r, q, sigma = 100.0, 100.0, 1.0, 0.03, 0.0, 0.25
    params = HestonParams(v0=sigma**2, kappa=2.0, theta=sigma**2, xi=0.0, rho=-0.7)
    assert params.satisfies_feller

    exact_bs = bs_price(S0, K, T, r, sigma, option_type="call", q=q)
    fourier_he = heston_price(S0, K, T, r, params, option_type="call", q=q)
    assert np.isclose(fourier_he, exact_bs, atol=1e-10)


def test_heston_simulation_moments_and_fourier_benchmark() -> None:
    S0, K, T, r, q = 100.0, 100.0, 1.0, 0.03, 0.0
    params = HestonParams(v0=0.04, kappa=2.0, theta=0.06, xi=0.35, rho=-0.7)
    assert params.satisfies_feller

    for scheme in ("full_truncation", "reflection"):
        S_paths, v_paths = simulate_heston(
            S0,
            T,
            r,
            params,
            n_paths=80_000,
            n_steps=100,
            q=q,
            scheme=scheme,
            antithetic=True,
            seed=123,
            return_variance=True,
        )
        assert S_paths.shape == (80_000, 101)
        assert np.all(S_paths > 0.0)
        assert np.all(v_paths >= 0.0)

        # Martingale property (Proposition V.18): E[e^{-(r-q)T} S_T] = S0
        discounted_spot = np.exp(-(r - q) * T) * np.mean(S_paths[:, -1])
        assert np.isclose(discounted_spot, S0, rtol=5e-3)

        # Exact expected terminal variance: E[v_T] = theta + (v0 - theta) * exp(-kappa * T)
        expected_vT = params.theta + (params.v0 - params.theta) * np.exp(-params.kappa * T)
        assert np.isclose(np.mean(v_paths[:, -1]), expected_vT, rtol=2e-2)

        # European call agreement with Fourier semi-analytical benchmark
        mc_call = np.exp(-r * T) * np.mean(np.maximum(S_paths[:, -1] - K, 0.0))
        exact_call = heston_price(S0, K, T, r, params, option_type="call", q=q)
        assert abs(mc_call - exact_call) < 0.12


def test_vectorization_speed_100k_paths() -> None:
    params = HestonParams(v0=0.04, kappa=2.0, theta=0.04, xi=0.5, rho=-0.7)
    t0 = time.perf_counter()
    _ = simulate_heston(100.0, 1.0, 0.03, params, n_paths=100_000, n_steps=100, seed=0)
    elapsed = time.perf_counter() - t0
    assert elapsed < 3.0
