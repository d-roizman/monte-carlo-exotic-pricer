"""Unit tests for Monte-Carlo Greek estimators (Black-Scholes and Heston)."""

import numpy as np
import pytest

from src.black_scholes import bs_greeks
from src.greeks import (
    bs_european_greeks_pathwise_lrm,
    greeks_black_scholes,
    greeks_heston,
)
from src.models import HestonParams, heston_price


def test_bs_european_fd_greeks_vs_analytical() -> None:
    S0, K, T, r, q, sigma = 100.0, 100.0, 1.0, 0.03, 0.01, 0.25
    for opt in ("call", "put"):
        exact = bs_greeks(S0, K, T, r, sigma, option_type=opt, q=q)
        mc = greeks_black_scholes(
            S0, K, T, r, sigma, n_paths=100_000, n_steps=1, option_type=opt, q=q, seed=42
        )
        assert abs(mc["delta"].value - exact["delta"]) < max(4.0 * mc["delta"].std_error, 3e-3)
        assert abs(mc["gamma"].value - exact["gamma"]) < max(4.0 * mc["gamma"].std_error, 2e-3)
        assert abs(mc["vega"].value - exact["vega"]) < max(4.0 * mc["vega"].std_error, 0.3)


def test_bs_pathwise_and_lrm_vs_analytical() -> None:
    S0, K, T, r, q, sigma = 100.0, 105.0, 1.0, 0.03, 0.0, 0.22
    exact = bs_greeks(S0, K, T, r, sigma, option_type="call", q=q)
    est = bs_european_greeks_pathwise_lrm(
        S0, K, T, r, sigma, n_paths=120_000, option_type="call", q=q, seed=7
    )

    assert abs(est["delta_pathwise"].value - exact["delta"]) < 4.0 * est["delta_pathwise"].std_error
    assert abs(est["vega_pathwise"].value - exact["vega"]) < 4.0 * est["vega_pathwise"].std_error
    assert abs(est["delta_lrm"].value - exact["delta"]) < 4.0 * est["delta_lrm"].std_error
    assert abs(est["gamma_lrm"].value - exact["gamma"]) < 4.0 * est["gamma_lrm"].std_error
    assert abs(est["vega_lrm"].value - exact["vega"]) < 4.0 * est["vega_lrm"].std_error

    # Pathwise estimator achieves strictly lower variance than LRM on continuous payoffs
    assert est["delta_pathwise"].std_error < est["delta_lrm"].std_error
    assert est["vega_pathwise"].std_error < est["vega_lrm"].std_error


def test_bs_exotic_greeks_sanity() -> None:
    S0, K, T, r, sigma = 100.0, 100.0, 1.0, 0.03, 0.20

    asian_g = greeks_black_scholes(
        S0, K, T, r, sigma, n_paths=40_000, n_steps=50, option_kind="asian", seed=12
    )
    assert 0.0 < asian_g["delta"].value < 1.0
    assert asian_g["gamma"].value > 0.0
    assert asian_g["vega"].value > 0.0

    dao_g = greeks_black_scholes(
        S0,
        K,
        T,
        r,
        sigma,
        n_paths=40_000,
        n_steps=50,
        option_kind="barrier",
        barrier=80.0,
        barrier_type="down-and-out",
        seed=12,
    )
    assert dao_g["delta"].value > 0.0
    assert dao_g["vega"].value > 0.0


def test_heston_greeks_bs_limit_and_fourier_benchmark() -> None:
    S0, K, T, r = 100.0, 100.0, 1.0, 0.03

    # 1. Black-Scholes limit (xi = 0, v0 = theta = sigma^2) with parallel vol shift
    sigma = 0.25
    bs_params = HestonParams(v0=sigma**2, kappa=2.0, theta=sigma**2, xi=0.0, rho=-0.7)
    exact_bs = bs_greeks(S0, K, T, r, sigma, option_type="call")
    he_bs = greeks_heston(
        S0,
        K,
        T,
        r,
        bs_params,
        n_paths=40_000,
        n_steps=40,
        parallel_vol_shift=True,
        seed=5,
    )
    assert abs(he_bs["delta"].value - exact_bs["delta"]) < 0.015
    assert abs(he_bs["gamma"].value - exact_bs["gamma"]) < 0.005
    assert abs(he_bs["vega"].value - exact_bs["vega"]) < 0.8

    # 2. General Heston model vs finite differences on Fourier benchmark
    params = HestonParams(v0=0.04, kappa=2.0, theta=0.04, xi=0.35, rho=-0.7)
    he_g = greeks_heston(S0, K, T, r, params, n_paths=50_000, n_steps=80, seed=9)

    eps_s, eps_v = 0.2, 0.002
    fourier_delta = (
        heston_price(S0 + eps_s, K, T, r, params) - heston_price(S0 - eps_s, K, T, r, params)
    ) / (2.0 * eps_s)
    p_up = HestonParams(v0=(0.2 + eps_v) ** 2, kappa=2.0, theta=0.04, xi=0.35, rho=-0.7)
    p_dn = HestonParams(v0=(0.2 - eps_v) ** 2, kappa=2.0, theta=0.04, xi=0.35, rho=-0.7)
    fourier_vega = (heston_price(S0, K, T, r, p_up) - heston_price(S0, K, T, r, p_dn)) / (
        2.0 * eps_v
    )

    assert abs(he_g["delta"].value - fourier_delta) < 0.015
    assert he_g["gamma"].value > 0.0
    assert abs(he_g["vega"].value - fourier_vega) < 0.8


def test_greeks_input_validation() -> None:
    params = HestonParams(v0=0.04, kappa=2.0, theta=0.04, xi=0.3, rho=-0.5)
    with pytest.raises(ValueError):
        greeks_black_scholes(100.0, 100.0, 1.0, 0.03, 0.2, n_paths=1000, vol_bump=0.25)
    with pytest.raises(ValueError):
        greeks_heston(100.0, 100.0, 1.0, 0.03, params, n_paths=1000, rel_spot_bump=0.0)
