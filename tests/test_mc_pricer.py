"""Unit tests for the Monte-Carlo pricing engine and variance reduction methods."""

import numpy as np
import pytest

from src.black_scholes import bs_price
from src.models import HestonParams, heston_price
from src.pricer import price_black_scholes, price_heston


def test_bs_european_all_methods_accuracy_and_variance_reduction() -> None:
    S0, K, T, r, q, sigma = 100.0, 100.0, 1.0, 0.03, 0.01, 0.25
    exact = float(bs_price(S0, K, T, r, sigma, option_type="call", q=q))

    res_std = price_black_scholes(
        S0, K, T, r, sigma, n_paths=32_768, n_steps=1, method="standard", q=q, seed=42
    )
    res_anti = price_black_scholes(
        S0, K, T, r, sigma, n_paths=32_768, n_steps=1, method="antithetic", q=q, seed=42
    )
    res_cv = price_black_scholes(
        S0, K, T, r, sigma, n_paths=32_768, n_steps=1, method="control_variate", q=q, seed=42
    )
    res_qmc = price_black_scholes(
        S0, K, T, r, sigma, n_paths=32_768, n_steps=1, method="sobol", q=q, seed=42
    )

    for res in (res_std, res_anti, res_cv, res_qmc):
        assert abs(res.price - exact) < 4.0 * res.std_error
        assert res.ci_lower < res.price < res.ci_upper

    # Variance reduction checks at equal number of simulated paths
    assert res_anti.std_error < res_std.std_error
    assert res_cv.std_error < res_std.std_error
    assert res_qmc.std_error < res_std.std_error


def test_bs_asian_and_barrier_control_variate() -> None:
    S0, K, T, r, sigma = 100.0, 100.0, 1.0, 0.03, 0.20
    n_paths, n_steps = 30_000, 50

    asian_std = price_black_scholes(
        S0, K, T, r, sigma, n_paths, n_steps, option_kind="asian", method="standard", seed=7
    )
    asian_cv = price_black_scholes(
        S0, K, T, r, sigma, n_paths, n_steps, option_kind="asian", method="control_variate", seed=7
    )
    assert asian_cv.std_error < 0.7 * asian_std.std_error

    dao_std = price_black_scholes(
        S0,
        K,
        T,
        r,
        sigma,
        n_paths,
        n_steps,
        option_kind="barrier",
        barrier=85.0,
        barrier_type="down-and-out",
        method="standard",
        seed=7,
    )
    dao_cv = price_black_scholes(
        S0,
        K,
        T,
        r,
        sigma,
        n_paths,
        n_steps,
        option_kind="barrier",
        barrier=85.0,
        barrier_type="down-and-out",
        method="control_variate",
        seed=7,
    )
    exact_eur = float(bs_price(S0, K, T, r, sigma, option_type="call"))
    assert 0.0 < dao_cv.price < exact_eur
    assert dao_cv.std_error < 0.7 * dao_std.std_error


def test_heston_european_all_methods_vs_fourier() -> None:
    S0, K, T, r = 100.0, 100.0, 1.0, 0.03
    params = HestonParams(v0=0.04, kappa=2.0, theta=0.04, xi=0.35, rho=-0.7)
    exact_he = heston_price(S0, K, T, r, params, option_type="call")

    res_std = price_heston(
        S0, K, T, r, params, n_paths=32_768, n_steps=80, method="standard", seed=10
    )
    res_anti = price_heston(
        S0, K, T, r, params, n_paths=32_768, n_steps=80, method="antithetic", seed=10
    )
    res_cv = price_heston(
        S0, K, T, r, params, n_paths=32_768, n_steps=80, method="control_variate", seed=10
    )
    res_qmc = price_heston(
        S0, K, T, r, params, n_paths=32_768, n_steps=80, method="sobol", seed=10
    )

    for res in (res_std, res_anti, res_cv, res_qmc):
        assert abs(res.price - exact_he) < 0.15

    # Control variate using exact Black-Scholes benchmark strongly reduces variance
    assert res_cv.std_error < 0.55 * res_std.std_error
    assert res_anti.std_error < res_std.std_error


def test_heston_barrier_in_out_parity_and_validation() -> None:
    S0, K, T, r = 100.0, 100.0, 1.0, 0.03
    params = HestonParams(v0=0.04, kappa=2.0, theta=0.04, xi=0.4, rho=-0.7)

    eur = price_heston(S0, K, T, r, params, n_paths=20_000, n_steps=50, option_kind="european", seed=5)
    dao = price_heston(
        S0,
        K,
        T,
        r,
        params,
        n_paths=20_000,
        n_steps=50,
        option_kind="barrier",
        barrier=85.0,
        barrier_type="down-and-out",
        seed=5,
    )
    dai = price_heston(
        S0,
        K,
        T,
        r,
        params,
        n_paths=20_000,
        n_steps=50,
        option_kind="barrier",
        barrier=85.0,
        barrier_type="down-and-in",
        seed=5,
    )
    assert np.isclose(dao.price + dai.price, eur.price, atol=1e-12)

    with pytest.raises(ValueError, match="power of 2"):
        price_black_scholes(S0, K, T, r, 0.2, n_paths=10_000, n_steps=1, method="sobol")
