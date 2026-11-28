"""Unit tests for the analytical Black-Scholes module."""

import numpy as np
import pytest

from src.black_scholes import bs_greeks, bs_price, implied_volatility


def test_call_put_parity() -> None:
    S, K, tau, r, q, sigma = 100.0, np.array([80.0, 100.0, 120.0]), 1.5, 0.04, 0.01, 0.25
    call = bs_price(S, K, tau, r, sigma, option_type="call", q=q)
    put = bs_price(S, K, tau, r, sigma, option_type="put", q=q)
    rhs = S * np.exp(-q * tau) - K * np.exp(-r * tau)
    np.testing.assert_allclose(call - put, rhs, atol=1e-12)


def test_greeks_identities_and_finite_differences() -> None:
    S, K, tau, r, q, sigma = 100.0, 105.0, 1.0, 0.03, 0.01, 0.20
    g_call = bs_greeks(S, K, tau, r, sigma, option_type="call", q=q)
    g_put = bs_greeks(S, K, tau, r, sigma, option_type="put", q=q)

    # Exact identities from Proposition V.14
    assert np.isclose(g_call["delta"] - g_put["delta"], np.exp(-q * tau), atol=1e-12)
    assert np.isclose(g_call["gamma"], g_put["gamma"], atol=1e-12)
    assert np.isclose(g_call["vega"], g_put["vega"], atol=1e-12)
    assert np.isclose(g_call["vega"], S**2 * sigma * tau * g_call["gamma"], atol=1e-12)

    # Central finite-difference verification
    eps_s, eps_v = 1e-4, 1e-5
    c_up = bs_price(S + eps_s, K, tau, r, sigma, "call", q)
    c_mid = bs_price(S, K, tau, r, sigma, "call", q)
    c_dn = bs_price(S - eps_s, K, tau, r, sigma, "call", q)
    assert np.isclose(g_call["delta"], (c_up - c_dn) / (2 * eps_s), atol=1e-6)
    assert np.isclose(g_call["gamma"], (c_up - 2 * c_mid + c_dn) / (eps_s**2), atol=1e-5)

    c_vup = bs_price(S, K, tau, r, sigma + eps_v, "call", q)
    c_vdn = bs_price(S, K, tau, r, sigma - eps_v, "call", q)
    assert np.isclose(g_call["vega"], (c_vup - c_vdn) / (2 * eps_v), atol=1e-6)


def test_implied_volatility_round_trip() -> None:
    S, tau, r, q, true_sigma = 100.0, 1.0, 0.03, 0.0, 0.22
    strikes = np.array([70.0, 90.0, 100.0, 110.0, 140.0])
    for opt in ("call", "put"):
        prices = bs_price(S, strikes, tau, r, true_sigma, option_type=opt, q=q)
        recovered = implied_volatility(prices, S, strikes, tau, r, option_type=opt, q=q)
        np.testing.assert_allclose(recovered, true_sigma, atol=1e-9)


def test_implied_volatility_arbitrage_bounds() -> None:
    with pytest.raises(ValueError, match="no-static-arbitrage bounds"):
        implied_volatility(target_price=105.0, S=100.0, K=100.0, tau=1.0, r=0.02, option_type="call")
