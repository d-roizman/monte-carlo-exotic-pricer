"""Analytical Black-Scholes pricing, Greeks, and implied volatility solver."""

from __future__ import annotations

from typing import Literal
import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

OptionType = Literal["call", "put"]


def _validate_inputs(
    # _validate_inputs : verifie les conditions de domaine (S, K, tau, sigma > 0 et option_type dans {"call", "put"}) et léve une exception ValueError sinon.
    # (le préfixe "_" indique par convention une fonction interne au module).
    S: np.ndarray,
    K: np.ndarray,
    tau: np.ndarray,
    sigma: np.ndarray,
    option_type: str,
) -> None:
    if np.any(S <= 0.0):
        raise ValueError("Spot price S must be strictly positive.")
    if np.any(K <= 0.0):
        raise ValueError("Strike K must be strictly positive.")
    if np.any(tau <= 0.0):
        raise ValueError("Time to maturity tau must be strictly positive.")
    if np.any(sigma <= 0.0):
        raise ValueError("Volatility sigma must be strictly positive.")
    if option_type not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}.")


def _d_plus_minus(
    # _d_plus_minus : calcule de manière vectorisée les variables standardisées
    # d_+ = (ln(S/K) + (r - q) * tau) / (sigma * sqrt(tau)) + 0.5 * sigma * sqrt(tau) et d_- = d_+ - sigma * sqrt(tau) utilisées dans les formules de Black-Scholes (à vol constante)
    S: np.ndarray,
    K: np.ndarray,
    tau: np.ndarray,
    r: float,
    sigma: np.ndarray,
    q: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    sqrt_tau = np.sqrt(tau)
    vol_sqrt_tau = sigma * sqrt_tau
    d_plus = (np.log(S / K) + (r - q) * tau) / vol_sqrt_tau + 0.5 * vol_sqrt_tau
    d_minus = d_plus - vol_sqrt_tau
    return d_plus, d_minus


def bs_price(
    # bs_price : calcule le prix analytique d'un call ou d'un put européen sous Black-Scholes. Convertit les entrées en tableaux NumPy (vectorisation) et renvoie un float si toutes les entrées sont scalaires, sinon un np.ndarray.

    S: float | np.ndarray,
    K: float | np.ndarray,
    tau: float | np.ndarray,
    r: float,
    sigma: float | np.ndarray,
    option_type: OptionType = "call",
    q: float = 0.0,
) -> float | np.ndarray:
    """Compute vectorized Black-Scholes European call or put price."""
    S_arr, K_arr, tau_arr, sigma_arr = (
        np.asarray(S, dtype=float),
        np.asarray(K, dtype=float),
        np.asarray(tau, dtype=float),
        np.asarray(sigma, dtype=float),
    )
    _validate_inputs(S_arr, K_arr, tau_arr, sigma_arr, option_type)

    d_plus, d_minus = _d_plus_minus(S_arr, K_arr, tau_arr, r, sigma_arr, q)
    disc_q = np.exp(-q * tau_arr)
    disc_r = np.exp(-r * tau_arr)

    if option_type == "call":
        price = S_arr * disc_q * norm.cdf(d_plus) - K_arr * disc_r * norm.cdf(d_minus)
    else:
        price = K_arr * disc_r * norm.cdf(-d_minus) - S_arr * disc_q * norm.cdf(-d_plus)

    return float(price) if np.ndim(price) == 0 else price


def bs_greeks(
    # bs_greeks : calcule analytiquement et de manière vectorisée les sensibilités : Delta (dPi/dS), Gamma (d^2Pi/dS^2) et Vega (dPi/dsigma), et les renvoie dans un dictionnaire
    S: float | np.ndarray,
    K: float | np.ndarray,
    tau: float | np.ndarray,
    r: float,
    sigma: float | np.ndarray,
    option_type: OptionType = "call",
    q: float = 0.0,
) -> dict[str, float | np.ndarray]:
    """Compute vectorized Black-Scholes Delta, Gamma, and Vega."""
    S_arr, K_arr, tau_arr, sigma_arr = (
        np.asarray(S, dtype=float),
        np.asarray(K, dtype=float),
        np.asarray(tau, dtype=float),
        np.asarray(sigma, dtype=float),
    )
    _validate_inputs(S_arr, K_arr, tau_arr, sigma_arr, option_type)

    d_plus, _ = _d_plus_minus(S_arr, K_arr, tau_arr, r, sigma_arr, q)
    disc_q = np.exp(-q * tau_arr)
    sqrt_tau = np.sqrt(tau_arr)
    pdf_d_plus = norm.pdf(d_plus)

    if option_type == "call":
        delta = disc_q * norm.cdf(d_plus)
    else:
        delta = -disc_q * norm.cdf(-d_plus)

    gamma = disc_q * pdf_d_plus / (S_arr * sigma_arr * sqrt_tau)
    vega = S_arr * disc_q * sqrt_tau * pdf_d_plus

    is_scalar = np.ndim(delta) == 0
    return {
        "delta": float(delta) if is_scalar else delta,
        "gamma": float(gamma) if is_scalar else gamma,
        "vega": float(vega) if is_scalar else vega,
    }


def _implied_volatility_scalar(
    # _implied_volatility_scalar : résout Pi_bs(sigma) = target_price pour un prix scalaire après vérification des bornes d'absence d'arbitrage statique. Utilise Newton-Raphson (via le Vega) et bascule sur la méthode encadrée de Brent (brentq) si le Vega est trop faible ou si l'itération sort du domaine sigma > 0.
    target_price: float,
    S: float,
    K: float,
    tau: float,
    r: float,
    option_type: OptionType = "call",
    q: float = 0.0,
    tol: float = 1e-10,
    max_iter: int = 100,
) -> float:
    """Solve for scalar Black-Scholes implied volatility via Newton-Raphson + Brent fallback."""
    disc_q = np.exp(-q * tau)
    disc_r = np.exp(-r * tau)

    if option_type == "call":
        lower = max(S * disc_q - K * disc_r, 0.0)
        upper = S * disc_q
    else:
        lower = max(K * disc_r - S * disc_q, 0.0)
        upper = K * disc_r

    if not (lower < target_price < upper):
        raise ValueError(
            f"Target price {target_price:.6f} violates no-static-arbitrage bounds "
            f"({lower:.6f}, {upper:.6f})."
        )

    sigma = 0.25
    for _ in range(max_iter):
        price = bs_price(S, K, tau, r, sigma, option_type=option_type, q=q)
        diff = price - target_price
        if abs(diff) < tol:
            return float(sigma)
        vega = bs_greeks(S, K, tau, r, sigma, option_type=option_type, q=q)["vega"]
        if vega < 1e-12:
            break
        sigma_next = sigma - diff / vega
        if sigma_next <= 0.0:
            break
        sigma = sigma_next

    def objective(vol: float) -> float:
        return float(bs_price(S, K, tau, r, vol, option_type=option_type, q=q)) - target_price

    low_vol, high_vol = 1e-8, 5.0
    while objective(high_vol) < 0.0 and high_vol < 1e4:
        high_vol *= 2.0

    return float(brentq(objective, low_vol, high_vol, xtol=tol, rtol=tol))


def implied_volatility(
    # implied_volatility : interface publique qui harmonise les dimensions de target_price et K (broadcasting NumPy) puis applique _implied_volatility_scalar directement sur un scalaire ou élément par élément sur un tableau.
    target_price: float | np.ndarray,
    S: float,
    K: float | np.ndarray,
    tau: float,
    r: float,
    option_type: OptionType = "call",
    q: float = 0.0,
    tol: float = 1e-10,
) -> float | np.ndarray:
    """Compute Black-Scholes implied volatility for scalar or 1D array of prices/strikes."""
    prices_arr, K_arr = np.broadcast_arrays(
        np.asarray(target_price, dtype=float),
        np.asarray(K, dtype=float),
    )
    if prices_arr.ndim == 0:
        return _implied_volatility_scalar(
            float(prices_arr), S, float(K_arr), tau, r, option_type=option_type, q=q, tol=tol
        )
    vols = np.empty_like(prices_arr, dtype=float)
    for idx in np.ndindex(prices_arr.shape):
        vols[idx] = _implied_volatility_scalar(
            float(prices_arr[idx]),
            S,
            float(K_arr[idx]),
            tau,
            r,
            option_type=option_type,
            q=q,
            tol=tol,
        )
    return vols
