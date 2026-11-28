"""Monte-Carlo Greek estimators (CRN finite differences, Pathwise, and Likelihood Ratio)."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from src.models import (
    HestonParams,
    HestonScheme,
    _generate_normals,
    simulate_black_scholes,
    simulate_heston,
)
from src.payoffs import AveragingType, BarrierType, OptionType, european_payoff
from src.pricer import OptionKind, _evaluate_payoff


# GreekEstimate : conteneur immuable regroupant l'estimation numérique d'une Grecque
# (value) et son erreur standard Monte-Carlo (std_error).
@dataclass(frozen=True)
class GreekEstimate:
    value: float
    std_error: float


# _summarize_greek : calcule la moyenne empirique et l'erreur standard d'un vecteur
# d'estimateurs trajectoriels de sensibilité. Si antithetic=True, moyenne d'abord les
# paires antithétiques (première et seconde moitié) afin de calculer une erreur standard
# exacte sur des réalisations indépendantes.
def _summarize_greek(samples: np.ndarray, antithetic: bool) -> GreekEstimate:
    if antithetic:
        half = len(samples) // 2
        effective = 0.5 * (samples[:half] + samples[half:])
    else:
        effective = samples
    return GreekEstimate(
        value=float(np.mean(effective)),
        std_error=float(np.std(effective, ddof=1) / np.sqrt(len(effective))),
    )


# greeks_black_scholes : estime Delta, Gamma et Vega d'une option européenne, asiatique
# ou barrière dans le modèle de Black-Scholes par différences finies centrées avec
# nombres aléatoires communs (CRN). Exploite la linéarité en S0 pour Delta/Gamma et
# réutilise exactement les mêmes tirages gaussiens Z pour Vega.
def greeks_black_scholes(
    S0: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    n_paths: int,
    n_steps: int = 50,
    option_kind: OptionKind = "european",
    option_type: OptionType = "call",
    q: float = 0.0,
    barrier: float | None = None,
    barrier_type: BarrierType = "down-and-out",
    averaging: AveragingType = "arithmetic",
    rel_spot_bump: float = 0.01,
    vol_bump: float = 0.01,
    antithetic: bool = True,
    seed: int | None = None,
) -> dict[str, GreekEstimate]:
    if not (0.0 < rel_spot_bump < 1.0):
        raise ValueError("rel_spot_bump must lie strictly in (0, 1).")
    if not (0.0 < vol_bump < sigma):
        raise ValueError("vol_bump must satisfy 0 < vol_bump < sigma.")

    rng = np.random.default_rng(seed)
    Z = _generate_normals(n_paths, n_steps, antithetic=antithetic, rng=rng)
    disc = np.exp(-r * T)

    # Simulation de base et mise à l'échelle exacte pour S0 +/- eps_S (CRN)
    paths_mid = simulate_black_scholes(S0, T, r, sigma, n_paths=n_paths, n_steps=n_steps, q=q, Z=Z)
    eps_s = rel_spot_bump * S0
    paths_up = paths_mid * (1.0 + rel_spot_bump)
    paths_dn = paths_mid * (1.0 - rel_spot_bump)

    pay_mid = disc * _evaluate_payoff(
        paths_mid, K, option_kind, option_type, barrier, barrier_type, averaging
    )
    pay_up = disc * _evaluate_payoff(
        paths_up, K, option_kind, option_type, barrier, barrier_type, averaging
    )
    pay_dn = disc * _evaluate_payoff(
        paths_dn, K, option_kind, option_type, barrier, barrier_type, averaging
    )

    delta_samples = (pay_up - pay_dn) / (2.0 * eps_s)
    gamma_samples = (pay_up - 2.0 * pay_mid + pay_dn) / (eps_s**2)

    # Simulation perturbée en volatilité avec les mêmes tirages Z (CRN)
    paths_vup = simulate_black_scholes(
        S0, T, r, sigma + vol_bump, n_paths=n_paths, n_steps=n_steps, q=q, Z=Z
    )
    paths_vdn = simulate_black_scholes(
        S0, T, r, sigma - vol_bump, n_paths=n_paths, n_steps=n_steps, q=q, Z=Z
    )
    pay_vup = disc * _evaluate_payoff(
        paths_vup, K, option_kind, option_type, barrier, barrier_type, averaging
    )
    pay_vdn = disc * _evaluate_payoff(
        paths_vdn, K, option_kind, option_type, barrier, barrier_type, averaging
    )
    vega_samples = (pay_vup - pay_vdn) / (2.0 * vol_bump)

    return {
        "delta": _summarize_greek(delta_samples, antithetic=antithetic),
        "gamma": _summarize_greek(gamma_samples, antithetic=antithetic),
        "vega": _summarize_greek(vega_samples, antithetic=antithetic),
    }


# greeks_heston : estime Delta, Gamma et Vega d'une option européenne, asiatique ou
# barrière dans le modèle de Heston par différences finies centrées avec CRN.
# Par défaut, Vega mesure la dérivée par rapport à la volatilité initiale sqrt(v0) ;
# si parallel_vol_shift=True, décale simultanément sqrt(v0) et sqrt(theta).
def greeks_heston(
    S0: float,
    K: float,
    T: float,
    r: float,
    params: HestonParams,
    n_paths: int,
    n_steps: int = 100,
    option_kind: OptionKind = "european",
    option_type: OptionType = "call",
    q: float = 0.0,
    barrier: float | None = None,
    barrier_type: BarrierType = "down-and-out",
    averaging: AveragingType = "arithmetic",
    scheme: HestonScheme = "full_truncation",
    rel_spot_bump: float = 0.01,
    vol_bump: float = 0.01,
    parallel_vol_shift: bool = False,
    antithetic: bool = True,
    seed: int | None = None,
) -> dict[str, GreekEstimate]:
    if not (0.0 < rel_spot_bump < 1.0):
        raise ValueError("rel_spot_bump must lie strictly in (0, 1).")

    sigma0 = float(np.sqrt(params.v0))
    if not (0.0 < vol_bump < sigma0):
        raise ValueError("vol_bump must satisfy 0 < vol_bump < sqrt(v0).")
    if parallel_vol_shift:
        sigma_theta = float(np.sqrt(params.theta))
        if vol_bump >= sigma_theta:
            raise ValueError("vol_bump must satisfy vol_bump < sqrt(theta) for parallel shift.")

    rng = np.random.default_rng(seed)
    z_v = _generate_normals(n_paths, n_steps, antithetic=antithetic, rng=rng)
    z_indep = _generate_normals(n_paths, n_steps, antithetic=antithetic, rng=rng)
    disc = np.exp(-r * T)

    # Simulation de base et mise à l'échelle exacte en S0 (v_t ne dépend pas de S0)
    paths_mid = simulate_heston(
        S0, T, r, params, n_paths=n_paths, n_steps=n_steps, q=q, scheme=scheme, Z_v=z_v, Z_indep=z_indep
    )
    eps_s = rel_spot_bump * S0
    paths_up = paths_mid * (1.0 + rel_spot_bump)
    paths_dn = paths_mid * (1.0 - rel_spot_bump)

    pay_mid = disc * _evaluate_payoff(
        paths_mid, K, option_kind, option_type, barrier, barrier_type, averaging
    )
    pay_up = disc * _evaluate_payoff(
        paths_up, K, option_kind, option_type, barrier, barrier_type, averaging
    )
    pay_dn = disc * _evaluate_payoff(
        paths_dn, K, option_kind, option_type, barrier, barrier_type, averaging
    )

    delta_samples = (pay_up - pay_dn) / (2.0 * eps_s)
    gamma_samples = (pay_up - 2.0 * pay_mid + pay_dn) / (eps_s**2)

    # Perturbation de la volatilité avec réutilisation des mêmes tirages (z_v, z_indep)
    theta_up = (np.sqrt(params.theta) + vol_bump) ** 2 if parallel_vol_shift else params.theta
    theta_dn = (np.sqrt(params.theta) - vol_bump) ** 2 if parallel_vol_shift else params.theta

    params_up = HestonParams(
        v0=(sigma0 + vol_bump) ** 2,
        kappa=params.kappa,
        theta=float(theta_up),
        xi=params.xi,
        rho=params.rho,
    )
    params_dn = HestonParams(
        v0=(sigma0 - vol_bump) ** 2,
        kappa=params.kappa,
        theta=float(theta_dn),
        xi=params.xi,
        rho=params.rho,
    )

    paths_vup = simulate_heston(
        S0,
        T,
        r,
        params_up,
        n_paths=n_paths,
        n_steps=n_steps,
        q=q,
        scheme=scheme,
        Z_v=z_v,
        Z_indep=z_indep,
    )
    paths_vdn = simulate_heston(
        S0,
        T,
        r,
        params_dn,
        n_paths=n_paths,
        n_steps=n_steps,
        q=q,
        scheme=scheme,
        Z_v=z_v,
        Z_indep=z_indep,
    )
    pay_vup = disc * _evaluate_payoff(
        paths_vup, K, option_kind, option_type, barrier, barrier_type, averaging
    )
    pay_vdn = disc * _evaluate_payoff(
        paths_vdn, K, option_kind, option_type, barrier, barrier_type, averaging
    )
    vega_samples = (pay_vup - pay_vdn) / (2.0 * vol_bump)

    return {
        "delta": _summarize_greek(delta_samples, antithetic=antithetic),
        "gamma": _summarize_greek(gamma_samples, antithetic=antithetic),
        "vega": _summarize_greek(vega_samples, antithetic=antithetic),
    }


# bs_european_greeks_pathwise_lrm : calcule sans biais de pas de perturbation les
# Grecques d'une option européenne sous Black-Scholes par deux méthodes exactes :
# - processus tangent / Pathwise (delta_pathwise, vega_pathwise) ;
# - rapport de vraisemblance / LRM (delta_lrm, gamma_lrm, vega_lrm).
def bs_european_greeks_pathwise_lrm(
    S0: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    n_paths: int,
    option_type: OptionType = "call",
    q: float = 0.0,
    antithetic: bool = True,
    seed: int | None = None,
) -> dict[str, GreekEstimate]:
    if S0 <= 0.0 or K <= 0.0 or T <= 0.0 or sigma <= 0.0:
        raise ValueError("S0, K, T, and sigma must be strictly positive.")
    if option_type not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}.")

    rng = np.random.default_rng(seed)
    Z = _generate_normals(n_paths, 1, antithetic=antithetic, rng=rng)[:, 0]
    sqrt_T = np.sqrt(T)
    disc = np.exp(-r * T)

    S_T = S0 * np.exp((r - q - 0.5 * sigma**2) * T + sigma * sqrt_T * Z)
    payoff = disc * european_payoff(S_T, K, option_type=option_type)

    # Méthode Pathwise (dérivée trajectorielle g'(S_T) * dS_T/dtheta)
    if option_type == "call":
        g_prime = (S_T > K).astype(float)
    else:
        g_prime = -(S_T < K).astype(float)

    delta_pw = disc * g_prime * (S_T / S0)
    vega_pw = disc * g_prime * S_T * (sqrt_T * Z - sigma * T)

    # Méthode du rapport de vraisemblance (poids de score)
    weight_delta = Z / (S0 * sigma * sqrt_T)
    weight_gamma = ((Z**2 - 1.0) / (sigma * sqrt_T) - Z) / (S0**2 * sigma * sqrt_T)
    weight_vega = (Z**2 - 1.0) / sigma - Z * sqrt_T

    return {
        "delta_pathwise": _summarize_greek(delta_pw, antithetic=antithetic),
        "vega_pathwise": _summarize_greek(vega_pw, antithetic=antithetic),
        "delta_lrm": _summarize_greek(payoff * weight_delta, antithetic=antithetic),
        "gamma_lrm": _summarize_greek(payoff * weight_gamma, antithetic=antithetic),
        "vega_lrm": _summarize_greek(payoff * weight_vega, antithetic=antithetic),
    }
