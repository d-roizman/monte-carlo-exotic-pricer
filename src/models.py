"""Stochastic process simulators (Black-Scholes & Heston) and Heston Fourier benchmark."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
import numpy as np
from scipy.integrate import quad

OptionType = Literal["call", "put"]
HestonScheme = Literal["full_truncation", "reflection"]


# HestonParams : conteneur immuable regroupant les 5 paramètres du modèle de Heston (v0, kappa, theta, xi, rho). Valide automatiquement leur domaine à la création et expose une propriété indiquant si la condition de Feller 2*kappa*theta >= xi^2 est satisfaite.

@dataclass(frozen=True)
class HestonParams:
    v0: float
    kappa: float
    theta: float
    xi: float
    rho: float

    # __post_init__ : méthode appelée automatiquement après la création d'une instance de HestonParams pour vérifier la positivité des paramètres et |rho| <= 1.
    def __post_init__(self) -> None:
        if self.v0 < 0.0:
            raise ValueError("Initial variance v0 must be non-negative.")
        if self.kappa <= 0.0:
            raise ValueError("Mean-reversion speed kappa must be strictly positive.")
        if self.theta < 0.0:
            raise ValueError("Long-term variance theta must be non-negative.")
        if self.xi < 0.0:
            raise ValueError("Vol-of-vol xi must be non-negative.")
        if not (-1.0 <= self.rho <= 1.0):
            raise ValueError("Correlation rho must lie in [-1, 1].")

    # satisfies_feller : renvoie True si la condition de Feller (2*kappa*theta >= xi^2) garantissant la stricte positivité du processus CIR continu (pour v0 > 0) est vérifiée.

    @property
    def satisfies_feller(self) -> bool:
        return 2.0 * self.kappa * self.theta >= self.xi**2


# _generate_normals : génère une matrice de variables gaussiennes centrées réduites de taille (n_paths, n_steps). Si antithetic=True, tire seulement n_paths/2 lignes Z puis empile [Z, -Z] pour produire des paires antithétiques.

def _generate_normals(
    n_paths: int,
    n_steps: int,
    antithetic: bool = False,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    if n_paths <= 0 or n_steps <= 0:
        raise ValueError("n_paths and n_steps must be strictly positive integers.")
    generator = rng if rng is not None else np.random.default_rng()

    if antithetic:
        if n_paths % 2 != 0:
            raise ValueError("n_paths must be even when antithetic=True.")
        z_half = generator.standard_normal((n_paths // 2, n_steps))
        return np.vstack((z_half, -z_half))

    return generator.standard_normal((n_paths, n_steps))


# simulate_black_scholes : simule exactement et de manière entièrement vectorisée n_paths trajectoires du modèle de Black-Scholes sur n_steps pas de temps uniformes. Permet de fournir des tirages gaussiens Z externes (utile pour Quasi-Monte-Carlo, variable de contrôle et différences finies à nombres aléatoires communs). Renvoie un tableau de forme (n_paths, n_steps + 1) incluant S0 en colonne 0.
def simulate_black_scholes(
    S0: float,
    T: float,
    r: float,
    sigma: float,
    n_paths: int,
    n_steps: int = 1,
    q: float = 0.0,
    antithetic: bool = False,
    seed: int | None = None,
    Z: np.ndarray | None = None,
) -> np.ndarray:
    if S0 <= 0.0 or T <= 0.0 or sigma <= 0.0:
        raise ValueError("S0, T, and sigma must be strictly positive.")

    if Z is None:
        rng = np.random.default_rng(seed)
        normals = _generate_normals(n_paths, n_steps, antithetic=antithetic, rng=rng)
    else:
        normals = np.asarray(Z, dtype=float)
        if normals.shape != (n_paths, n_steps):
            raise ValueError(f"Expected Z of shape {(n_paths, n_steps)}, got {normals.shape}.")

    dt = T / n_steps
    drift = (r - q - 0.5 * sigma**2) * dt
    diffusion = sigma * np.sqrt(dt)

    log_paths = np.empty((n_paths, n_steps + 1), dtype=float)
    log_paths[:, 0] = np.log(S0)
    np.cumsum(drift + diffusion * normals, axis=1, out=log_paths[:, 1:])
    log_paths[:, 1:] += log_paths[:, 0:1]

    paths = np.exp(log_paths)
    paths[:, 0] = S0
    return paths

# simulate_heston : simule n_paths trajectoires du modèle de Heston sur n_steps pas de temps par schéma log-Euler vectorisé sur les trajectoires, avec au choix la troncature complète ("full_truncation") ou la réflexion ("reflection") pour la variance. Renvoie S de forme (n_paths, n_steps + 1), ou le couple (S, v) si return_variance=True.
def simulate_heston(
    S0: float,
    T: float,
    r: float,
    params: HestonParams,
    n_paths: int,
    n_steps: int,
    q: float = 0.0,
    scheme: HestonScheme = "full_truncation",
    antithetic: bool = False,
    seed: int | None = None,
    return_variance: bool = False,
    Z_v: np.ndarray | None = None,
    Z_indep: np.ndarray | None = None,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    if S0 <= 0.0 or T <= 0.0:
        raise ValueError("S0 and T must be strictly positive.")
    if scheme not in ("full_truncation", "reflection"):
        raise ValueError(f"Unknown scheme {scheme!r}; use 'full_truncation' or 'reflection'.")

    rng = np.random.default_rng(seed)
    if Z_v is None:
        zv = _generate_normals(n_paths, n_steps, antithetic=antithetic, rng=rng)
    else:
        zv = np.asarray(Z_v, dtype=float)
        if zv.shape != (n_paths, n_steps):
            raise ValueError(f"Expected Z_v of shape {(n_paths, n_steps)}, got {zv.shape}.")

    if Z_indep is None:
        z_ind = _generate_normals(n_paths, n_steps, antithetic=antithetic, rng=rng)
    else:
        z_ind = np.asarray(Z_indep, dtype=float)
        if z_ind.shape != (n_paths, n_steps):
            raise ValueError(f"Expected Z_indep of shape {(n_paths, n_steps)}, got {z_ind.shape}.")

    # Corrélation des incréments browniens : W = rho * B + sqrt(1 - rho^2) * Z_indep
    zs = params.rho * zv + np.sqrt(1.0 - params.rho**2) * z_ind

    dt = T / n_steps
    sqrt_dt = np.sqrt(dt)

    log_S = np.empty((n_paths, n_steps + 1), dtype=float)
    log_S[:, 0] = np.log(S0)

    v_curr = np.full(n_paths, params.v0, dtype=float)
    v_paths = np.empty((n_paths, n_steps + 1), dtype=float) if return_variance else None
    if v_paths is not None:
        v_paths[:, 0] = params.v0

    for i in range(n_steps):
        if scheme == "full_truncation":
            v_pos = np.maximum(v_curr, 0.0)
            sqrt_v_dt = np.sqrt(v_pos) * sqrt_dt
            log_S[:, i + 1] = log_S[:, i] + (r - q - 0.5 * v_pos) * dt + sqrt_v_dt * zs[:, i]
            v_curr = (
                v_curr
                + params.kappa * (params.theta - v_pos) * dt
                + params.xi * sqrt_v_dt * zv[:, i]
            )
            if v_paths is not None:
                v_paths[:, i + 1] = np.maximum(v_curr, 0.0)
        else:
            sqrt_v_dt = np.sqrt(v_curr) * sqrt_dt
            log_S[:, i + 1] = log_S[:, i] + (r - q - 0.5 * v_curr) * dt + sqrt_v_dt * zs[:, i]
            v_curr = np.abs(
                v_curr
                + params.kappa * (params.theta - v_curr) * dt
                + params.xi * sqrt_v_dt * zv[:, i]
            )
            if v_paths is not None:
                v_paths[:, i + 1] = v_curr

    S_paths = np.exp(log_S)
    S_paths[:, 0] = S0
    if v_paths is not None:
        return S_paths, v_paths
    return S_paths


# heston_characteristic_function : évalue la fonction caractéristique affine du log-spot Phi_T(z) = E[exp(i * z * ln(S_T))] selon le Lemme V.15 et la Proposition V.21. Traite séparément le cas dégénéré xi = 0 (variance déterministe).
def heston_characteristic_function(
    z: complex | np.ndarray,
    S0: float,
    T: float,
    r: float,
    params: HestonParams,
    q: float = 0.0,
) -> complex | np.ndarray:
    x0 = np.log(S0)
    drift_part = 1j * z * (x0 + (r - q) * T)
    w = -0.5 * z * (1j + z)

    if params.xi == 0.0:
        integrated_var = params.theta * T + (params.v0 - params.theta) * (
            1.0 - np.exp(-params.kappa * T)
        ) / params.kappa
        return np.exp(drift_part + w * integrated_var)

    y = params.kappa - params.rho * params.xi * 1j * z
    c = 0.5 * params.xi**2
    p = np.sqrt(y**2 - 4.0 * w * c)
    y_plus = (y + p) / (2.0 * c)
    y_minus = (y - p) / (2.0 * c)
    g = y_minus / y_plus

    exp_pt = np.exp(-p * T)
    C = params.kappa * (T * y_minus - (1.0 / c) * np.log((1.0 - g * exp_pt) / (1.0 - g)))
    D = ((1.0 - exp_pt) / (1.0 - g * exp_pt)) * y_minus

    return np.exp(drift_part + C * params.theta + D * params.v0)


# heston_price : calcule le prix semi-analytique d'un call ou d'un put européen dans le modèle de Heston par quadrature numérique (scipy.integrate.quad) de la formule d'inversion de Fourier (éq. (18)), puis parité call-put pour le put.
def heston_price(
    S0: float,
    K: float,
    T: float,
    r: float,
    params: HestonParams,
    option_type: OptionType = "call",
    q: float = 0.0,
) -> float:
    if S0 <= 0.0 or K <= 0.0 or T <= 0.0:
        raise ValueError("S0, K, and T must be strictly positive.")
    if option_type not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}.")

    k = np.log(K)
    phi_minus_i = S0 * np.exp((r - q) * T)

    def integrand_q(u: float) -> float:
        phi = heston_characteristic_function(u, S0, T, r, params, q=q)
        return float(np.real(np.exp(-1j * u * k) * phi / (1j * u)))

    def integrand_q_tilde(u: float) -> float:
        phi = heston_characteristic_function(u - 1j, S0, T, r, params, q=q)
        return float(np.real(np.exp(-1j * u * k) * phi / (1j * u * phi_minus_i)))

    prob_q = 0.5 + quad(integrand_q, 0.0, np.inf, limit=200)[0] / np.pi
    prob_q_tilde = 0.5 + quad(integrand_q_tilde, 0.0, np.inf, limit=200)[0] / np.pi

    call_price = S0 * np.exp(-q * T) * prob_q_tilde - K * np.exp(-r * T) * prob_q
    if option_type == "call":
        return float(call_price)
    return float(call_price - S0 * np.exp(-q * T) + K * np.exp(-r * T))
