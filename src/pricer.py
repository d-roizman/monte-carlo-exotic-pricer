"""Monte-Carlo pricing engine with variance reduction (Antithetic, Control Variate, Sobol QMC)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Literal
import numpy as np
from scipy.stats import norm, qmc, t as student_t

from src.black_scholes import bs_price
from src.models import HestonParams, HestonScheme, simulate_black_scholes, simulate_heston
from src.payoffs import (
    AveragingType,
    BarrierType,
    OptionType,
    asian_payoff,
    barrier_payoff,
    european_payoff,
)

OptionKind = Literal["european", "asian", "barrier"]
PricingMethod = Literal["standard", "antithetic", "control_variate", "sobol"]


# MCResult : conteneur immuable rassemblant les sorties d'une valorisation Monte-Carlo (prix estimé, erreur standard, bornes de l'intervalle de confiance, nombre total de  trajectoires simulées, méthode utilisée et coefficient optimal lambda de variable de contrôle).
@dataclass(frozen=True)
class MCResult:
    price: float
    std_error: float
    ci_lower: float
    ci_upper: float
    n_paths: int
    method: PricingMethod
    control_lambda: float | None = None


# _is_power_of_two : teste en temps constant si un entier n > 0 est une puissance de 2 (condition requise par les séquences de Sobol pour préserver leur propriété de faible discrépance).
def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


# _evaluate_payoff : redirige les trajectoires simulées vers la fonction de payoff appropriée (européenne, asiatique ou barrière) selon le paramètre option_kind.
def _evaluate_payoff(
    paths: np.ndarray,
    K: float,
    option_kind: OptionKind,
    option_type: OptionType,
    barrier: float | None = None,
    barrier_type: BarrierType = "down-and-out",
    averaging: AveragingType = "arithmetic",
) -> np.ndarray:
    if option_kind == "european":
        return european_payoff(paths, K, option_type=option_type)
    if option_kind == "asian":
        return asian_payoff(paths, K, option_type=option_type, averaging=averaging)
    if option_kind == "barrier":
        if barrier is None:
            raise ValueError("barrier level must be provided when option_kind='barrier'.")
        return barrier_payoff(
            paths, K, barrier=barrier, option_type=option_type, barrier_type=barrier_type
        )
    raise ValueError(
        f"option_kind must be 'european', 'asian', or 'barrier', got {option_kind!r}."
    )


# _mc_summary : calcule la moyenne empirique, l'erreur standard et l'intervalle de confiance au niveau confidence à partir d'un vecteur de réalisations i.i.d. (trajectoires, paires antithétiques ou blocs RQMC). Utilise la loi de Student si use_student_t=True (petit nombre de blocs).
def _mc_summary(
    samples: np.ndarray,
    n_paths: int,
    method: PricingMethod,
    confidence: float = 0.95,
    control_lambda: float | None = None,
    use_student_t: bool = False,
) -> MCResult:
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must lie strictly in (0, 1).")
    n_eff = len(samples)
    if n_eff < 2:
        raise ValueError("At least 2 independent samples are required to estimate standard error.")

    price = float(np.mean(samples))
    std_error = float(np.std(samples, ddof=1) / np.sqrt(n_eff))
    alpha = 1.0 - confidence
    if use_student_t:
        crit = float(student_t.ppf(1.0 - 0.5 * alpha, df=n_eff - 1))
    else:
        crit = float(norm.ppf(1.0 - 0.5 * alpha))

    return MCResult(
        price=price,
        std_error=std_error,
        ci_lower=price - crit * std_error,
        ci_upper=price + crit * std_error,
        n_paths=n_paths,
        method=method,
        control_lambda=control_lambda,
    )


# _apply_control_variate : estime le coefficient optimal lambda* = -Cov(X, Y) / Var(Y) pour une variable de contrôle centrée Y (E[Y] = 0) et renvoie le vecteur ajusté X + lambda* * Y ainsi que la valeur estimée de lambda*.
def _apply_control_variate(X: np.ndarray, Y: np.ndarray) -> tuple[np.ndarray, float]:
    var_y = float(np.var(Y, ddof=1))
    if var_y <= 1e-16:
        return X.copy(), 0.0
    cov_xy = float(np.cov(X, Y, ddof=1)[0, 1])
    lam = -cov_xy / var_y
    return X + lam * Y, lam


# _sobol_normal_batches : génère n_scrambles blocs indépendants de tirages gaussiens issus de séquences de Sobol brouillées (Quasi-Monte-Carlo randomisé), chacun de forme (n_paths // n_scrambles, dim), via la transformée inverse normale N^{-1}.
def _sobol_normal_batches(
    n_paths: int,
    dim: int,
    n_scrambles: int = 16,
    seed: int | None = None,
) -> Iterator[np.ndarray]:
    if n_scrambles < 2:
        raise ValueError("n_scrambles must be at least 2 to estimate RQMC standard error.")
    if n_paths % n_scrambles != 0:
        raise ValueError(f"n_paths ({n_paths}) must be divisible by n_scrambles ({n_scrambles}).")
    batch_size = n_paths // n_scrambles
    if not _is_power_of_two(batch_size):
        raise ValueError(
            f"n_paths // n_scrambles ({batch_size}) must be a power of 2 for Sobol QMC."
        )

    m = batch_size.bit_length() - 1
    rng = np.random.default_rng(seed)
    batch_seeds = rng.integers(0, 2**31 - 1, size=n_scrambles)

    for s in batch_seeds:
        sampler = qmc.Sobol(d=dim, scramble=True, seed=int(s))
        u = sampler.random_base2(m=m)
        u = np.clip(u, 1e-12, 1.0 - 1e-12)
        yield norm.ppf(u)


# price_black_scholes : valorise une option européenne, asiatique ou barrière dans le modèle de Black-Scholes selon la méthode choisie ("standard", "antithetic","control_variate" ou "sobol") et renvoie un objet MCResult complet.
def price_black_scholes(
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
    method: PricingMethod = "standard",
    confidence: float = 0.95,
    seed: int | None = None,
    n_scrambles: int = 16,
) -> MCResult:
    if method not in ("standard", "antithetic", "control_variate", "sobol"):
        raise ValueError(f"Unknown method {method!r}.")

    disc = np.exp(-r * T)

    if method == "sobol":
        batch_means = []
        for z_batch in _sobol_normal_batches(
            n_paths=n_paths, dim=n_steps, n_scrambles=n_scrambles, seed=seed
        ):
            paths = simulate_black_scholes(
                S0, T, r, sigma, n_paths=z_batch.shape[0], n_steps=n_steps, q=q, Z=z_batch
            )
            payoffs = disc * _evaluate_payoff(
                paths, K, option_kind, option_type, barrier, barrier_type, averaging
            )
            batch_means.append(float(np.mean(payoffs)))
        return _mc_summary(
            np.asarray(batch_means),
            n_paths=n_paths,
            method="sobol",
            confidence=confidence,
            use_student_t=True,
        )

    is_antithetic = method == "antithetic"
    paths = simulate_black_scholes(
        S0, T, r, sigma, n_paths=n_paths, n_steps=n_steps, q=q, antithetic=is_antithetic, seed=seed
    )
    discounted = disc * _evaluate_payoff(
        paths, K, option_kind, option_type, barrier, barrier_type, averaging
    )

    if method == "standard":
        return _mc_summary(discounted, n_paths=n_paths, method="standard", confidence=confidence)

    if method == "antithetic":
        half = n_paths // 2
        pair_means = 0.5 * (discounted[:half] + discounted[half:])
        return _mc_summary(pair_means, n_paths=n_paths, method="antithetic", confidence=confidence)

    # method == "control_variate"
    if option_kind == "european":
        # Contrôle martingale : Y = e^{-rT} S_T - S_0 e^{-qT}, d'espérance nulle
        Y = disc * paths[:, -1] - S0 * np.exp(-q * T)
    else:
        # Contrôle analytique Black-Scholes européen sur les mêmes trajectoires
        exact_eur = float(bs_price(S0, K, T, r, sigma, option_type=option_type, q=q))
        Y = disc * european_payoff(paths, K, option_type=option_type) - exact_eur

    adjusted, lam = _apply_control_variate(discounted, Y)
    return _mc_summary(
        adjusted,
        n_paths=n_paths,
        method="control_variate",
        confidence=confidence,
        control_lambda=lam,
    )


# price_heston : valorise une option européenne, asiatique ou barrière dans le modèle de Heston selon la méthode choisie ("standard", "antithetic", "control_variate" ou "sobol"). En mode "control_variate", utilise une option européenne Black-Scholes conduite par le même mouvement brownien cumulé W_T et la volatilité forward équivalente (contrôle sans biais).
def price_heston(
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
    method: PricingMethod = "standard",
    confidence: float = 0.95,
    seed: int | None = None,
    n_scrambles: int = 16,
) -> MCResult:
    if method not in ("standard", "antithetic", "control_variate", "sobol"):
        raise ValueError(f"Unknown method {method!r}.")

    disc = np.exp(-r * T)

    if method == "sobol":
        batch_means = []
        for z_batch in _sobol_normal_batches(
            n_paths=n_paths, dim=2 * n_steps, n_scrambles=n_scrambles, seed=seed
        ):
            z_v = z_batch[:, :n_steps]
            z_indep = z_batch[:, n_steps:]
            paths = simulate_heston(
                S0,
                T,
                r,
                params,
                n_paths=z_batch.shape[0],
                n_steps=n_steps,
                q=q,
                scheme=scheme,
                Z_v=z_v,
                Z_indep=z_indep,
            )
            payoffs = disc * _evaluate_payoff(
                paths, K, option_kind, option_type, barrier, barrier_type, averaging
            )
            batch_means.append(float(np.mean(payoffs)))
        return _mc_summary(
            np.asarray(batch_means),
            n_paths=n_paths,
            method="sobol",
            confidence=confidence,
            use_student_t=True,
        )

    if method == "control_variate":
        rng = np.random.default_rng(seed)
        z_v = rng.standard_normal((n_paths, n_steps))
        z_indep = rng.standard_normal((n_paths, n_steps))
        paths = simulate_heston(
            S0,
            T,
            r,
            params,
            n_paths=n_paths,
            n_steps=n_steps,
            q=q,
            scheme=scheme,
            Z_v=z_v,
            Z_indep=z_indep,
        )
        discounted = disc * _evaluate_payoff(
            paths, K, option_kind, option_type, barrier, barrier_type, averaging
        )

        # Volatilité équivalente issue de la variance forward E[1/T * int_0^T v_s ds]
        avg_var = params.theta + (params.v0 - params.theta) * (
            1.0 - np.exp(-params.kappa * T)
        ) / (params.kappa * T)
        if avg_var > 0.0:
            sigma_eq = float(np.sqrt(avg_var))
            z_s = params.rho * z_v + np.sqrt(1.0 - params.rho**2) * z_indep
            W_T = np.sqrt(T / n_steps) * np.sum(z_s, axis=1)
            S_T_bs = S0 * np.exp((r - q - 0.5 * sigma_eq**2) * T + sigma_eq * W_T)
            exact_bs = float(bs_price(S0, K, T, r, sigma_eq, option_type=option_type, q=q))
            Y = disc * european_payoff(S_T_bs, K, option_type=option_type) - exact_bs
        else:
            Y = disc * paths[:, -1] - S0 * np.exp(-q * T)

        adjusted, lam = _apply_control_variate(discounted, Y)
        return _mc_summary(
            adjusted,
            n_paths=n_paths,
            method="control_variate",
            confidence=confidence,
            control_lambda=lam,
        )

    is_antithetic = method == "antithetic"
    paths = simulate_heston(
        S0,
        T,
        r,
        params,
        n_paths=n_paths,
        n_steps=n_steps,
        q=q,
        scheme=scheme,
        antithetic=is_antithetic,
        seed=seed,
    )
    discounted = disc * _evaluate_payoff(
        paths, K, option_kind, option_type, barrier, barrier_type, averaging
    )

    if method == "standard":
        return _mc_summary(discounted, n_paths=n_paths, method="standard", confidence=confidence)

    half = n_paths // 2
    pair_means = 0.5 * (discounted[:half] + discounted[half:])
    return _mc_summary(pair_means, n_paths=n_paths, method="antithetic", confidence=confidence)
