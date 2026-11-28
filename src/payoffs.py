"""Vectorized option payoff functionals (European, Asian, and Barrier)."""

from __future__ import annotations

from typing import Literal
import numpy as np

OptionType = Literal["call", "put"]
AveragingType = Literal["arithmetic", "geometric"]
BarrierType = Literal["down-and-out", "up-and-out", "down-and-in", "up-and-in"]


# _vanilla_intrinsic : applique la fonction de payoff élémentaire (x - K)+ pour un call ou (K - x)+ pour un put sur un tableau NumPy x (prix terminal ou moyenne), après vérification que K > 0 et option_type appartient à {"call", "put"}.
def _vanilla_intrinsic(
    underlying: np.ndarray,
    K: float,
    option_type: OptionType = "call",
) -> np.ndarray:
    if K <= 0.0:
        raise ValueError("Strike K must be strictly positive.")
    if option_type == "call":
        return np.maximum(underlying - K, 0.0)
    if option_type == "put":
        return np.maximum(K - underlying, 0.0)
    raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}.")


# european_payoff : calcule le vecteur des payoffs d'une option européenne vanille. Accepte soit un vecteur 1D de prix terminaux S_T (forme (n_paths,)), soit une matrice 2D de trajectoires complètes (forme (n_paths, n_steps + 1)), dont elle extrait la dernière colonne.
def european_payoff(
    paths: np.ndarray,
    K: float,
    option_type: OptionType = "call",
) -> np.ndarray:
    arr = np.asarray(paths, dtype=float)
    if arr.ndim == 1:
        spot_T = arr
    elif arr.ndim == 2:
        spot_T = arr[:, -1]
    else:
        raise ValueError(f"paths must be 1D or 2D, got {arr.ndim}D.")
    return _vanilla_intrinsic(spot_T, K, option_type=option_type)


# asian_payoff : calcule le vecteur des payoffs d'une option asiatique à strike fixe à partir d'une matrice 2D de trajectoires (n_paths, n_steps + 1). Calcule la moyenne arithmétique ou géométrique sur les dates de constatation (t_1, ..., t_N par défaut, ou t_0, ..., t_N si include_s0=True).
def asian_payoff(
    paths: np.ndarray,
    K: float,
    option_type: OptionType = "call",
    averaging: AveragingType = "arithmetic",
    include_s0: bool = False,
) -> np.ndarray:
    arr = np.asarray(paths, dtype=float)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError("paths must be a 2D array with at least 2 time columns.")

    monitoring = arr if include_s0 else arr[:, 1:]

    if averaging == "arithmetic":
        avg = np.mean(monitoring, axis=1)
    elif averaging == "geometric":
        if np.any(monitoring <= 0.0):
            raise ValueError("Geometric averaging requires strictly positive path values.")
        avg = np.exp(np.mean(np.log(monitoring), axis=1))
    else:
        raise ValueError(
            f"averaging must be 'arithmetic' or 'geometric', got {averaging!r}."
        )

    return _vanilla_intrinsic(avg, K, option_type=option_type)


# barrier_payoff : calcule le vecteur des payoffs d'une option barrière observée discrètement sur l'ensemble de la grille (n_paths, n_steps + 1). Détermine pour chaque trajectoire si elle reste active (knock-out) ou est activée (knock-in) selon le minimum ou le maximum de la trajectoire par rapport au niveau de barrière B.
def barrier_payoff(
    paths: np.ndarray,
    K: float,
    barrier: float,
    option_type: OptionType = "call",
    barrier_type: BarrierType = "down-and-out",
) -> np.ndarray:
    arr = np.asarray(paths, dtype=float)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError("paths must be a 2D array with at least 2 time columns.")
    if barrier <= 0.0:
        raise ValueError("Barrier level must be strictly positive.")

    vanilla = _vanilla_intrinsic(arr[:, -1], K, option_type=option_type)

    if barrier_type == "down-and-out":
        active = np.min(arr, axis=1) > barrier
    elif barrier_type == "up-and-out":
        active = np.max(arr, axis=1) < barrier
    elif barrier_type == "down-and-in":
        active = np.min(arr, axis=1) <= barrier
    elif barrier_type == "up-and-in":
        active = np.max(arr, axis=1) >= barrier
    else:
        raise ValueError(
            "barrier_type must be 'down-and-out', 'up-and-out', 'down-and-in', or 'up-and-in', "
            f"got {barrier_type!r}."
        )

    return np.where(active, vanilla, 0.0)
