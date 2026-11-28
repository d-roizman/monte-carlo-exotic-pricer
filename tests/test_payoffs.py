"""Unit tests for European, Asian, and Barrier option payoff functionals."""

import numpy as np
import pytest

from src.payoffs import asian_payoff, barrier_payoff, european_payoff


def test_european_payoff_values_and_parity() -> None:
    paths = np.array(
        [
            [100.0, 105.0, 120.0],
            [100.0, 95.0, 80.0],
            [100.0, 100.0, 100.0],
        ]
    )
    K = 100.0
    calls_2d = european_payoff(paths, K, option_type="call")
    calls_1d = european_payoff(paths[:, -1], K, option_type="call")
    puts_2d = european_payoff(paths, K, option_type="put")

    np.testing.assert_allclose(calls_2d, [20.0, 0.0, 0.0])
    np.testing.assert_allclose(calls_1d, calls_2d)
    np.testing.assert_allclose(puts_2d, [0.0, 20.0, 0.0])
    # Pointwise call-put payoff identity: (S_T - K)+ - (K - S_T)+ = S_T - K
    np.testing.assert_allclose(calls_2d - puts_2d, paths[:, -1] - K)


def test_asian_payoff_arithmetic_and_geometric() -> None:
    paths = np.array(
        [
            [100.0, 110.0, 130.0],  # monitoring (t1, t2): arith = 120, geom = sqrt(14300)
            [100.0, 90.0, 90.0],    # monitoring (t1, t2): arith = 90, geom = 90
        ]
    )
    K = 100.0
    call_arith = asian_payoff(paths, K, option_type="call", averaging="arithmetic")
    call_geom = asian_payoff(paths, K, option_type="call", averaging="geometric")
    put_arith = asian_payoff(paths, K, option_type="put", averaging="arithmetic")
    put_geom = asian_payoff(paths, K, option_type="put", averaging="geometric")

    np.testing.assert_allclose(call_arith, [20.0, 0.0])
    np.testing.assert_allclose(call_geom, [np.sqrt(110.0 * 130.0) - K, 0.0])
    np.testing.assert_allclose(put_arith, [0.0, 10.0])
    # AM-GM inequality implies geometric call <= arithmetic call and geometric put >= arithmetic put
    assert np.all(call_geom <= call_arith + 1e-12)
    assert np.all(put_geom >= put_arith - 1e-12)


def test_barrier_payoff_values_and_in_out_parity() -> None:
    paths = np.array(
        [
            [100.0, 95.0, 115.0],  # min = 95 > 90 (survives DAO), max = 115 < 120 (survives UAO)
            [100.0, 88.0, 115.0],  # min = 88 <= 90 (knocked out DAO)
            [100.0, 125.0, 115.0], # max = 125 >= 120 (knocked out UAO)
            [100.0, 90.0, 115.0],  # touches barrier 90 exactly -> knocked out DAO
        ]
    )
    K = 100.0
    vanilla = european_payoff(paths, K, option_type="call")

    dao = barrier_payoff(paths, K, barrier=90.0, option_type="call", barrier_type="down-and-out")
    dai = barrier_payoff(paths, K, barrier=90.0, option_type="call", barrier_type="down-and-in")
    uao = barrier_payoff(paths, K, barrier=120.0, option_type="call", barrier_type="up-and-out")
    uai = barrier_payoff(paths, K, barrier=120.0, option_type="call", barrier_type="up-and-in")

    np.testing.assert_allclose(dao, [15.0, 0.0, 15.0, 0.0])
    np.testing.assert_allclose(uao, [15.0, 15.0, 0.0, 15.0])

    # In-Out parity: knock-out + knock-in = vanilla
    np.testing.assert_allclose(dao + dai, vanilla)
    np.testing.assert_allclose(uao + uai, vanilla)
    assert np.all((0.0 <= dao) & (dao <= vanilla))


def test_payoff_validation_errors() -> None:
    paths_2d = np.array([[100.0, 110.0]])
    paths_1d = np.array([100.0, 110.0])

    with pytest.raises(ValueError):
        european_payoff(paths_2d, K=-10.0)
    with pytest.raises(ValueError):
        asian_payoff(paths_1d, K=100.0)
    with pytest.raises(ValueError):
        barrier_payoff(paths_2d, K=100.0, barrier=0.0)
    with pytest.raises(ValueError):
        barrier_payoff(paths_2d, K=100.0, barrier=90.0, barrier_type="invalid")  # type: ignore[arg-type]
