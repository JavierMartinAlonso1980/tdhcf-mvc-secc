from dataclasses import replace
import numpy as np
import pytest
from secc_cq import Params, simulate


@pytest.fixture(scope="module")
def runs():
    p = Params()
    return p, simulate(p, 40), simulate(p, 80), simulate(p, 160)


def test_solution_is_finite_and_satisfies_friedmann(runs):
    p, _, _, (d, report) = runs
    for values in d.values():
        assert np.all(np.isfinite(values))
    assert np.all(np.diff(d['a']) > 0)
    np.testing.assert_allclose(d['H']**2,
        d['rho'] + d['rho']**2/(2*p.sigma) + d['W'], rtol=1e-12)
    assert report['max_trace_residual'] < 1e-10
    assert report['max_nonlinear_residual'] < 1e-8


def test_refinement_reduces_hubble_and_balance_errors(runs):
    _, (d1,r1), (d2,r2), (d3,r3) = runs
    e12 = np.max(np.abs(d1['H']-d2['H'][::2]))
    e23 = np.max(np.abs(d2['H']-d3['H'][::2]))
    assert 1.5 < e12/e23 < 2.5
    assert r3['max_scaled_ward_residual'] < r2['max_scaled_ward_residual'] < r1['max_scaled_ward_residual']
    assert r3['max_raychaudhuri_residual'] < r2['max_raychaudhuri_residual']


def test_decoupled_static_trace_has_zero_exchange():
    d, _ = simulate(replace(Params(), g=0), 40)
    np.testing.assert_allclose(d['psi'], 0, atol=1e-13)
    np.testing.assert_allclose(d['Q'], 0, atol=1e-13)
    np.testing.assert_allclose(d['W'], 0, atol=1e-13)


def test_initial_validity_screen_is_enforced():
    with pytest.raises(RuntimeError, match='Initial HL'):
        simulate(replace(Params(), max_HL=1e-8), 40)
