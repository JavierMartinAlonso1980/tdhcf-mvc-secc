import numpy as np
from secc_cq import Params, sigma_laplace, cq_weights


def test_massless_infrared_limit():
    p = Params()
    s = np.array([0.01, 0.02]) / p.L
    actual = sigma_laplace(s, p)
    expected = -p.L * s**2
    np.testing.assert_allclose(actual, expected, rtol=2e-3)


def test_ultraviolet_includes_constant_term():
    p = Params()
    s = np.array([1e4, 2e4]) / p.L
    actual = sigma_laplace(s, p) + 2*s
    np.testing.assert_allclose(actual, 3/p.L, rtol=2e-4)


def test_laplace_reality_symmetry():
    p = Params()
    s = np.array([0.5+2j, 1+20j, 10+200j])
    np.testing.assert_allclose(sigma_laplace(s.conjugate(), p),
                               sigma_laplace(s, p).conjugate(), rtol=1e-12)


def test_weights_are_finite_real_and_have_correct_zero_coefficient():
    p = Params()
    h = 0.01
    weights = cq_weights(h, 80, p)
    assert np.isrealobj(weights)
    assert np.all(np.isfinite(weights))
    np.testing.assert_allclose(weights[0], sigma_laplace(1/h, p).real,
                               rtol=1e-8, atol=1e-9)
