from dataclasses import replace
import numpy as np
import pytest
from secc_cq import Params, validate, potential


def test_default_parameters_are_valid():
    validate(Params())


@pytest.mark.parametrize("updates", [dict(L=0), dict(M2=-1), dict(lam=0),
                                     dict(g=10)])
def test_invalid_parameters_are_rejected(updates):
    with pytest.raises(ValueError):
        validate(replace(Params(), **updates))


def test_eliminating_trace_matches_effective_quartic():
    p = Params()
    q = np.array([-2., -0.5, 0., 0.5, 2.])
    psi = -p.g*q**2/(2*p.M2)
    expected = 0.5*p.mq2*q**2 + 0.25*(p.lam-p.g**2/(2*p.M2))*q**4
    np.testing.assert_allclose(potential(q, psi, p), expected)
