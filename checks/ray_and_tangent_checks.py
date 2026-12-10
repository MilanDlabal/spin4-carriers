"""Checks for Example 3.1 and Proposition 6.3 in The common return map.

python ray_and_tangent_checks.py. Needs NumPy.
"""

from fractions import Fraction

import numpy as np

from coprojection import quadratic_return, radius


def check_zero_current_limits():
    # Coordinates are the two orthogonal internal eigenmodes U and V_-.
    shape = np.diag([0, 2 / 9])
    polarity = np.array([1, -1])
    inverse_levels = (Fraction(1, 2), Fraction(9, 20))
    determinant, nonsinglet = inverse_levels
    overlap = (determinant - nonsinglet) / 2
    remaining = 1 - (determinant + nonsinglet) / 2
    correction = overlap / remaining
    assert correction == Fraction(1, 21)

    def returned(t):
        x = np.sqrt(np.array([1 + t, 1 - t]) / 2)
        # The longitudinal current equals t, including at the zero cone.
        return quadratic_return(x, t * polarity * x, shape)

    x_zero = np.ones(2) / np.sqrt(2)
    raw_zero = np.array(inverse_levels, dtype=float) * x_zero
    left = radius(raw_zero)
    right = radius(raw_zero + float(correction) * polarity * raw_zero)
    np.testing.assert_allclose(returned(0), left, atol=1e-14, rtol=0)
    for t in (1e-4, 1e-6, 1e-8):
        np.testing.assert_allclose(returned(-t), left, atol=t, rtol=0)
        np.testing.assert_allclose(returned(t), right, atol=t, rtol=0)
    # A nonzero determinant here means different limiting directions.
    assert abs(np.linalg.det(np.stack([left, right]))) > 1e-4
    print(f"Zero current: right-hand correction {correction}; distinct limiting directions.")


def check_transverse_gain(levels, expected):
    # On each displayed plane the transverse current vanishes identically.
    def returned(epsilon):
        x = np.array([1., epsilon])
        jx = levels * x
        current = x @ jx
        return quadratic_return(x, current * jx, np.zeros((2, 2)))

    np.testing.assert_allclose(returned(0), [1, 0], atol=1e-14, rtol=0)
    step = 1e-6
    derivative = (returned(step) - returned(-step)) / (2 * step)
    np.testing.assert_allclose(derivative, [0, float(expected)], atol=1e-9, rtol=0)
    return derivative[1]


if __name__ == "__main__":
    check_zero_current_limits()
    # Eigenvalues of K(g) on c,e and of the joint mean on A,A_e.
    isolated = check_transverse_gain(np.array([-1, 1 / 3]), Fraction(1, 3))
    joint = check_transverse_gain(np.array([1 / 3, 7 / 9]), Fraction(5, 3))
    print(f"Antipodal derivatives: isolated {isolated:.9f}; joint {joint:.9f}.")
    print("All checks passed.")
