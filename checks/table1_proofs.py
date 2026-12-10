"""Companion to 'Proofs of Table 1'. Run: python3 table1_proofs.py

Requires Python 3 and NumPy. Integer arithmetic checks the internal shape
spectra. Deterministic floating-point examples exercise the nonlinear map.
The all-input convergence argument is in the manuscript.

Prepared with assistance from OpenAI's ChatGPT.
"""

from itertools import permutations, product
import numpy as np


KAPPA = 6 / 5
SIGNS = np.array([(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)])
IDENTITY2 = np.eye(2)
ZERO2 = np.zeros((2, 2))
PAULI = (np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1]))
GAMMA = [np.block([[ZERO2, 1j * s], [-1j * s, ZERO2]]) for s in PAULI]
GAMMA.append(np.block([[ZERO2, IDENTITY2], [IDENTITY2, ZERO2]]))


def equal(actual, expected, tolerance=2e-10):
    np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=tolerance)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def norm(x):
    return float(np.linalg.norm(x))


def unit(x):
    return x / norm(x)


def inner(x, y):
    return float(np.vdot(x, y).real)


def saturate(r):
    return np.minimum(1.0, KAPPA * np.arcsinh(r))


def shape_integer(m):
    """Build 9L directly from the four tetrahedral vertices."""
    total = np.zeros((3**m, 3**m), dtype=int)
    for vertex in SIGNS:
        d = np.outer(vertex, vertex) - np.eye(3, dtype=int)
        generator = np.zeros_like(total)
        for slot in range(m):
            left = np.eye(3**slot, dtype=int)
            right = np.eye(3**(m - 1 - slot), dtype=int)
            generator += np.kron(np.kron(left, d), right)
        total += generator @ generator
    check(np.all(total % 4 == 0), "Nonintegral tetrahedral average")
    return total // 4


def characteristic(matrix):
    """Newton identities, using unbounded Python integers for the traces."""
    matrix = matrix.astype(object)
    power = np.eye(len(matrix), dtype=object)
    traces, coeff = [], [1]
    for k in range(1, len(matrix) + 1):
        power = power @ matrix
        traces.append(int(np.trace(power)))
        numerator = -sum(coeff[k - j] * traces[j - 1] for j in range(1, k + 1))
        value, remainder = divmod(numerator, k)
        check(remainder == 0, "Newton identity failed")
        coeff.append(value)
    return coeff


def polynomial(factors):
    out = np.array([1], dtype=object)
    for factor, exponent in factors:
        for _ in range(exponent):
            out = np.convolve(out, np.array(factor, dtype=object))
    return list(out)


def check_shapes(operators):
    equal(operators[1], 2 * np.eye(3), 0)
    expected_pair = polynomial([([1, -2], 5), ([1, -6], 3), ([1, -8], 1)])
    check(characteristic(operators[2]) == expected_pair, "Pair spectrum")
    words = list(product(range(3), repeat=3))
    parities = [tuple(w.count(k) % 2 for k in range(3)) for w in words]
    for pattern in sorted(set(parities)):
        inside = [i for i, p in enumerate(parities) if p == pattern]
        outside = [i for i, p in enumerate(parities) if p != pattern]
        equal(operators[3][np.ix_(inside, outside)], 0, 0)
        if pattern == (1, 1, 1):
            factors = [([1, 0], 1), ([1, -6], 4), ([1, -12], 1)]
        else:
            factors = [([1, -2], 2), ([1, -6], 2), ([1, -8], 1), ([1, -18, 48], 1)]
        check(characteristic(operators[3][np.ix_(inside, inside)]) == polynomial(factors),
              "Triple spectrum")
    print("Ordinary shapes: exact slot, pair and four triple blocks verified.")


def current(x):
    return np.array([inner(x, x @ g.T) for g in GAMMA])


def raw(x, inverse, ray):
    """Solve (2I+L)W = X + P(W) on a column with a frozen positive ray."""
    base = inverse @ x
    if norm(ray) == 0:
        return base
    u = unit(ray)
    image = inverse @ u
    alpha = max(0.0, inner(u, base)) / (1.0 - inner(u, image))
    return base + alpha * image


def column_return(x, inverse, marked=False):
    spin = GAMMA[3] if marked else np.tensordot(current(x), GAMMA, axes=1)
    w = raw(x, inverse, x @ spin.T)
    return w * (saturate(norm(w)) / norm(w)) if norm(w) else w


def check_anchor():
    inv = np.array([[0.5]])
    plus = np.array([[1, 0, 1, 0]], dtype=complex) / np.sqrt(2)
    minus = np.array([[1, 0, -1, 0]], dtype=complex) / np.sqrt(2)
    x = plus + 0.6 * minus
    y = column_return(x, inv, marked=True)
    equal(abs(np.vdot(minus, y) / np.vdot(plus, y)), 0.6**3)
    equal(column_return(plus, inv, marked=True), plus)
    equal(column_return(minus, inv, marked=True), saturate(0.5) * minus)
    boundary = np.array([[1., 0, 0, 0]])
    equal(column_return(boundary, inv, marked=True), saturate(0.5) * boundary)
    basis = [v.reshape(1, 4) * m for m in (1, 1j) for v in np.eye(4)]
    p = (np.eye(4) + GAMMA[3]) / 2
    for v in basis:
        delta = 1e-5
        observed = (column_return(plus + delta*v, inv, marked=True)
                    - column_return(plus - delta*v, inv, marked=True)) / (2*delta)
        equal(observed, v @ p.T - plus * inner(plus, v), 1e-8)
    print("Marked spinor: cubic tilt, opposite ray and eight real derivatives verified.")


def check_bilinear(rng):
    # Vectorization in row-major order. 3D is symmetric on internal indices.
    scaled = np.zeros((9, 9), dtype=int)
    for v in SIGNS:
        d = np.outer(v, v) - np.eye(3, dtype=int)
        j = np.kron(d, np.eye(3, dtype=int)) - np.kron(np.eye(3, dtype=int), d)
        scaled += j @ j
    expected = polynomial([([1, 0], 1), ([1, -8], 3), ([1, -24], 5)])
    check(characteristic(scaled) == expected, "Bilinear commutator spectrum")
    inverse = np.linalg.inv(2*np.eye(9) + scaled/36)

    def trace_part(matrix):
        q = np.trace(matrix.reshape(3, 2, 3, 2), axis1=0, axis2=2) / 3
        return np.kron(np.eye(3), q)

    def apply(matrix):
        a = trace_part(matrix)
        b = (matrix - a).reshape(3, 2, 3, 2).transpose(0, 2, 1, 3).reshape(9, 4)
        w = (inverse @ b).reshape(3, 3, 2, 2).transpose(0, 2, 1, 3).reshape(6, 6) + a
        u, s, vh = np.linalg.svd(w)
        return (u * saturate(s)) @ vh

    quaternion_basis = [IDENTITY2] + [1j*s for s in PAULI]
    root = np.eye(6)
    delta = 1e-5
    for k, q in enumerate(quaternion_basis):
        direction = np.kron(np.eye(3), q)
        equal(apply(direction), direction)
        derivative = (apply(root + delta*direction) - apply(root - delta*direction)) / (2*delta)
        equal(derivative, np.zeros_like(root) if k == 0 else direction, 1e-8)
    for scale in (0.03, 0.3, 2.0):
        b = sum(np.kron(rng.normal(size=(3, 3)), g)
                for g in quaternion_basis) * scale
        y = apply(b)
        check(norm(y - trace_part(y)) <= 27/50*norm(b - trace_part(b)) + 1e-12,
              "Bilinear finite-amplitude bound")
    print("Bilinear: exact spectrum, unit singlets, four derivatives and norm bounds verified.")


def omega_vector():
    t = np.zeros((3, 3, 3))
    for w in permutations(range(3)):
        inversions = sum(w[i] > w[j] for i in range(3) for j in range(i+1, 3))
        t[w] = (-1)**inversions
    return unit(t.ravel())


def check_columns(operators, rng):
    omega = omega_vector()
    for m in (1, 2, 3):
        ell = operators[m] / 9
        inverse = np.linalg.inv(2*np.eye(3**m) + ell)
        for radius in (0.01, 0.7, 3.0):
            x = rng.normal(size=(3**m, 4)) + 1j*rng.normal(size=(3**m, 4))
            if m == 3:
                x -= np.outer(omega, omega @ x)
            x = radius * unit(x)
            y = column_return(x, inverse)
            check(norm(y) <= 54/55*norm(x) + 1e-12, "Uniform norm bound")
            if m == 3:
                equal(omega @ y, 0)
    ell = operators[3] / 9
    inverse = np.linalg.inv(2*np.eye(27) + ell)
    equal(ell @ omega, 0)
    spin = np.array([1., 0, 1., 0]) / np.sqrt(2)
    fixed = np.outer(omega, spin)
    equal(column_return(fixed, inverse), fixed)
    chiral = np.outer(omega, [1., 0, 0, 0])
    equal(column_return(chiral, inverse), chiral * saturate(0.5))

    # Mixed transient, summing the spin-current law anew at the perturbed input.
    w = np.zeros((3, 3, 3))
    w[0, 0, 1], w[0, 1, 0], w[2, 1, 2], w[2, 2, 1] = 0.5, -0.5, 0.5, -0.5
    w = w.ravel()
    equal(ell @ w, (2/9)*w)
    delta, radius = 1e-4, 1e-4
    x = radius * (fixed + delta * np.outer(w, spin))
    y = column_return(x, inverse)
    relative = norm(w @ y) / norm(omega @ y) / delta
    transverse = norm(w @ y) / norm(w @ x)
    equal(relative, 9/10)
    equal(transverse, 27/25, 1e-7)

    def phi(u):
        return norm(current(u))**2/4 - inner(u, ell @ u)/2

    slack = []
    for _ in range(48):
        x = unit(rng.normal(size=(27, 4)) + 1j*rng.normal(size=(27, 4)))
        y = unit(column_return(x, inverse))
        slack.append(phi(y) - phi(x) - norm(y-x)**4/4)
    check(min(slack) >= -1e-12, "Mixed-state ascent inequality")
    # At zero current the ray is zero even for an internally mixed column.
    x = unit(np.outer(omega + w, [1., 0, 0, 0]))
    equal(current(x), 0)
    equal(unit(column_return(x, inverse)), unit(inverse @ x))
    print("Ordinary columns: contraction samples, determinant and zero-current checks passed.")
    print(f"Mixed triple: relative factor {relative:.9f}; transverse factor {transverse:.9f}.")
    print("Ascent inequality passed for 48 deterministic mixed inputs.")


def main():
    rng = np.random.default_rng(16)
    operators = {m: shape_integer(m) for m in (1, 2, 3)}
    check_shapes(operators)
    check_anchor()
    check_bilinear(rng)
    check_columns(operators, rng)
    print("All checks passed.")


if __name__ == "__main__":
    main()
