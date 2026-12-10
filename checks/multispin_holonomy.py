"""Checks for the multi-spin and closed-loop sections of spin4-carriers.

Run with Python 3 and NumPy: python3 multispin_holonomy.py
The Clifford word products use exact integer arithmetic. The multi-spin
checks evaluate the nonlinear return and its real directional derivatives.
Prepared with assistance from OpenAI's ChatGPT.
"""

from collections import Counter
from itertools import permutations

import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(x, y, error=2e-8):
    np.testing.assert_allclose(x, y, rtol=error, atol=error)


def tensor(*factors):
    out = factors[0]
    for factor in factors[1:]:
        out = np.kron(out, factor)
    return out


def inner(x, y):
    return float(np.vdot(x, y).real)


def slot_sum(matrix):
    eye = np.eye(len(matrix))
    return tensor(matrix, eye, eye) + tensor(eye, matrix, eye) + tensor(eye, eye, matrix)


def internal_shape():
    ell = np.zeros((27, 27))
    for signs in [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]:
        d = (np.outer(signs, signs) - np.eye(3))/3
        generator = slot_sum(d)
        ell += generator @ generator / 4
    return ell


def spin_matrices():
    sx = np.array([[0, 1], [1, 0]])
    sy = np.array([[0, -1j], [1j, 0]])
    sz = np.diag([1, -1])
    gamma = [tensor(sx, pauli) for pauli in (sx, sy, sz)] + [tensor(sz, np.eye(2))]
    return [slot_sum(g)/3 for g in gamma]


def apply_spin(x, operator):
    # Rows are internal coefficients. Spin matrices act on column amplitudes.
    return x @ operator.T


def single_triple_current(x, k):
    return np.array([inner(x, apply_spin(x, op)) for op in k])


def return_map(x, k, inverse):
    current = single_triple_current(x, k)
    ray = apply_spin(x, sum(t*op for t, op in zip(current, k)))
    w = inverse @ x
    length = np.linalg.norm(ray)
    if length:
        u = ray / length
        v = inverse @ u
        # The scalar coefficient solves the active-ray normal equation.
        w = w + v * (max(0., inner(u, w)) / (1. - inner(u, v)))
    radius = np.linalg.norm(w)
    return w * (min(1., 1.2*np.arcsinh(radius))/radius) if radius else w


def difference(function, x, direction):
    step = 2.e-6
    return (function(x + step*direction) - function(x - step*direction))/(2*step)


def positive_radius(a):
    low, high = 0., 1.
    require(1.2*a > 1 and 1.2*np.arcsinh(a) < 1, "Expected an unsaturated root")
    for _ in range(60):
        mid = (low+high)/2
        if 1.2*np.arcsinh(a*mid) > mid:
            low = mid
        else:
            high = mid
    return (low+high)/2


def check_multispin():
    k = spin_matrices()
    ell = internal_shape()
    levels, internal = np.linalg.eigh(ell)
    omega = internal[:, 0]
    weak = internal[:, np.argmin(abs(levels-2/9))]
    top = internal[:, -1]
    ell_star = 1 + np.sqrt(33)/9
    close([levels[0], levels[-1]], [0, ell_star])
    close(ell @ weak, (2/9)*weak)
    inverse = np.linalg.inv(2*np.eye(27) + ell)

    def complete(x):
        return return_map(x, k, inverse)

    up, down, negative, _ = np.eye(4)
    product = tensor(up, up, up)
    entangled = (product + tensor(down, down, down))/np.sqrt(2)
    uuv, uvu, vuu = tensor(up, up, down), tensor(up, down, up), tensor(down, up, up)
    doublet, quartet = (uvu-vuu)/np.sqrt(2), (uuv+uvu+vuu)/np.sqrt(3)
    plus = np.eye(4)[:2].T
    embed = tensor(plus, plus, plus)
    sigmas = (np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1]))
    casimir = sum(slot_sum(s) @ slot_sum(s) for s in sigmas)/4
    for s, value in [(doublet, .75), (quartet, 3.75)]:
        close(embed @ casimir @ embed.T @ s, value*s)
    for s in (product, entangled, doublet, quartet, (doublet+1j*quartet)/np.sqrt(2)):
        x = np.outer(omega, s)
        close(single_triple_current(x, k), [0, 0, 0, 1])
        close(complete(x), x)
    for s, rank in ((product, 1), (entangled, 2)):
        require(np.linalg.matrix_rank(s.reshape(4,16)) == rank, "One-slot spin rank")

    # Assemble the real 128-dimensional determinant derivative independently
    # by centered differences of the nonlinear return in every basis direction.
    x = np.outer(omega, entangled)
    columns = []
    for phase in (1, 1j):
        for v in np.eye(64):
            d = omega @ difference(complete, x, np.outer(omega, phase*v))
            columns.append(np.concatenate([d.real, d.imag]))
    differential = np.column_stack(columns)
    close(differential, differential.T)
    expected = np.repeat([0., 1/3, 2/3, 1.], [17, 48, 45, 18])
    close(np.linalg.eigvalsh((differential+differential.T)/2), expected)
    transverse = np.outer(weak, product)
    close(difference(complete, x, transverse), .9*transverse)
    print("Polarized triples: product and entangled roots; doublet and quartet Casimirs verified.")
    print("Determinant multipliers: 1 (18), 2/3 (45), 1/3 (48), 0 (17). Weakest normal: 9/10.")

    # Use different internal shape eigenspaces for the two spin components.
    c = 1.5*ell_star
    p = (3-c)/(8*c-6)
    a = 1/(2-ell_star/2)
    partial = tensor(up, up, negative)
    direction = np.sqrt(1-p)*np.outer(omega, partial) + np.sqrt(p)*np.outer(top, product)
    radius = positive_radius(a)
    root = radius*direction
    close(complete(root), root)
    multiplier = (1/a+c)/(2+2/9)
    close(difference(complete, root, transverse), multiplier*transverse)
    radial = 1.2*a / np.sqrt(1+(a*radius)**2)
    require(0 < radial < 1 < multiplier, "Mixed root must have stable and unstable directions")
    close(difference(complete, root, direction), radial*direction)
    print(f"Mixed saddle: squared fraction {p:.8f}, radius {radius:.8f}, multiplier {multiplier:.8f}.")


def parity(word):
    inversions = sum(a > b for i, a in enumerate(word) for b in word[i+1:])
    return (-1)**inversions


def left_vectors():
    """Chevalley action on exterior monomials in v_i=2n_i, i=0,...,3."""
    gram = 5*np.eye(4, dtype=int)-np.ones((4,4), dtype=int)
    cols = []
    for i in range(4):
        op = np.zeros((16,16), dtype=object)
        for mask in range(16):
            indices = [j for j in range(4) if mask & (1 << j)]
            if i not in indices:
                sign = (-1)**sum(j < i for j in indices)
                op[mask | (1 << i), mask] = sign
            for pos, j in enumerate(indices):
                op[mask ^ (1 << j), mask] += (-1)**pos * int(gram[i,j])
        cols.append(op)
    return cols + [-sum(cols)]


def closed_words():
    # Eight cyclic indices; the last two displayed symbols repeat the base.
    def extend(prefix):
        if len(prefix) == 10:
            yield prefix
            return
        allowed = (0,) if len(prefix) == 8 else (1,) if len(prefix) == 9 else range(5)
        for c in allowed:
            if c not in prefix[-2:]:
                yield from extend(prefix+(c,))
    yield from extend((0,1))


def check_holonomy():
    v = left_vectors()
    identity = np.eye(16, dtype=object)
    volume = sum(parity(p)*v[p[0]] @ v[p[1]] @ v[p[2]] @ v[p[3]]
                 for p in permutations(range(4)))
    require(np.all(volume % 24 == 0), "Alternating volume must be integral")
    volume //= 24
    require(np.array_equal(volume @ volume, 125*identity), "Squared simplex volume")
    # Each step equals the stored integer matrix divided by 200 sqrt(3).
    steps = {(a,b,c): v[b] @ volume @ (v[c]-v[a]) @ (4*identity+v[b]@v[a])
             for a,b,c in permutations(range(5), 3)}

    def numerator(word):
        result = identity[:,0]
        for triple in zip(word, word[1:], word[2:]):
            result = steps[triple] @ result
        return result

    def sign8(word):
        result = numerator(word)
        scale = 200**8 * 3**4
        require(np.all(result[1:] == 0) and abs(result[0]) == scale, "Expected a central word")
        return int(result[0]//scale)

    triangle_twice = (0,1,2,0,1,2,0,1)
    require(np.array_equal(numerator(triangle_twice), -(200**6*3**3)*identity[:,0]), "H squared")
    words = list(closed_words())
    matched = [w for w in words if tuple(w[:8].count(i) for i in range(5)) == (2,2,2,2,0)]
    signs = {''.join(map(str,w)): sign8(w) for w in matched}
    require(len(words) == 306 and Counter(signs.values()) == {1:10, -1:4}, "Visit-class counts")
    p, q = '0120312301', '0120321301'
    require((signs[p], signs[q]) == (1,-1), "Witness signs")
    require((sum(signs.values()), len(signs)) == (6,14), "Coherent triple gain")
    close(1.2*sum(signs.values())/len(signs), 18/35)
    # At zero relative phase the two ports are squared norms of record sums.
    normals = np.eye(5)-np.ones((5,5))/5
    normals /= np.linalg.norm(normals[0])
    records = [(np.array([1.,0.]), np.array([1.,0.])),
               (normals[int(p[5])], normals[int(q[5])]),
               (np.array([1.,0.]), np.array([0.,1.]))]
    for (a,b), overlap in zip(records, (1., -.25, 0.)):
        for central in (-1,1):
            close([inner(a+central*b, a+central*b)/4, inner(a-central*b, a-central*b)/4],
                  [(1+central*overlap)/2, (1-central*overlap)/2])
    ordered_overlap = np.prod([normals[int(i)] @ normals[int(j)] for i,j in zip(p[:9],q[:9])])
    close(ordered_overlap, 1/16)
    print("Exact Clifford products: triangular lift squared = -1; matched witnesses = +1 and -1.")
    print("Visit class: 14 of 306 words, 10 positive and 4 negative. Gains: triple 3/7, bridge 1.")
    print("Record overlaps: endpoint 1; ordered prefixes 1/16; distinct orthogonal records 0.")

    # A two-dimensional weight space of the half-turn has eigenphases +/-i.
    h = np.diag([1j,-1j])
    eye = np.eye(2)
    swap = np.eye(4).reshape(2,2,2,2).transpose(1,0,2,3).reshape(4,4)
    for b, sign in ((h.conj().T,1), (h,-1)):
        close(b @ h, sign*eye)
        qframe = tensor(h,eye)
        registered = tensor(h,b) @ swap
        close(qframe.conj().T @ registered @ qframe, sign*swap)
        close(registered @ registered, np.eye(4))
        close((sign*eye) @ np.diag([1j,-1j]) @ (sign*eye).conj().T, np.diag([1j,-1j]))
    print("Reciprocal and same-sense lifts: one-copy central signs +1 and -1; pair squares +1.")


if __name__ == "__main__":
    check_multispin()
    check_holonomy()
    print("All checks passed.")
