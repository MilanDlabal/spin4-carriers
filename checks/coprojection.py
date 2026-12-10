"""Numerical companion to 'Co-projection of two and three completed carriers'.

Run: python3 coprojection.py     Requires Python 3 and NumPy.
The flip spectra use integer matrices. Numerical checks use deterministic
basis states, including native constituent spin, flavour and polarity states.
Prepared with assistance from OpenAI's ChatGPT.
"""

from fractions import Fraction
from itertools import permutations, product

import numpy as np


PERMS = list(permutations(range(3)))
KAPPA = 6 / 5


def close(x, y, tolerance=2e-10):
    np.testing.assert_allclose(x, y, atol=tolerance, rtol=tolerance)


def check(test, name):
    if not test:
        raise ValueError(name)


def sign(perm):
    return (-1)**sum(a > b for i, a in enumerate(perm) for b in perm[i+1:])


def permute(d, order):
    """Permute tensor positions. Columns are images of the basis vectors."""
    size = d**len(order)
    vectors = np.eye(size, dtype=int).reshape((d,)*len(order) + (size,))
    return vectors.transpose(tuple(order) + (len(order),)).reshape(size, size)


def kron(*factors):
    out = factors[0]
    for v in factors[1:]:
        out = np.kron(out, v)
    return out


def wedge(*vectors):
    return sum(sign(p)*kron(*(vectors[i] for i in p)) for p in PERMS)/np.sqrt(6)


def radius(w):
    r = np.linalg.norm(w)
    return w * (min(1., KAPPA*np.arcsinh(r))/r) if r else w


def quadratic_return(x, ray, cost):
    """Solve (2I+D)W = X + projection(W) for the frozen positive ray."""
    mat = 2*np.eye(len(x)) + cost
    base = np.linalg.solve(mat, x)
    if np.linalg.norm(ray) == 0:
        return radius(base)
    u = ray/np.linalg.norm(ray)
    v = np.linalg.solve(mat, u)
    alpha = max(0., np.vdot(u, base).real)/(1 - np.vdot(u, v).real)
    return radius(base + alpha*v)


def pair_and_cube():
    a, b = np.eye(2)
    plus, minus = [(kron(a,b)+sgn*kron(b,a))/np.sqrt(2) for sgn in (1,-1)]
    w = (a+b)/np.sqrt(2)
    swap = permute(2, (1,0))
    residual = (np.eye(4)+swap)/2
    for v, coincidence in [(plus,.5), (minus,0.)]:
        mat = v.reshape(2,2)
        close(mat @ mat.T, np.eye(2)/2)
        close(mat.T @ mat, np.eye(2)/2)
        close(abs(kron(w,w) @ v)**2, coincidence)
        close(quadratic_return(v, v, np.zeros((4,4))), v)
    quartet = [kron(a,a), kron(a,b), plus, minus]
    for cost, expected in [(residual,[1,.5,1,0]), (np.eye(4)-residual,[0,.5,0,1])]:
        close([v @ cost @ v for v in quartet], expected)
    close(quadratic_return(plus,plus,residual), radius(plus/2))
    close(quadratic_return(minus,minus,residual), minus)
    mixed = plus+minus
    y = quadratic_return(mixed, mixed, residual)
    close((plus @ y)/(minus @ y), 2/3)
    print("Pair: identical marginals, coincidence weights 1/2 and 0, penalty ratio 2/3.")

    for d, sym_dim, alt_dim in [(2,4,0), (3,10,1)]:
        size = d**3
        eye = np.eye(size, dtype=int)
        actions = [permute(d,p) for p in PERMS]
        sym6 = sum(actions)
        alt6 = sum(sign(p)*u for p,u in zip(PERMS, actions))
        mix6 = 6*eye-sym6-alt6
        swaps = sum(u for p,u in zip(PERMS,actions) if sign(p) == -1)
        for proj, rank in ((sym6,sym_dim),(alt6,alt_dim),(mix6,size-sym_dim-alt_dim)):
            check(np.array_equal(proj @ proj, 6*proj) and np.trace(proj)==6*rank,
                  "Cube projector or multiplicity")
        for character in (-1,1):
            twice_cost = 3*eye-character*swaps
            for proj, level in [(sym6,3-3*character), (mix6,3), (alt6,3+3*character)]:
                check(np.array_equal(twice_cost @ proj, level*proj), "Exact pair-cost spectrum")
        if d == 2:
            x = np.arange(1.,9.)
            bridge = (3*eye-swaps)/2
            y = quadratic_return(x,x,bridge)
            ratio = lambda v: np.linalg.norm(mix6 @ v)/np.linalg.norm(sym6 @ v)
            close(ratio(y)/ratio(x), 4/7)
            odd = (3*eye+swaps)/2
            weak = np.array([0,1,-1,0,0,0,0,0])/np.sqrt(2)
            close(odd @ weak, 1.5*weak)
            x = 1e-5*weak
            close(np.linalg.norm(quadratic_return(x,x,odd))/np.linalg.norm(x), 12/25)
        else:
            x = wedge(*np.eye(3))
            odd = (3*eye+swaps)/2
            close(odd @ x, 0)
            close(quadratic_return(x,x,odd), x)
    print("Cube: exact cost spectra in 2 and 3 modes; odd bound 12/25 and bridge ratio 4/7.")


def coupling_data():
    """Columns are D,H at a fixed magnetic or isospin projection."""
    uuv, uvu, vuu = np.eye(8)[[1,2,4]]
    upper = np.column_stack(((uvu-vuu)/np.sqrt(2), (2*uuv-uvu-vuu)/np.sqrt(6)))
    lowering = np.array([[0,0],[1,0]])
    eye = np.eye(2)
    lower = sum(kron(*[lowering if j == i else eye for j in range(3)]) for i in range(3))
    lower = lower @ upper
    close(upper.T @ lower, 0)
    close(lower.T @ lower, np.eye(2))
    group = [upper.T @ permute(2,p) @ upper for p in PERMS]
    for p,r in zip(PERMS,group):
        close(permute(2,p) @ upper, upper @ r)
        close(permute(2,p) @ lower, lower @ r)
    return (upper,lower), group


def registrations(group):
    # On a complete triple the determinant contributes the constituent sign.
    reps = [kron(np.eye(2), sign(p)*r) for p,r in zip(PERMS,group)]
    a,c,b,_ = np.eye(4)  # magnetic index first, coupling index second
    x = wedge(a,b,c)
    flip12 = reps[PERMS.index((1,0,2))]
    control = kron(np.eye(4),np.eye(4),flip12) @ x
    alt = sum(sign(p)*permute(4,p) for p in PERMS)/6
    averages = []
    for source, shared_weight in [(x,1.),(control,1/9)]:
        shared = np.array([kron(r,r,r) @ source for r in reps])
        close(np.einsum('bi,ij,bj->b',shared,alt,shared), shared_weight)
        independent = np.array([kron(*ops) @ source for ops in product(reps, repeat=3)])
        avg = independent.T @ independent / len(independent)
        close(np.trace(alt @ avg), 1/8)
        averages.append(avg)
    close(*averages)
    print("Registrations: shared alternating weights 1 and 1/9; independent densities agree at 1/8.")


def act(state, op, axis):
    return np.moveaxis(np.tensordot(op, state, axes=(1,axis)), 0, axis)


def one_current(state, mu):
    """Apply K_mu in polarity x magnetic spin x flavour (three bits each)."""
    bits = state.reshape((2,)*9)
    sx = np.array([[0,1],[1,0]])
    sy = np.array([[0,-1j],[1j,0]])
    sz = np.diag([1,-1])
    if mu == 3:
        pieces = [act(bits,sz,i) for i in range(3)]
    else:
        pieces = [act(act(bits,sx,i),(sx,sy,sz)[mu],3+i) for i in range(3)]
    return (sum(pieces)/3).ravel()


def flavour_and_currents(doublets, group):
    # Internal Omega, common to every one-copy state, has unit norm and zero shape cost.
    modes = {(m,t): doublets[m] @ doublets[t].T/np.sqrt(2)
             for m,t in product(range(2), repeat=2)}
    columns = np.column_stack([v.ravel() for v in modes.values()])
    close(columns.T @ columns, np.eye(4))
    for p in PERMS:
        u = permute(2,p)
        for mode in modes.values():
            close(u @ mode @ u.T, mode)
    fixed_projector = sum(kron(r,r) for r in group)/6
    close(np.linalg.eigvalsh(fixed_projector), [0,0,0,1])
    # The independent inner actions on this four-mode space are scalar signs.
    basis = np.eye(4)
    opened = wedge(basis[0],basis[2],basis[1])
    for signs in product([sign(p) for p in PERMS], repeat=3):
        close(abs(opened @ (np.prod(signs)*opened))**2, 1.)

    pos, neg = np.eye(8)[[0,7]]
    partial = np.eye(8)[[1,2,4]].sum(axis=0)/np.sqrt(3)
    def mode(polarity, magnetic):
        return kron(polarity, modes[magnetic,0].ravel())

    native = np.column_stack([mode(pos,0),mode(pos,1),mode(neg,0),mode(neg,1),mode(partial,0)])
    close(native.T @ native, np.eye(5))
    # In units of 1/3 these one-carrier longitudinal eigenvalues are integers.
    levels = np.array([3,3,-3,-3,1])
    compressed = []
    for mu in range(4):
        action = np.column_stack([one_current(v,mu) for v in native.T])
        if mu == 3:
            close(action, native*levels/3)
        compressed.append(native.T @ action)

    # Count longitudinal levels on the entire admissible fixed-t subspace.
    proj = sum(kron(permute(2,p),r,r) for p,r in zip(PERMS,group))/6
    close(proj @ proj, proj)
    polarities = np.array([sum(word) for word in product((1,-1),repeat=3)])
    levels_with_multiplicity = []
    for value in (3,1,-1,-3):
        indices = np.repeat(polarities == value, 4)
        weight = np.diag(proj)[indices].sum()
        close(weight, round(weight))
        levels_with_multiplicity.extend([value]*(2*round(weight)))  # two magnetic weights
    close(levels_with_multiplicity[:3],[3,3,1])
    check(Fraction(sum(levels_with_multiplicity[:3]),9) == Fraction(7,9), "Axis ceiling")
    print("Flavour: 2 aligned modes at fixed projection, 4 with both; fixed-axis ceiling 7/9.")
    return compressed, levels


def antipodal(compressed, levels):
    a,b,c,d,e = np.eye(5)
    wedges = [wedge(a,b,c), wedge(a,b,e), wedge(a,c,d)]
    basis = np.column_stack(wedges)
    close(basis.T @ basis, np.eye(3))
    for mu,op in enumerate(compressed):
        action = []
        for v in wedges:
            cube = v.reshape(5,5,5)
            action.append((sum(act(cube,op,i) for i in range(3))/3).ravel())
        block = basis.T @ np.column_stack(action)
        if mu == 3:
            close(np.column_stack(action), basis*np.array([1/3,7/9,-1/3]))
        else:
            close(block, 0)
    # The full longitudinal operator preserves this span. The transverse
    # current expectations vanish on it. Use exact eigenvalues to evaluate
    # the zero cone too, since its generator can never be normalized.
    occupancies = [(0,1,2),(0,1,4),(0,2,3)]
    fractions = [Fraction(int(sum(levels[list(occ)])),9) for occ in occupancies]
    check(fractions == [Fraction(1,3), Fraction(7,9), Fraction(-1,3)], "Wedge currents")
    j = np.array([float(v) for v in fractions])
    def complete(coords):
        jx = j*coords
        # Sum the exactly opposite contributions in one term at the zero-current control.
        longitudinal = j[0]*(abs(coords[0])**2-abs(coords[2])**2) + j[1]*abs(coords[1])**2
        return quadratic_return(coords, longitudinal*jx, np.zeros((3,3)))
    root, h, neg = np.eye(3)
    close(complete(root),root)
    close(complete(h),h)
    close(complete(1.001*root),root)
    zero = (root+neg)/np.sqrt(2)
    close(complete(zero), radius(zero/2))
    step = 1e-5
    dh = (complete(root+step*h)-complete(root-step*h))/(2*step)
    close(dh,5*h/3, 5e-9)
    print(f"Antipodal root: longitudinal current 1/3, radial multiplier 0, transverse {dh[1]:.9f}.")
    print("Opposite-current superposition: zero cone, raw gain 1/2, norm bound 3/5.")


if __name__ == "__main__":
    pair_and_cube()
    doublets, group = coupling_data()
    registrations(group)
    compressed, levels = flavour_and_currents(doublets,group)
    antipodal(compressed,levels)
    print("All checks passed.")
